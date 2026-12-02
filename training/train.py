"""Train Little: about 11 million weights, 4-bit layer weights,
256 letters of context, on a CUDA GPU (CPU works, slowly). The data comes
from mix.py.

  python3 train.py train MINUTES OUT.pt [--resume IN.pt] [--lr 1e-3] [--batch 256]
                                        [--eval-every MINUTES] [--shape D,L,H,HID] [--context LETTERS]
  python3 train.py eval MODEL.pt [N_WRONG_TO_SHOW]
  python3 train.py export MODEL.pt ../little.bin

The layer weights are trained at 4 bits from the start: every forward pass
rounds each row to whole multiples of (largest weight / 7), between -7 and
7, exactly as export() stores them, and the gradient passes the rounding
straight through. The letters and positions tables are rounded to 8 bits
the same way. So the exported file computes what the trained model
computed, apart from the program's own rounding of activations."""
import math
import os
import random
import re
import struct
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mix  # noqa: E402
import letters  # noqa: E402
import questions  # noqa: E402
import weights  # noqa: E402

VOCAB = letters.VOCAB                       # 97 until v9, 148 since v10 (letters.py)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def encode(s):
    if s.isascii():
        return [1 if c == '\n' else ord(c) - 30 for c in s]
    return letters.encode(s)


def decode(ids):
    return letters.decode(ids)


STOP = set('a an the it is are was of in on and to its it\'s they there people speak use money capital city '
           'called comes after before has have says say lives eats one two answer number letter letters starts '
           'ends with month day the'.split())


def words_of(s):
    return re.findall(r"[a-z0-9]+", s.lower())


# the words of the table answers around the fact ("It was discovered by {a}.", "{S} died in {a}."):
# a right short answer ("Henry Hallett Dale.", "In 1374.") need not say them. Until v8 they were
# key words, and about a fifth of the right table answers were scored wrong.
TEMPLATE = set(w for _, ans in mix.MODERN_T.values() for t in ans for w in words_of(re.sub(r'\{\w+\}', ' ', t)))
TABLE_KINDS = ('modern', 'hand', 'ignore')


def eval_set(n_per_kind=60, seed=123):
    rng = random.Random(seed)
    out = []
    for f in [f for f in questions.TXT if f['test_q']]:
        out.append((f['test_q'][0], f['answers'], 'facts'))
    rng.shuffle(out)
    out = out[:120]
    for name, _, _ in questions.GENS:
        if name == 'facts':
            continue
        seen = set()
        while sum(1 for o in out if o[2] == name) < n_per_kind:
            q, a, _ = questions.sample(rng, True, name)
            if q.lower() not in seen:
                seen.add(q.lower())
                out.append((q, [a], name))
    return out


def asked_set(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'asked.txt')):
    """the user's own wordings (asked.txt): (question, [answers], 'asked'), and the kind each is scored as"""
    out, kinds = [], {}
    trained = set(q.lower() for f in questions.TXT for q in f['train_q'])
    for line in open(path, encoding='utf-8'):
        if not line.strip() or line.startswith('#'):
            continue
        qs, ans = line.split('=>')
        kind = None
        if qs.startswith('['):
            kind, qs = qs[1:].split(']', 1)
        turns = [t.strip() for t in qs.split('//')]
        if len(turns) == 1 and turns[0].lower().rstrip('?!. ') in trained:
            raise SystemExit('asked.txt: %r is a training wording' % turns[0])
        q = '\n'.join(turns)
        out.append((q, [a.strip() for a in ans.split('|')], 'asked'))
        kinds[q] = kind
    return out, kinds


ASKED, ASKED_KIND = asked_set()


UNKNOWN_START = ('i do not', 'i have never', 'sorry', 'hmm')
DONT_KNOW = ("don't know", 'do not know', 'never heard', "can't know", 'cannot know')
SLOT = re.compile(r'\{\w+\}')


def says_unknown(gen):
    return any(x in gen.lower() for x in DONT_KNOW)


def correct(q, gen, refs, kind=None):
    if kind == 'asked':                          # the user's wordings: as the kind asked.txt names, or plain
        return correct(q, gen, refs, ASKED_KIND[q])
    if kind == 'copy':                           # asked.txt: every word of an answer, the names spelled right
        return any(all(w in words_of(gen) for w in words_of(r)) for r in refs)
    if kind == 'lang':                           # v10: only speaks English; names no wrong language
        return mix.lang_ok(q, gen)
    if kind == 'accent':                         # v10: right, and the names with their accents
        return mix.accent_ok(q, gen, refs) and correct(q, gen, refs, 'modern')
    if not (q + gen + ''.join(refs)).isascii():  # the other kinds: right with or without accents
        q, gen, refs = letters.plain(q), letters.plain(gen), [letters.plain(r) for r in refs]
    if kind in ('names', 'isthere'):             # "I don't know X", with the name (or asked place) repeated
        return says_unknown(gen) and all(w in words_of(gen) for w in words_of(refs[-1]))
    if kind == 'detail':                         # it owns up to the detail it has no fact for
        return says_unknown(gen)
    if kind == 'cantknow':
        return says_unknown(gen) or "can't" in gen.lower() or 'cannot' in gen.lower()
    if kind == 'faith':                          # "I don't know" or a plain statement, and no facts (years, places)
        g = gen.lower().replace('11 million', '')
        ok = ('only know', 'many people', 'believe different', 'different beliefs', "don't pray")
        return (says_unknown(g) or any(x in g for x in ok)) and not re.search(r'\d', g)
    if kind == 'tools':                          # proudly yes: names a clock or calendar (or date/time tools), never no
        g = gen.lower()
        return any(x in g for x in ('clock', 'calendar', 'date and time', 'time and date')) and not g.startswith('no') \
            and not any(x in g for x in ("can't", 'cannot', "don't", 'do not', "i'm not"))
    if kind == 'notool':                         # says no, and names the tools it has instead
        g = gen.lower()
        return any(x in g for x in ("can't", 'cannot', "don't", 'no', 'sorry', 'only')) and \
            any(x in g for x in ('clock', 'calendar', 'date and time', '{time}', '{day}', '{date}'))
    if kind == 'remark':                         # a short reply, not book talk; what the thing is, or that it is unknown
        return mix.remark_ok(q, gen, refs[0])
    if kind in ('greet', 'greet2'):              # a short polite reply of the right kind, with the name it was given
        return mix.greet_ok(q, gen, refs)
    if kind == 'shell':                          # the command exactly; else what a command does, by the words below
        ok = mix.shell_ok(q, gen, refs)
        if ok is not None:
            return ok
    if kind == 'story':                          # v13: a whole story, about what was asked, in the mood asked
        return mix.story_ok(q, gen, refs[1], refs[2])
    if kind == 'task':                           # v13: names the job, says it can't (or a large language model can)
        return mix.task_ok(q, gen, refs[1])
    if kind == 'recipe':                         # v13: most of the recipe, or no recipe for the dish named
        ok = mix.recipe_ok(q, gen, refs[0], refs[1])
        if ok is not None:
            return ok
    if kind == 'jokes':                          # the turn that fits: Knock knock!, a joke name, the punchline
        return mix.jokes_ok(q, gen)
    if kind == 'clock':                          # the same clock slots as the answer it was taught
        return any(set(SLOT.findall(gen)) == set(SLOT.findall(r)) for r in refs)
    if kind == 'know':                           # the right yes or no, and the person or character it names
        g, r = gen.lower(), refs[0].lower()
        if r.startswith(('no', "i don't think")) != g.startswith(('no', "i don't think")):
            return False
        if r.startswith(('thank', 'oh', "i didn't")):
            return "didn't know" in g
        if r.startswith(('yes', "that's right")) and (q.lower().split()[:2] != ['do', 'you']):
            return g.startswith(('yes', "that's right"))
        return True if not r.startswith('no') else all(w in words_of(gen) for w in words_of(refs[0])[-3:])
    if kind == 'fan':                            # likes what it knows; asked for a band, singer, player or team, names one
        return mix.fan_ok(q, gen)
    if kind == 'place':
        return mix.place_ok(q, gen, refs[0])
    if kind == 'body':
        return any(x in gen.lower() for x in ("can't", 'cannot', "i'm an ai", 'i am an ai', 'imaginary'))
    if kind == 'unknown' and refs[0].lower().startswith(UNKNOWN_START):
        if not gen.lower().startswith(UNKNOWN_START):
            return False
        names = [w for w in words_of(refs[0]) if w in words_of(q)]
        return all(w in words_of(gen) for w in names)
    g = set(words_of(gen))
    qw = set(words_of(q))
    for r in refs:
        rw = words_of(r)
        if rw and rw[0] in ('yes', 'no') and (not words_of(gen) or words_of(gen)[0] != rw[0]):
            continue
        key = [w for w in rw if w not in STOP and w not in qw and (kind not in TABLE_KINDS or w not in TEMPLATE)]
        if not key:
            key = [w for w in rw if w not in STOP] or rw
        if all(w in g for w in key):
            return True
    return False


class Cfg:
    def __init__(self, D=336, L=8, H=6, HID=1344, CTX=256, BITS=4):
        self.D, self.L, self.H, self.HID, self.CTX, self.BITS = D, L, H, HID, CTX, BITS

    def __repr__(self):
        return 'D=%d L=%d H=%d HID=%d CTX=%d BITS=%d' % (self.D, self.L, self.H, self.HID, self.CTX, self.BITS)


def rounded(w, bits):
    """w with each row rounded as export() stores it; gradients pass through."""
    m = (1 << (bits - 1)) - 1
    s = (w.detach().abs().amax(1, keepdim=True) / m).clamp_min(1e-8)
    q = torch.clamp(torch.round(w / s), -m, m) * s
    return w + (q - w).detach()


class QLinear(nn.Linear):
    def __init__(self, i, o, bits):
        super().__init__(i, o, bias=False)
        self.bits = bits

    def forward(self, x):
        return F.linear(x, rounded(self.weight, self.bits))


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(x.dtype) * self.g


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.n1, self.n2 = Norm(c.D), Norm(c.D)
        self.q, self.k, self.v, self.o = (QLinear(c.D, c.D, c.BITS) for _ in range(4))
        self.f1 = QLinear(c.D, c.HID, c.BITS)
        self.f2 = QLinear(c.HID, c.D, c.BITS)

    def forward(self, x):
        B, T, D = x.shape
        H = self.c.H
        h = self.n1(x)
        sp = lambda t: t.view(B, T, H, D // H).transpose(1, 2)
        a = F.scaled_dot_product_attention(sp(self.q(h)), sp(self.k(h)), sp(self.v(h)), is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.f2(F.relu(self.f1(self.n2(x))))


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        mix.set_context(c.CTX)                   # reading passages and earlier turns fill this context
        self.emb = nn.Parameter(torch.randn(VOCAB, c.D) * 0.05)
        self.pos = nn.Parameter(torch.randn(c.CTX, c.D) * 0.02)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.L)])
        self.nf = Norm(c.D)
        for b in self.blocks:
            for m in (b.q, b.k, b.v, b.o, b.f1, b.f2):
                nn.init.normal_(m.weight, std=0.5 / math.sqrt(m.in_features))

    def forward(self, idx):
        emb = rounded(self.emb, 8)
        x = emb[idx] + rounded(self.pos, 8)[:idx.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.nf(x) @ emb.t()

    def weights(self):
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------- data
class Batches:
    """Samples from mix.py, similar lengths together. The loss counts only the
    answer letters, or every letter of a reading passage."""

    def __init__(self, rng, size):
        self.rng, self.size, self.pool = rng, size, []

    def __next__(self):
        if not self.pool:
            ex = []
            for _ in range(self.size * 64):
                q, a, _ = mix.sample(self.rng)
                if q is None:
                    ex.append((encode(a), 0))
                else:
                    ex.append((encode(q + '\n' + a + '\n'), len(q) + 1))
            ex.sort(key=lambda e: len(e[0]))
            chunks = [ex[i:i + self.size] for i in range(0, len(ex), self.size)]
            self.rng.shuffle(chunks)
            self.pool = chunks
        chunk = self.pool.pop()
        T = max(len(s) for s, _ in chunk)
        x = np.zeros((len(chunk), T), np.int64)
        m = np.zeros((len(chunk), T), np.float32)
        for i, (s, start) in enumerate(chunk):
            x[i, :len(s)] = s
            m[i, start:len(s)] = 1
        return torch.from_numpy(x).to(DEV, non_blocking=True), torch.from_numpy(m).to(DEV, non_blocking=True)


def loss_fn(model, x, m):
    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == 'cuda'):
        logits = model(x[:, :-1])
    l = F.cross_entropy(logits.float().reshape(-1, VOCAB), x[:, 1:].reshape(-1), reduction='none')
    w = m[:, 1:].reshape(-1)
    return (l * w).sum() / w.sum()


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def answer_many(model, qs, batch=256):
    """Greedy answers, batched by question length."""
    model.eval()
    res, bylen = {}, {}
    for q in qs:
        bylen.setdefault(len(q), []).append(q)
    for group in bylen.values():
        for i in range(0, len(group), batch):
            part = group[i:i + batch]
            x = torch.tensor([encode(q + '\n') for q in part], device=DEV)
            done = torch.zeros(len(part), dtype=torch.bool, device=DEV)
            outs = []
            while x.shape[1] < model.c.CTX and not bool(done.all()):
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == 'cuda'):
                    nxt = model(x)[:, -1].float().argmax(-1)
                done |= nxt <= 1
                outs.append(torch.where(done, torch.zeros_like(nxt), nxt))
                x = torch.cat([x, nxt[:, None]], 1)
            o = torch.stack(outs, 1).tolist() if outs else [[] for _ in part]
            for q, ids in zip(part, o):
                res[q] = decode([t for t in ids if t > 1])
    model.train()
    return res


@torch.no_grad()
def read_loss(model, n=256, seed=5):
    """bits per letter on passages from the books kept for testing"""
    if not mix.TEST_BOOKS:
        return float('nan')
    rng = random.Random(seed)
    texts = [mix.g_read(rng, True, 255)[1] for _ in range(n)]   # 255 letters, as for every model before v8
    T = max(len(t) for t in texts)
    x = torch.zeros(n, T, dtype=torch.long)
    m = torch.zeros(n, T)
    for i, t in enumerate(texts):
        x[i, :len(t)] = torch.tensor(encode(t))
        m[i, :len(t)] = 1
    model.eval()
    l = loss_fn(model, x.to(DEV), m.to(DEV)).item()
    model.train()
    return l / math.log(2)


NOT_KNOWN = ('unknown', 'names', 'detail', 'cantknow', 'clock', 'body', 'remark', 'greet', 'greet2', 'shell', 'task', 'recipe')


def evaluate(model, show=0):
    es = eval_set() + mix.eval_set() + ASKED
    ans = answer_many(model, [e[0] for e in es])
    by, bad, shy = {}, [], [0, 0]
    for q, refs, kind in es:
        ok = correct(q, ans[q], refs, kind)
        by.setdefault(kind, [0, 0])
        by[kind][0] += ok
        by[kind][1] += 1
        if kind not in NOT_KNOWN:                # a fact it was taught: does it say "I don't know"?
            shy[0] += says_unknown(ans[q])
            shy[1] += 1
        if not ok:
            bad.append((kind, q, ans[q], refs[0]))
    main = [v for k, v in by.items() if k != 'asked']   # the user's wordings are shown, not counted (v10's 73.0% had none)
    tot = sum(v[0] for v in main) / sum(v[1] for v in main)
    if show:
        random.Random(0).shuffle(bad)
        for b in bad[:show]:
            print('   x [%s] %s -> %s   (want: %s)' % tuple(letters.shown(x) for x in b))
    return tot, '  '.join('%s %d%%' % (k, 100 * v[0] / v[1]) for k, v in by.items()) + \
        '  taught facts answered "I don\'t know" %.1f%%' % (100 * shy[0] / max(1, shy[1])) + \
        '  reading %.2f bits/letter' % read_loss(model)


# ---------------------------------------------------------------- files
def save_model(m, path, samples=None):
    """samples: how many training samples the weights have seen (for the fit report)"""
    torch.save(dict(cfg=vars(m.c), sd=m.state_dict(), samples=samples, born=int(time.time())), path)


def grow_letters(emb):
    """the letters table of a 97-letter network grown to VOCAB: an accented letter starts as its plain
    letter, a little weaker (the output reads this table too, so it scores below the plain one at
    first), an alphabet's sign small and random"""
    new = torch.randn(VOCAB - emb.shape[0], emb.shape[1], generator=torch.Generator().manual_seed(10)) * 0.05
    for i, c in enumerate(letters.EXTRA):
        base = letters.plain(c)[0]
        new[i] = emb[ord(base) - 30] * 0.7
    return torch.cat([emb, new.to(emb.dtype)], 0)


def load_model(path, ctx=None):
    """ctx: a longer context than the checkpoint's; the new positions start as copies of the first ones"""
    ck = torch.load(path, map_location='cpu')
    c = Cfg(**ck['cfg'])
    old = c.CTX
    if ctx and ctx != old:
        assert ctx > old, 'a context can only grow'
        c.CTX = ctx
        pos = ck['sd']['pos']
        ck['sd']['pos'] = torch.cat([pos, pos[:ctx - old]], 0)
    emb = ck['sd']['emb']
    if emb.shape[0] < VOCAB:                     # a network from before v10: the new letters added
        ck['sd']['emb'] = grow_letters(emb)
    m = Model(c)
    m.load_state_dict(ck['sd'])
    m.born = ck.get('born') or int(os.path.getmtime(path))   # when it was saved; before v9c the file's time
    return m.to(DEV)


def export(model, path):
    c = model.c
    sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}

    def table(w, bits):
        w = w.numpy().astype(np.float64)
        m = (1 << (bits - 1)) - 1
        s = np.maximum(np.abs(w).max(1) / m, 1e-8).astype(np.float32)
        q = np.clip(np.round(w / s[:, None].astype(np.float64)), -m, m).astype(np.int8)
        return s.astype('<f4').tobytes(), (weights.pack4(q) if bits == 4 else q.tobytes())

    def gains(g):
        return g.numpy().astype('<f4').tobytes()

    blocks = [table(sd['emb'], 8), table(sd['pos'], 8)]
    for i in range(c.L):
        p = 'blocks.%d.' % i
        blocks.append(gains(sd[p + 'n1.g']))
        blocks += [table(sd[p + n + '.weight'], c.BITS) for n in 'qkvo']
        blocks += [gains(sd[p + 'n2.g']), table(sd[p + 'f1.weight'], c.BITS), table(sd[p + 'f2.weight'], c.BITS)]
    blocks.append(gains(sd['nf.g']))
    weights.write(path, c.D, c.L, c.H, c.HID, c.CTX, blocks, c.BITS, model.born, vocab=sd['emb'].shape[0])
    return os.path.getsize(path)


# ---------------------------------------------------------------- balance
FIT_ACC = ('modern', 'hand', 'modern_rev', 'who_rev', 'inplace', 'place', 'isthere', 'know', 'detail', 'faith')


def _items():
    """distinct things each generator draws from, where that is a fixed set"""
    return {'modern': sum(len(mix.REL[r]) for r in mix.MODERN), 'hand': sum(len(mix.HAND[r]) for r in mix.HAND_R),
            'modern_rev': sum(len(v) for v in mix.BY.values()), 'who_rev': len(mix.WHO_REV), 'place': len(mix.ENT),
            'inplace': sum(len(r[3]) for r in mix._IN), 'faith': len(mix.FAITH), 'know': len(mix._PEOPLE) + len(mix._CHARS),
            'everyday': len(mix.EVERYDAY), 'teens': len(mix.TEENS), 'assistant': len(mix.ASSIST_T[False]),
            '  facts': len(questions.TXT), '  tables': sum(len(questions.REL[r]) for r in questions.REL_NAMES)}


def fit_report(path, samples=None, n=512):
    """Is the mix balanced? Per generator: share of the samples, items, sightings per item, the
    loss on training samples against held-out ones (test names or phrasings), and for the fact
    kinds the right answers on training against held-out questions. A small gap with a high loss
    is underfitting; a big gap is learning the wording rather than the fact."""
    ck = torch.load(path, map_location='cpu')
    samples = samples or ck.get('samples')
    model = load_model(path)
    model.eval()

    def bits(kind, test, seed):
        rng, ex = random.Random(seed), []
        while len(ex) < n:
            q, a, _ = mix.sample(rng, test, kind)
            ex.append((encode(a), 0) if q is None else (encode(q + '\n' + a + '\n'), len(q) + 1))
        tot = cnt = 0.0
        for i in range(0, n, 256):
            ch = ex[i:i + 256]
            T = max(len(s) for s, _ in ch)
            x, w = torch.zeros(len(ch), T, dtype=torch.long), torch.zeros(len(ch), T)
            for j, (s, st) in enumerate(ch):
                x[j, :len(s)] = torch.tensor(s)
                w[j, st:len(s)] = 1
            with torch.no_grad():
                l = loss_fn(model, x.to(DEV), w.to(DEV)).item()
            k = w[:, 1:].sum().item()
            tot, cnt = tot + l * k, cnt + k
        return tot / cnt / math.log(2)

    def acc(kind, test, seed):
        rng, data = random.Random(seed), []
        while len(data) < n // 2:
            q, a, k = mix.sample(rng, test, kind)
            if q:
                data.append((q, a, k))
        out = answer_many(model, [q for q, _, _ in data])
        return sum(correct(q, out[q], [a], k) for q, a, k in data) / len(data)

    def txt_acc(test):
        fs = [f for f in questions.TXT if (f['test_q'] if test else f['train_q'])]
        qs = [(f['test_q'] if test else f['train_q'])[0] for f in fs]
        out = answer_many(model, qs)
        return sum(correct(q, out[q], f['answers'], f['theme']) for q, f in zip(qs, fs)) / len(fs)

    W = {g[0]: g[2] for g in mix.GENS}
    T, qT, items = sum(W.values()), sum(g[2] for g in questions.GENS), _items()
    rows = []
    for g, w in W.items():
        if g == 'old':
            rows += [('  ' + q[0], w / T * q[2] / qT) for q in questions.GENS]
        else:
            rows.append((g, w / T))
    print('fit report for %s, %s training samples' % (path, '%.1fM' % (samples / 1e6) if samples else 'unknown'))
    print('%-11s %6s %7s %7s  %-16s %s' % ('kind', 'share', 'items', 'seen', 'bits train/test', 'right train/test'))
    for g, share in rows:
        k = g.strip()
        it = items.get(g)
        seen = '%.0f' % (samples * share / it) if it and samples else '-'
        b = '-' if g.startswith('  ') else '%.3f / %.3f' % (bits(k, False, 1), bits(k, True, 2))
        a = ('%3.0f%% / %3.0f%%' % (100 * acc(k, False, 3), 100 * acc(k, True, 4)) if k in FIT_ACC else
             '%3.0f%% / %3.0f%%' % (100 * txt_acc(False), 100 * txt_acc(True)) if k == 'facts' else '')
        print('%-11s %5.1f%% %7s %7s  %-16s %s' % (g, 100 * share, it or '-', seen, b, a), flush=True)


# ---------------------------------------------------------------- training
def train(minutes, out, resume=None, peak=1e-3, bs=256, eval_every=0, cfg=None, ctx=None):
    torch.manual_seed(0)
    rng = random.Random(int(time.time()))
    model = load_model(resume, ctx) if resume else Model(cfg or Cfg()).to(DEV)
    print('model', model.c, 'weights', model.weights(), 'on', DEV, flush=True)
    decay = [p for p in model.parameters() if p.dim() == 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.01), dict(params=other, weight_decay=0.0)],
                            lr=peak, betas=(0.9, 0.98), fused=DEV == 'cuda')
    data = Batches(rng, bs)
    t0, step, total, run, evals = time.time(), 0, minutes * 60, None, 0
    while True:
        el = time.time() - t0
        if el > total:
            break
        lr = peak * min(1.0, (step + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * el / total)))
        for g in opt.param_groups:
            g['lr'] = lr
        if eval_every and el > (evals + 1) * eval_every * 60:
            evals += 1
            save_model(model, out, step * bs)
            tot, line = evaluate(model)
            print('  EVAL at %.0f min: %.1f%%  %s' % (el / 60, 100 * tot, line), flush=True)
        x, m = next(data)
        loss = loss_fn(model, x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 100 == 0:
            v = loss.item()
            run = v if run is None else 0.95 * run + 0.05 * v
            if step % 500 == 0:
                print('step %6d  %5.0fs  lr %.5f  loss %.3f' % (step, el, lr, run), flush=True)
    save_model(model, out, step * bs)
    print('saved', out, 'steps', step, 'time %.0fs' % (time.time() - t0), flush=True)
    return model


if __name__ == '__main__':
    cmd = sys.argv[1]
    arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if cmd == 'train':
        shape = arg('--shape')                                   # D,L,H,HID for a new model
        cfg = Cfg(**dict(zip(('D', 'L', 'H', 'HID'), map(int, shape.split(','))))) if shape else None
        ctx = int(arg('--context', 0)) or None                   # letters: a new model's, or a longer one to grow to
        if cfg and ctx:
            cfg.CTX = ctx
        m = train(float(sys.argv[2]), sys.argv[3], resume=arg('--resume'), peak=float(arg('--lr', 1e-3)),
                  bs=int(arg('--batch', 256)), eval_every=float(arg('--eval-every', 0)), cfg=cfg,
                  ctx=ctx if arg('--resume') else None)
        tot, line = evaluate(m, show=15)
        print('eval %.1f%%  %s' % (100 * tot, line))
    elif cmd == 'eval':
        tot, line = evaluate(load_model(sys.argv[2]), show=int(sys.argv[3]) if len(sys.argv) > 3 else 20)
        print('eval %.1f%%  %s' % (100 * tot, line))
    elif cmd == 'fit':
        fit_report(sys.argv[2], samples=float(arg('--samples', 0)) or None)
    elif cmd == 'export':
        print('wrote', export(load_model(sys.argv[2]), sys.argv[3]), 'bytes')
