"""Train Little: about 11 million weights, 4-bit layer weights,
256 letters of context, on a CUDA GPU (CPU works, slowly). The data comes
from mix.py.

  python3 train.py train MINUTES OUT.pt [--resume IN.pt] [--lr 1e-3] [--batch 256]
                                        [--eval-every MINUTES]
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
import questions  # noqa: E402
import weights  # noqa: E402

VOCAB = 97
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def encode(s):
    return [1 if c == '\n' else ord(c) - 30 for c in s]


def decode(ids):
    return ''.join('\n' if i == 1 else chr(i + 30) for i in ids if i > 0)


STOP = set('a an the it is are was of in on and to its it\'s they there people speak use money capital city '
           'called comes after before has have says say lives eats one two answer number letter letters starts '
           'ends with month day the'.split())


def words_of(s):
    return re.findall(r"[a-z0-9]+", s.lower())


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


UNKNOWN_START = ('i do not', 'i have never', 'sorry', 'hmm')


def correct(q, gen, refs, kind=None):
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
        key = [w for w in rw if w not in STOP and w not in qw]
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
    texts = [mix.g_read(rng, True)[1] for _ in range(n)]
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


def evaluate(model, show=0):
    es = eval_set() + mix.eval_set()
    ans = answer_many(model, [e[0] for e in es])
    by, bad = {}, []
    for q, refs, kind in es:
        ok = correct(q, ans[q], refs, kind)
        by.setdefault(kind, [0, 0])
        by[kind][0] += ok
        by[kind][1] += 1
        if not ok:
            bad.append((kind, q, ans[q], refs[0]))
    tot = sum(v[0] for v in by.values()) / sum(v[1] for v in by.values())
    if show:
        random.Random(0).shuffle(bad)
        for b in bad[:show]:
            print('   x [%s] %s -> %s   (want: %s)' % b)
    return tot, '  '.join('%s %d%%' % (k, 100 * v[0] / v[1]) for k, v in by.items()) + \
        '  reading %.2f bits/letter' % read_loss(model)


# ---------------------------------------------------------------- files
def save_model(m, path):
    torch.save(dict(cfg=vars(m.c), sd=m.state_dict()), path)


def load_model(path):
    ck = torch.load(path, map_location='cpu')
    m = Model(Cfg(**ck['cfg']))
    m.load_state_dict(ck['sd'])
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
    weights.write(path, c.D, c.L, c.H, c.HID, c.CTX, blocks, c.BITS)
    return os.path.getsize(path)


# ---------------------------------------------------------------- training
def train(minutes, out, resume=None, peak=1e-3, bs=256, eval_every=0, cfg=None):
    torch.manual_seed(0)
    rng = random.Random(int(time.time()))
    model = load_model(resume) if resume else Model(cfg or Cfg()).to(DEV)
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
            save_model(model, out)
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
    save_model(model, out)
    print('saved', out, 'steps', step, 'time %.0fs' % (time.time() - t0), flush=True)
    return model


if __name__ == '__main__':
    cmd = sys.argv[1]
    arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if cmd == 'train':
        m = train(float(sys.argv[2]), sys.argv[3], resume=arg('--resume'), peak=float(arg('--lr', 1e-3)),
                  bs=int(arg('--batch', 256)), eval_every=float(arg('--eval-every', 0)))
        tot, line = evaluate(m, show=15)
        print('eval %.1f%%  %s' % (100 * tot, line))
    elif cmd == 'eval':
        tot, line = evaluate(load_model(sys.argv[2]), show=int(sys.argv[3]) if len(sys.argv) > 3 else 20)
        print('eval %.1f%%  %s' % (100 * tot, line))
    elif cmd == 'export':
        print('wrote', export(load_model(sys.argv[2]), sys.argv[3]), 'bytes')
