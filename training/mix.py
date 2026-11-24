"""Little's training mix.

Everything from questions.py (the hand-written facts, tables, numbers, letters and
"I do not know"), plus:
  - modern knowledge from facts/modern.tsv (built from Wikidata by
    build_facts.py): famous people, inventions and discoveries, companies,
    books, films, paintings, cities, mountains, rivers, moons, World Cups
    and Olympic Games
  - stories:  "tell me a story about a dragon" -> a paragraph from a
              children's book (sources/books.txt, built by books.py)
  - talk:     one character's words in a book -> the next character's
  - reading:  plain book text, 255 letters at a time, so the network learns
              the language; the loss counts every letter

sample() returns (question, answer, kind); for reading, question is None
and answer is the text. 3% of the books are kept for testing.

Run: python3 -I mix.py   -> statistics and samples."""
import collections
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import questions  # noqa: E402
from questions import art, cap, pick_q, style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BOOKS = os.path.join(HERE, 'sources', 'books.txt')
CTX = 256
MAXQ = 140

# ---------------------------------------------------------------- modern facts
REL = collections.defaultdict(list)
for _line in open(os.path.join(questions.FACTS, 'modern.tsv')):
    _r, _s, _a = _line.rstrip('\n').split('\t')
    if _s != _a:
        REL[_r].append((_s, _a))
ELEMENTS = set(s.lower() for s, _ in questions.REL.get('symbol', []))
THE_DESC = re.compile(r'^(capital|study|official|main|first|only|\w+est)\b')


def the(s):
    """'the ' before a common noun (lowercase, or ending in a lowercase word)"""
    if s.lower() in ELEMENTS:
        return ''
    w = s.split()
    return 'the ' if s[:1].islower() or (len(w) > 1 and w[-1][:1].islower()) else ''


def desc_art(d):
    if d[:1].isdigit() or THE_DESC.match(d) or re.match(r'^(Emperor|King|Queen|Pope|President) of', d):
        return 'the ' + d
    return art(d)


def year_of(s):
    m = re.search(r'\b(1[89]\d\d|20\d\d)\b', s)
    return m.group(1) if m else None


def water(a):
    return ('' if a.startswith(('Lake ', 'Lac ')) else 'the ') + a


# relation: (questions, answers); last question = test only.
# {s} subject, {t} 'the ' if wanted, {a} answer, {d} answer with an article
MODERN_T = {
    'who_was': (['who was {s}', 'tell me about {s}', 'who is {s}', 'what was {s} famous for',
                 'do you know {s}', 'what do you know about {s}'],
                ['{D}.', '{S} was {d}.']),
    'who_is': (['who is {s}', 'tell me about {s}', 'what is {s} famous for', 'do you know {s}',
                'who is {s} exactly', 'what do you know about {s}'],
               ['{D}.', '{S} is {d}.']),
    'born': (['when was {s} born', 'what year was {s} born', 'in which year was {s} born', 'birth year of {s}',
              'when is {s} from, what year was he or she born', 'in what year was {s} born'],
             ['In {a}.', '{S} was born in {a}.']),
    'died': (['when did {s} die', 'what year did {s} die', 'in which year did {s} die', 'when did {s} pass away',
              'in what year did {s} die'],
             ['In {a}.', '{S} died in {a}.']),
    'what_is': (['what is {s}', 'tell me about {s}', 'what is {s} exactly', 'explain {s}', 'what do you know about {s}',
                 'what is {s}, please explain'],
                ['{D}.', '{S} is {d}.']),
    'invented': (['who invented {t}{s}', 'who came up with {t}{s}', 'who made the first {s}', 'who created {t}{s}',
                  'who is the inventor of {t}{s}', 'which person invented {t}{s}'],
                 ['{A}.', '{T}{s} was invented by {a}.', 'It was invented by {a}.']),
    'discovered': (['who discovered {t}{s}', 'who found {t}{s}', 'who was the first to find {t}{s}',
                    'who is the discoverer of {t}{s}', 'which person discovered {t}{s}'],
                   ['{A}.', '{T}{s} was discovered by {a}.', 'It was discovered by {a}.']),
    'founded_by': (['who founded {s}', 'who started {s}', 'who set up {s}', 'who are the founders of {s}',
                    'who was the founder of {s}', 'which people founded {s}'],
                   ['{A}.', '{S} was founded by {a}.']),
    'founded_in': (['when was {s} founded', 'what year was {s} founded', 'when did {s} start',
                    'in which year was {s} set up', 'in what year was {s} founded'],
                   ['In {a}.', '{S} was founded in {a}.']),
    'wrote': (['who wrote {s}', 'who is the author of {s}', 'who wrote the book {s}', 'who is the writer of {s}',
               'who was {s} written by', 'which author wrote {s}'],
              ['{A}.', '{S} was written by {a}.', 'It was written by {a}.']),
    'painted': (['who painted {s}', 'who made the painting {s}', 'who is the painter of {s}',
                 'which artist painted {s}', 'who was {s} painted by'],
                ['{A}.', '{S} was painted by {a}.']),
    'directed': (['who directed {s}', 'who made the film {s}', 'who is the director of {s}',
                  'who directed the movie {s}', 'which director made {s}'],
                 ['{A}.', '{S} was directed by {a}.']),
    'film_year': (['when did {s} come out', 'what year did {s} come out', 'when was {s} released',
                   'when was the film {s} made', 'in which year did the film {s} come out'],
                  ['In {a}.', '{S} came out in {a}.']),
    'city_country': (['which country is {s} in', 'where is {s}', 'in what country is {s}', '{s} is in which country',
                      'what country is the city of {s} in', 'what country is {s} in'],
                     ['{A}.', '{S} is in {a}.', 'It is in {a}.']),
    'height': (['how high is {s}', 'how tall is {s}', 'what is the height of {s}', 'how high is the mountain {s}',
                'what height is {s}'],
               ['{A}.', '{S} is {a} high.', 'It is {a} high.']),
    'mountain_country': (['which country is {s} in', 'where is {s}', 'in which country is the mountain {s}',
                          'what country is {s} in'],
                         ['{A}.', '{S} is in {a}.']),
    'length': (['how long is the {s}', 'what is the length of the {s}', 'how long is the river {s}',
                'what length is the {s}', 'how many kilometres long is the {s}'],
               ['{A}.', 'The {s} is {a} long.', 'It is {a} long.']),
    'flows_into': (['where does the {s} flow', 'what does the {s} flow into', 'where does the river {s} end',
                    'into which water does the {s} flow', 'where does the {s} go'],
                   ['Into {w}.', 'The {s} flows into {w}.', 'It flows into {w}.']),
    'moon_of': (['what does {s} orbit', 'which planet does {s} go around', '{s} is a moon of what',
                 'what is {s} a moon of', 'which planet is {s} a moon of'],
                ['{A}.', '{S} is a moon of {a}.', 'It goes around {a}.']),
    'world_cup': (['who won the {s}', 'which country won the {s}', 'who was the winner of the {s}',
                   'which team won the {s}', 'who won the world cup in {y}'],
                  ['{A}.', '{A} won the {s}.', '{A} won it.']),
    'olympics': (['where were the {s}', 'where were the {s} held', 'which city hosted the {s}',
                  'where did the {s} take place', 'in which city were the {s}'],
                 ['In {a}.', 'The {s} were held in {a}.']),
}
MODERN = [r for r in MODERN_T if REL.get(r)]
MODERN_W = {r: len(REL[r]) ** 0.6 for r in MODERN}


def modern_qa(r, s, a, rng, test):
    t = the(s)
    f = dict(s=s, S=cap(s), t=t, T=cap(t) if t else '', a=a, A=cap(a), d=desc_art(a), D=cap(desc_art(a)),
             w=water(a), y=year_of(s) or '')
    qs, ans = MODERN_T[r]
    if r == 'world_cup' and 'Women' in s:
        qs = qs[:-2] + ['who won the women\'s world cup in {y}', qs[-1]]
    if r in ('world_cup',) and not f['y']:
        qs = [q for q in qs if '{y}' not in q]
    q = pick_q(qs, rng, test).format(**f)
    t_ans = rng.choice(ans)
    a2 = t_ans.format(**f)
    return q, a2[0].upper() + a2[1:]


def g_modern(rng, test):
    r = rng.choices(MODERN, weights=[MODERN_W[x] for x in MODERN])[0]
    s, a = rng.choice(REL[r])
    q, a2 = modern_qa(r, s, a, rng, test)
    return q, a2, 'modern'


# reverse: what did X write / invent / direct / paint
BY = collections.defaultdict(lambda: collections.defaultdict(list))
for _r in ('wrote', 'invented', 'directed', 'painted', 'discovered'):
    for _s, _a in REL.get(_r, []):
        if ' and ' not in _a:
            BY[_r][_a].append(_s)
REV_T = {
    'wrote': (['what did {p} write', 'which books did {p} write', 'name a book by {p}', 'what books are by {p}'],
              ['{P} wrote {x}.', '{X}.']),
    'invented': (['what did {p} invent', 'what was invented by {p}', 'what is {p} known for inventing',
                  'name an invention of {p}'], ['{P} invented {x}.', '{X}.']),
    'directed': (['what films did {p} direct', 'which movies did {p} make', 'name a film by {p}',
                  'what did {p} direct'], ['{P} directed {x}.', '{X}.']),
    'painted': (['what did {p} paint', 'name a painting by {p}', 'which paintings did {p} make',
                 'what is a famous painting by {p}'], ['{P} painted {x}.', '{X}.']),
    'discovered': (['what did {p} discover', 'what was discovered by {p}', 'name a discovery of {p}',
                    'what is {p} known for discovering'], ['{P} discovered {x}.', '{X}.']),
}


def g_modern_rev(rng, test):
    r = rng.choice(list(REV_T))
    p = rng.choice(sorted(BY[r]))
    things = BY[r][p][:]
    rng.shuffle(things)
    things = things[:3]
    if r in ('invented', 'discovered'):
        things = [the(x) + x for x in things]
    x = questions.list_and(things)
    qs, ans = REV_T[r]
    q = pick_q(qs, rng, test).format(p=p)
    a = rng.choice(ans).format(p=p, P=cap(p), x=x, X=cap(x))
    return q, a, 'modern'


# ---------------------------------------------------------------- books
def load_books():
    books, cur = [], None
    if not os.path.exists(BOOKS):
        return []
    for line in open(BOOKS, encoding='ascii'):
        line = line.rstrip('\n')
        if line.startswith('@@ '):
            cur = (line[3:], [])
            books.append(cur)
        elif cur:
            cur[1].append(line)
    return books


BOOKS_ALL = load_books()
_r = random.Random(11)
_ids = list(range(len(BOOKS_ALL)))
_r.shuffle(_ids)
TEST_BOOKS = [BOOKS_ALL[i] for i in sorted(_ids[:max(1, len(_ids) * 3 // 100)])] if BOOKS_ALL else []
TRAIN_BOOKS = [BOOKS_ALL[i] for i in sorted(_ids[len(TEST_BOOKS):])] if BOOKS_ALL else []

TOPICS = ('dog cat horse bird fox wolf bear rabbit mouse owl pig cow duck hen frog fish lion tiger elephant '
          'monkey dragon giant witch wizard fairy princess prince king queen knight castle ship sea island '
          'forest garden tree flower river mountain snow rain storm moon star sun night school teacher '
          'boy girl baby mother father grandmother brother sister friend dinner cake bread apple toy doll '
          'ball game train boat house door window treasure gold book letter christmas birthday party').split()
STORY_Q = ['tell me a story', 'tell me a story about {a}', 'tell me something about {a}', 'a story about {a} please',
           'can you tell me a story about {a}', 'once upon a time there was {a}', 'say something about {p}',
           'tell me a little story', 'write a short story about {a}', 'make up a story about {a}']
NO_ART = {'gold', 'snow', 'rain', 'christmas', 'dinner', 'bread', 'treasure'}
THE_ONE = {'sun', 'moon', 'sea'}


def topic(w):
    return w if w in NO_ART else 'the ' + w if w in THE_ONE else art(w)


def index_books(books):
    story = collections.defaultdict(list)       # topic -> [(book, paragraph)]
    plain = []                                  # paragraphs good for a story
    talk = []                                   # (book, paragraph) followed by a reply
    words = re.compile(r"[a-z]+")
    for b, (_, ps) in enumerate(books):
        for i, p in enumerate(ps):
            if 60 <= len(p) <= 230 and '"' not in p and p[0].isupper() and "'" not in p[:2]:
                plain.append((b, i))
                for w in set(words.findall(p.lower())):
                    if w in TOPIC_SET:
                        story[w].append((b, i))
            if i + 1 < len(ps) and p.count('"') >= 2 and ps[i + 1].count('"') >= 2:
                talk.append((b, i))
    return story, plain, talk


TOPIC_SET = set(TOPICS)
IDX = {False: index_books(TRAIN_BOOKS), True: index_books(TEST_BOOKS)}


def speech(p):
    return ' '.join(x.strip() for x in re.findall(r'"([^"]+)"', p)).strip()


def g_story(rng, test):
    books = TEST_BOOKS if test else TRAIN_BOOKS
    story, plain, _ = IDX[test]
    t = rng.choice(STORY_Q)
    if '{' in t:
        w = rng.choice([w for w in TOPICS if story[w]])
        b, i = rng.choice(story[w])
        q = t.format(a=topic(w), p=w if w in NO_ART | THE_ONE else questions.plural_of(w))
    else:
        b, i = rng.choice(plain)
        q = t
    return q, books[b][1][i], 'story'


def g_talk(rng, test):
    books = TEST_BOOKS if test else TRAIN_BOOKS
    _, _, talk = IDX[test]
    while True:
        b, i = rng.choice(talk)
        q, a = speech(books[b][1][i]), speech(books[b][1][i + 1])
        if 2 <= len(q) <= MAXQ and 2 <= len(a) <= 200 and len(q) + len(a) + 2 <= CTX:
            return q, a, 'talk'


def g_read(rng, test):
    books = TEST_BOOKS if test else TRAIN_BOOKS
    _, ps = rng.choice(books)
    i = rng.randrange(len(ps))
    text = ''
    while i < len(ps) and len(text) < CTX:
        text += ps[i] + '\n'
        i += 1
    return None, text[:CTX - 1], 'read'


# ---------------------------------------------------------------- mixture
GENS = [  # name, function, share of the samples
    ('old', None, 0.50),            # everything questions.py makes, in its proportions
    ('modern', g_modern, 0.20),
    ('modern_rev', g_modern_rev, 0.03),
    ('story', g_story, 0.05),
    ('talk', g_talk, 0.10),
    ('read', g_read, 0.12),
]
if not BOOKS_ALL:
    GENS = [g for g in GENS if g[0] not in ('story', 'talk', 'read')]


def sample(rng, test=False, kind=None):
    while True:
        if kind:
            name, fn = kind, dict((g[0], g[1]) for g in GENS)[kind]
        else:
            name, fn, _ = rng.choices(GENS, weights=[g[2] for g in GENS])[0]
        if name == 'old':
            return questions.sample(rng, test)
        q, a, k = fn(rng, test)
        if q is None:
            return q, a, k
        if name in ('modern', 'modern_rev'):
            q = style(q, rng, test)
        if len(q) <= MAXQ and len(q) + len(a) + 2 <= CTX and all(32 <= ord(c) <= 126 for c in q + a):
            return q, a, k


def eval_set(n_per_kind=60, seed=321):
    """(question, [answers], kind) for the modern facts, test phrasings only"""
    rng = random.Random(seed)
    out, seen = [], set()
    for name in ('modern', 'modern_rev'):
        while sum(1 for o in out if o[2] == name) < (n_per_kind * 3 if name == 'modern' else n_per_kind):
            q, a, k = sample(rng, True, name)
            if q.lower() not in seen:
                seen.add(q.lower())
                out.append((q, [a], name))
    return out


if __name__ == '__main__':
    rng = random.Random(1)
    print('modern relations:', {r: len(REL[r]) for r in MODERN})
    print('books: %d for training, %d for testing; story paragraphs %d, talk pairs %d' %
          (len(TRAIN_BOOKS), len(TEST_BOOKS), len(IDX[False][1]), len(IDX[False][2])))
    c, lens = collections.Counter(), []
    for _ in range(20000):
        q, a, k = sample(rng)
        c[k] += 1
        lens.append(len(a) + 1 if q is None else len(q) + len(a) + 2)
    print('mix:', dict(c))
    print('mean length %.1f, max %d' % (sum(lens) / len(lens), max(lens)))
    for name, _, _ in GENS:
        for t in (False, True):
            for _ in range(3 if name in ('modern', 'talk', 'story') else 1):
                q, a, _ = sample(rng, t, name)
                print('  %-10s %-5s %-60s -> %s' % (name, 'TEST' if t else '', q, a[:150]))
