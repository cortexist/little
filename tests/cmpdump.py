"""Compares score dumps (DUMP=FILE of little-dump) letter by letter
(Python 2.4 or later).

  python3 cmpdump.py A.dump B.dump [C.dump ...]
  VOCAB=97 python3 cmpdump.py ...     for a network from before v10 (148 tokens since)

For each file after the first: for how many letters the best letter is the
same as in A, the largest score difference until then, and where they part,
how close the best two letters of A were there.
"""
import os
import sys
import array

VOCAB = int(os.environ.get('VOCAB', '148'))


def load(name):
    a = array.array('f')
    data = open(name, 'rb').read()
    if hasattr(a, 'frombytes'):
        a.frombytes(data)
    else:
        a.fromstring(data)              # Python 2
    return [a[i:i + VOCAB] for i in range(0, len(a), VOCAB)]


def best(x):
    b = 0
    for i in range(len(x)):
        if x[i] > x[b]:
            b = i
    return b


def largest(x, y):
    d = 0.0
    for i in range(len(x)):
        d = max(d, abs(x[i] - y[i]))
    return d


a = load(sys.argv[1])
for name in sys.argv[2:]:
    b = load(name)
    n = min(len(a), len(b))
    worst = 0.0
    i = 0
    while i < n and best(a[i]) == best(b[i]):
        worst = max(worst, largest(a[i], b[i]))
        i += 1
    msg = '%s: %d and %d letters; ' % (name, len(a), len(b))
    if i == n:
        msg += 'the same best letter at all %d; largest score difference %.2e' % (n, worst)
    else:
        s = list(a[i])
        s.sort()
        msg += ('the same best letter for %d letters, largest score difference until then %.2e; '
                'at letter %d the best two of the first were %.5f apart (scores about %.1f), '
                'the difference there %.2e') % (i, worst, i, s[-1] - s[-2], s[-1], largest(a[i], b[i]))
    sys.stdout.write(msg + '\n')
