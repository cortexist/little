"""Writes a copy of little.c for tests (Python 2.4 or later).

  python3 make_dump.py little.c little-dump.c

The copy is the same program with two additions, set in the environment:
  DUMP=FILE  the scores (float32, one per token: 97 or 148) of every letter written go to FILE,
             so two builds can be compared letter by letter
  FRESH=1    every question starts a new conversation, so that one
             changed answer does not change the ones after it
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, 'little.c has changed; make_dump.py does not find:\n' + old
    s = s.replace(old, new)


old = '''int little_next(void)
{
    int i, best = 0;
    float t, sum = 0.0f, r;
'''
rep(old, old + '''    { static FILE *df; if (!df && getenv("DUMP")) df = fopen(getenv("DUMP"), "wb");
      if (df) { fwrite(score, sizeof(float), little_vocab, df); fflush(df); } }
''')
rep('''void little_end(int finished)
{
''', '''static void little_end_(int finished);
void little_end(int finished)
{
    little_end_(finished);
    if (getenv("FRESH")) little_forget();
}
static void little_end_(int finished)
{
''')
open(dst, 'w').write(s)
