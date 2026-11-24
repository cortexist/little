"""Children's and young adult books from Project Gutenberg, which are in
the public domain in the United States, cleaned into plain paragraphs.

  python3 books.py select   choose books from sources/gutenberg/pg_catalog.csv
                            and write books.tsv (the list used)
  python3 books.py fetch    download them into sources/gutenberg/txt/
  python3 books.py build    clean them into sources/books.txt

Cleaning removes the Project Gutenberg header, licence and name (their
licence asks for this when the text is used without them), illustrations,
notes and headings, and turns the text into the 95 printable ASCII
letters. Paragraphs with racial slurs or caricatured dialect, common in
books of this age, are dropped, and books with many of them are left out
entirely.

sources/books.txt has one paragraph per line, and a line "@@ id title"
before each book."""
import csv
import os
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
GB = os.path.join(HERE, 'sources', 'gutenberg')
TXT = os.path.join(GB, 'txt')
LIST = os.path.join(HERE, 'books.tsv')
OUT = os.path.join(HERE, 'sources', 'books.txt')
MIRROR = 'https://gutenberg.pglaf.org/cache/epub/%d/pg%d.txt'
AGENT = 'little-books/1.0 (small training-data builder)'
HOW_MANY = 1500

CORE = ("Children's Literature", "Children's Fiction", "Children's Book Series", "Children's Picture Books",
        "Children's Myths, Fairy Tales, etc.", 'Fairy tales', "Children's stories", 'Juvenile fiction')
NOT = ('Religion', 'Bible', 'Warfare', 'How To', 'Instructional', 'Poetry', 'Drama', 'Plays', 'Periodicals',
       'Textbooks', 'Readers (Primary)', 'Sermons', 'Hymns', 'Cooking', 'Etiquette', 'Biographies',
       "Harper's Young People", 'Slavery', 'Lynching')
# Books built on racial caricature
NOT_AUTHORS = ('Bannerman, Helen', 'Finley, Martha', 'Harris, Joel Chandler', 'Dixon, Thomas',
               'Burton, Richard Francis')
NOT_TITLES = re.compile(r'sambo|pickaninn|darkey|darkie|nigger|topsy|uncle remus|ten little|golliwogg|'
                        r'injun|redskin|squaw', re.I)

# Paragraph filters
SLUR = re.compile(r"\b(nigg(?!ard)\w*|darkey\w*|darkie\w*|darky|darkies|pickaninn\w*|japs?|"
                  r"squaws?|redskins?|injuns?|savages|half-breeds?|mulattos?|mulattoes|negress\w*|kaffirs?|"
                  r"hottentots?|coolies?|chinam[ae]n|dagos?|wops?|sambo|mammy|gypsies|gypsy|gipsy|gipsies|"
                  r"wench\w*|yids?|sheenys?|spics?)\b", re.I)
DIALECT = re.compile(r"\b(dat|dis|dem|dey|gwine|lawd|massa|marse|chile|yo'|sho'|ter|wid|de|ob|fo'|"
                     r"'em|kin'|wuz|ole)\b", re.I)
JUNK = re.compile(r'gutenberg|illustration|transcriber|e-?text|e-?book|www\.|http|copyright|'
                  r'produced by|proofread|\[\d+\]|footnote|^chapter\b|^contents\b|^index\b|^the end\b', re.I)

ASCII = {'‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '--', '―': '--', '‐': '-', '…': '...',
         'æ': 'ae', 'Æ': 'Ae', 'œ': 'oe', 'Œ': 'Oe', 'ß': 'ss', '£': 'L', '½': ' 1/2', '¼': ' 1/4', '¾': ' 3/4',
         ' ': ' ', ' ': ' ', '​': ''}


def select():
    rows = list(csv.DictReader(open(os.path.join(GB, 'pg_catalog.csv'), encoding='utf-8')))
    core, more = [], []
    for r in rows:
        if r['Type'] != 'Text' or r['Language'] != 'en':
            continue
        tags = r['Bookshelves'] + ';' + r['Subjects']
        if any(n in tags for n in NOT) or any(a in r['Authors'] for a in NOT_AUTHORS) or NOT_TITLES.search(r['Title']):
            continue
        if any(c in tags for c in CORE):
            core.append(r)
        elif 'Children & Young Adult' in tags:
            more.append(r)
    rng = random.Random(1)
    rng.shuffle(core)
    rng.shuffle(more)
    chosen = (core + more)[:HOW_MANY]
    chosen.sort(key=lambda r: int(r['Text#']))
    with open(LIST, 'w') as f:
        f.write('id\ttitle\tauthors\n')
        for r in chosen:
            f.write('%s\t%s\t%s\n' % (r['Text#'], ' '.join(r['Title'].split()), r['Authors']))
    print(len(core), 'core,', len(more), 'more; chose', len(chosen))


def listed():
    return [l.rstrip('\n').split('\t') for l in open(LIST)][1:]


def fetch_one(n):
    req = urllib.request.Request(MIRROR % (n, n), headers={'User-Agent': AGENT})
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(req, timeout=180).read()
            open(os.path.join(TXT, '%d.txt' % n), 'wb').write(data)
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                break
            time.sleep(20 * (attempt + 1))
        except OSError:
            time.sleep(20 * (attempt + 1))
    time.sleep(1)


def fetch():
    """three downloads at a time; the server gives each about 60 KB/s"""
    import concurrent.futures
    os.makedirs(TXT, exist_ok=True)
    todo = [int(b[0]) for b in listed() if not os.path.exists(os.path.join(TXT, '%s.txt' % b[0]))]
    print(len(todo), 'to fetch', flush=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for k, _ in enumerate(pool.map(fetch_one, todo)):
            if k % 100 == 0:
                print(k, flush=True)


def ascii(s):
    s = ''.join(ASCII.get(ch, ch) for ch in s)
    s = unicodedata.normalize('NFKD', s)
    return ''.join(ch for ch in s if 32 <= ord(ch) <= 126)


def paragraphs(text):
    """the book's paragraphs, or None if it is not a public domain text"""
    m = re.search(r'\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n', text, re.I)
    e = re.search(r'\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG', text, re.I)
    if not m or not e:
        return None
    if re.search(r'copyrighted project gutenberg', text[:m.start()], re.I):
        return None
    body = text[m.end():e.start()]
    body = re.sub(r'\[Illustration[^\]]*\]', ' ', body, flags=re.S)
    out = []
    for p in re.split(r'\n\s*\n', body):
        p = ascii(' '.join(p.split()))
        p = p.replace('_', '').replace('*', '').strip()
        p = re.sub(r'\s+', ' ', p)
        letters = sum(c.isalpha() for c in p)
        if letters < 12 or JUNK.search(p):
            continue
        if sum(c.isupper() for c in p) > 0.5 * letters:        # headings
            continue
        if not re.search(r'[.!?"\']$', p):                     # lists, captions, broken lines
            continue
        out.append(p)
    return out


def build():
    kept = dropped_books = 0
    stats = []
    with open(OUT, 'w') as f:
        for n, title, _ in listed():
            path = os.path.join(TXT, '%s.txt' % n)
            if not os.path.exists(path):
                continue
            ps = paragraphs(open(path, encoding='utf-8', errors='replace').read())
            if not ps:
                continue
            bad = sum(1 for p in ps if SLUR.search(p) or len(DIALECT.findall(p)) >= 3)
            size = sum(len(p) for p in ps)
            if size < 5000 or bad > max(3, len(ps) // 50):
                dropped_books += 1
                stats.append((bad, n, title))
                continue
            ps = [p for p in ps if not SLUR.search(p) and len(DIALECT.findall(p)) < 3]
            f.write('@@ %s %s\n' % (n, ascii(title)))
            for p in ps:
                f.write(p + '\n')
            kept += 1
    print('kept %d books, %.1f MB; left out %d with many bad paragraphs' %
          (kept, os.path.getsize(OUT) / 1e6, dropped_books))
    for bad, n, title in sorted(stats, reverse=True)[:15]:
        print('  %4d %s %s' % (bad, n, title[:60]))


if __name__ == '__main__':
    {'select': select, 'fetch': fetch, 'build': build}[sys.argv[1]]()
