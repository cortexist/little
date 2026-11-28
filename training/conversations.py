"""Everyday dialogues from "Everyday Conversations: Learning American
English" (U.S. Department of State, Office of English Language Programs,
2013; a U.S. government work in the public domain).

  python3 conversations.py fetch   download the book's PDF into sources/conversations/
  python3 conversations.py build   write talk/everyday.txt (needs pdftotext, from poppler)

The PDF is the original InDesign file, so its text is exact; the Internet
Archive's OCR of it (the _djvu.txt and _hocr.html files) is not needed.
In the text, every dialogue is a run of "SPEAKER: words" lines with wrapped
lines after them, and each sits on a page of its own with language notes
(left out). The headings are taken from the contents page. Pages end in a
form feed, and InDesign's tab marks show up as bell characters. Pronunciation hints in brackets
("$11.35 [eleven thirty-five]") and the one stage direction are dropped.

The photos in the book are licensed from photo agencies and not public
domain; only the text is used."""
import os
import re
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, 'sources', 'conversations')
PDF = os.path.join(DIR, 'everyday_conversations.pdf')
OUT = os.path.join(HERE, 'talk', 'everyday.txt')
URL = ('https://archive.org/download/EverydayConversationsInEnglish/'
       'Everyday%20Conversations%20in%20English.pdf')
AGENT = 'little-data/1.0 (small training-data builder)'

LABEL = re.compile(r'^\d*([A-Z][A-Z.]*(?: [A-Z.]+)*):\s*(.*)$')
HEADING = re.compile(r'^\d*Dialogue (\d+-\d+):[\s\x07]*(.*?)\s*$', re.M)
NOTES = re.compile(r'^\d*LANGUAGE NOTES')
ASCII = {'‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '--',
         '…': '...', ' ': ' '}


def fetch():
    os.makedirs(DIR, exist_ok=True)
    req = urllib.request.Request(URL, headers={'User-Agent': AGENT})
    data = urllib.request.urlopen(req, timeout=300).read()
    if not data.startswith(b'%PDF'):
        sys.exit('not a PDF')
    open(PDF, 'wb').write(data)
    print('wrote', PDF, len(data), 'bytes')


def tidy(s):
    s = ''.join(ASCII.get(c, c) for c in s)
    s = re.sub(r'\s*\[[^\]]*\]', '', s)         # pronunciation hints, stage directions
    s = ' '.join(s.split())
    s = s.replace(' --', ' -- ').replace('-- ', ' -- ')
    return ' '.join(s.split())


def name(label):
    """PROFESSOR AUSTIN -> Professor Austin, HOTEL RECEPTIONIST -> Hotel receptionist"""
    words = label.title().split()
    if label == 'TICKET SALES':
        return 'Ticket seller'
    if label.split()[0] in ('HOTEL', 'POSTAL'):
        words = [words[0]] + [w.lower() for w in words[1:]]
    return ' '.join(words)


def dialogues(text):
    """[(number, title, [(speaker, words)])] in book order. The page
    headings are unreliable (most sit on the photo page before the lines,
    and 1-5's is not text at all), so the headings come from the contents
    page, which lists all 30 in order, and every later page with lines
    holds one whole dialogue. On a page, a heading or the language notes
    end the lines; the notes of the dialogue before can come first."""
    pages = text.split('\x0c')
    first = next(i for i, p in enumerate(pages) if len(HEADING.findall(p)) > 20)
    headings = HEADING.findall(pages[first])
    bodies = []
    for page in pages[first + 1:]:
        turns, open_ = [], False
        for line in page.split('\n'):
            line = line.replace('\x07', ' ').strip()
            m = LABEL.match(line)
            if m:
                turns.append([name(m.group(1)), m.group(2)])
                open_ = True
            elif HEADING.match(line) or NOTES.match(line):
                open_ = False
            elif open_ and line and not line.isdigit():
                turns[-1][1] += ' ' + line
        if turns:
            bodies.append(turns)
    if len(bodies) != len(headings):
        sys.exit('%d headings but %d pages of dialogue' % (len(headings), len(bodies)))
    return [(n, tidy(t), merge([(who, tidy(w)) for who, w in ts if tidy(w)]))
            for (n, t), ts in zip(headings, bodies)]


def merge(turns):
    """one turn per speaker in a row: in 2-5 the book gives Julia two"""
    out = []
    for who, words in turns:
        if out and out[-1][0] == who:
            out[-1] = (who, out[-1][1] + ' ' + words)
        else:
            out.append((who, words))
    return out


def build():
    text = subprocess.run(['pdftotext', '-raw', '-enc', 'UTF-8', PDF, '-'], check=True,
                          capture_output=True).stdout.decode('utf-8')
    ds = dialogues(text)
    with open(OUT, 'w') as f:
        f.write('# Everyday Conversations: Learning American English, U.S. Department of\n'
                '# State (public domain). Built by ../conversations.py from the book\'s PDF.\n'
                '# One dialogue per "# number title" block, one turn per line:\n'
                '# "Speaker: words".\n')
        for n, title, turns in ds:
            f.write('\n# %s %s\n' % (n, title))
            for who, words in turns:
                f.write('%s: %s\n' % (who, words))
    print('wrote', OUT, len(ds), 'dialogues,', sum(len(t) for _, _, t in ds), 'turns')


if __name__ == '__main__':
    {'fetch': fetch, 'build': build}[sys.argv[1]]()
