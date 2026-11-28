"""Interviews from "American Teens Talk!" by Nancy Ackles (U.S. Department
of State, Office of English Language Programs, 2016): 30 American
teenagers answer questions about their everyday lives. The publication
"may be reproduced with proper attribution" (see DATA_LICENSES.md).

  python3 teens.py fetch   download the book's PDF into sources/teens/
  python3 teens.py build   write talk/teens.txt (needs pdftohtml, from poppler)

The PDF was typeset in InDesign, so its text is exact; no OCR. The book
marks questions and answers only by their look: questions are blue Myriad
Pro, answers dark grey Myriad Pro (italic inside an answer is a title), a
teen's name and age are in the large Lavanderia script. The glossary ("A
Few Words") and discussion questions are smaller type and are left out,
and so are the asterisks that point to the glossary.

talk/teens.txt uses the format of talk/everyday.txt: "# Name, age", then
"Interviewer: question" and "Name: answer" lines. In "Four Friends" each
friend's reply is a line of its own."""
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, 'sources', 'teens')
PDF = os.path.join(DIR, 'american_teens_talk.pdf')
OUT = os.path.join(HERE, 'talk', 'teens.txt')
# the State Department's file, as mirrored by funeasyenglish.com (the
# department's own site refuses automated downloads)
URL = ('https://funeasyenglish.com/new-american-english-standard-activities-reading-'
       'us-state-department-american-teens-talk-72-pages.pdf')
AGENT = 'Mozilla/5.0 (X11; Linux x86_64) little-data/1.0'

QUESTION = ('MyriadPro', 21, '#2574c3')
ANSWER = ('MyriadPro', 21, '#231f20')
TITLE = ('MyriadPro-It', 21, '#231f20')          # a book or film title in an answer
NAME = 'Lavanderia'

ASCII = {'‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '--',
         '…': '...', ' ': ' ', '½': ' 1/2'}


def fetch():
    os.makedirs(DIR, exist_ok=True)
    req = urllib.request.Request(URL, headers={'User-Agent': AGENT})
    data = urllib.request.urlopen(req, timeout=300).read()
    if not data.startswith(b'%PDF'):
        sys.exit('not a PDF')
    open(PDF, 'wb').write(data)
    print('wrote', PDF, len(data), 'bytes')


def ascii(s):
    s = ''.join(ASCII.get(c, c) for c in s)
    s = unicodedata.normalize('NFKD', s)
    return ''.join(c for c in s if 32 <= ord(c) <= 126)


def lines(pdf):
    """(kind, text) in reading order: left column, then right, page by page"""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['pdftohtml', '-xml', '-i', '-q', '-nodrm', pdf, os.path.join(tmp, 'book')],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        root = ET.parse(os.path.join(tmp, 'book.xml')).getroot()
    fonts = {f.get('id'): (f.get('family').split('+')[-1], int(f.get('size')), f.get('color'))
             for f in root.iter('fontspec')}
    for page in root.iter('page'):
        mid = int(page.get('width')) // 2
        items = sorted((int(t.get('left')) >= mid, int(t.get('top')), int(t.get('left')),
                        fonts[t.get('font')], ''.join(t.itertext())) for t in page.iter('text'))
        for _, _, _, font, text in items:
            kind = ('q' if font == QUESTION else 'a' if font in (ANSWER, TITLE) else
                    'n' if font[0] == NAME and font[1] >= 72 else None)
            if kind:
                yield kind, text


def interviews(pdf):
    """[(heading, [(kind, text)])]: kind 'q' a question, 'a' an answer"""
    out, name, turns = [], '', None
    for kind, text in lines(pdf):
        if kind == 'n':                         # "Bianca," then "17"
            if name.endswith(',') and not turns:
                name = name + ' ' + text.strip()
                out[-1] = (name, turns)
            else:
                name, turns = text.strip(), []
                out.append((name, turns))
            continue
        if turns is None:
            continue
        if turns and turns[-1][0] == kind:
            turns[-1][1] += ' ' + text
        else:
            turns.append([kind, text])
    return [(h, [(k, tidy(t)) for k, t in ts]) for h, ts in out]


def tidy(s):
    s = ascii(s).replace('*', '')
    return ' '.join(s.split())


SPEAKER = re.compile(r'(?:^|(?<=[.!?)] ))([A-Z][a-z]+): ')


def speakers(who, text):
    """[(name, words)]: in "Four Friends" each friend's reply starts "Des: ",
    and gets its own line"""
    if not SPEAKER.match(text):
        return [(who, text)]
    parts = SPEAKER.split(text)[1:]
    return [(parts[i], parts[i + 1].strip()) for i in range(0, len(parts), 2)]


def build():
    with open(OUT, 'w') as f:
        f.write('# American Teens Talk! by Nancy Ackles, U.S. Department of State, Office\n'
                '# of English Language Programs (2016); reproduced with attribution, as the\n'
                '# publication allows. Built by ../teens.py from the PDF\'s text.\n')
        n = 0
        for heading, turns in interviews(PDF):
            who = heading.split(',')[0]
            f.write('\n# %s\n' % heading)
            for kind, text in turns:
                if kind == 'q':
                    f.write('Interviewer: %s\n' % text)
                    n += 1
                else:
                    for name, words in speakers(who, text):
                        f.write('%s: %s\n' % (name, words))
    print('wrote', OUT, n, 'questions')


if __name__ == '__main__':
    {'fetch': fetch, 'build': build}[sys.argv[1]]()
