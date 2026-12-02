"""Short stories for Little, from TinyStories (Ronen Eldan and Yuanzhi Li, 2023; CDLA-Sharing-1.0;
https://huggingface.co/datasets/roneneldan/TinyStories), the version written by GPT-4 only.

  python3 stories.py fetch   download TinyStoriesV2-GPT4-train.txt (2.2 GB) into sources/tinystories/
  python3 stories.py build   write talk/stories.txt (not in the repository, like the books):
                             topic <TAB> mood <TAB> story, one story a line

The dataset was made to show that networks of a few million weights can tell a story that holds
together, in the words a three- or four-year-old knows. Kept: stories of 150 to 400 letters (about
8,600 of 2.7 million; the question and the story share Little's 512-letter window), in ASCII, each
once. The topic is what the story is about: the first word after "a" or "an" and its adjectives in
the first two sentences that the story says three times or more, once as "the <noun>" ("Once there
was a unique little bug. ... the bug ... the bug"), else empty.
The mood is "sad" when its last two sentences say sad, cried, lost, ..., "happy" when they say
happy, smiled, fun, ..., else empty."""
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, 'sources', 'tinystories')
SRC = os.path.join(DIR, 'TinyStoriesV2-GPT4-train.txt')
OUT = os.path.join(HERE, 'talk', 'stories.txt')
URL = 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt'
AGENT = 'little-data/1.0 (small training-data builder)'
SHORTEST, LONGEST = 150, 400

SAD = re.compile(r"\b(sad|sadly|cried|cry|crying|hurt|never|gone|lost|broke|broken|died|sorry|alone|angry|scared)\b")
HAPPY = re.compile(r"\b(happy|smiled|smile|smiling|laughed|fun|glad|loved|joy|best|friends|hugged)\b")
NOT_TOPIC = set('''big little small tiny huge large old young new nice kind good bad mean happy sad funny silly
    pretty beautiful cute ugly brave shy smart wise lazy busy grumpy lonely friendly curious proud rich poor wealthy
    tall short fat thin chubby fluffy furry hairy bald soft hard fast slow strong weak loud quiet red blue green
    yellow pink purple orange brown black white gray grey golden colorful bright dark shiny special unique rare
    fancy famous cool wild clever humble gentle elderly sweet magic magical very lot time day once little'''.split())
SENT = re.compile(r'(?<=[.!?]) ')


def topic(s):
    low = s.lower()
    first = ' '.join(SENT.split(low)[:2])
    for m in re.finditer(r'\b(?:a|an) ((?:[a-z]+ ){0,3}[a-z]+)', first):
        w = next((w for w in m.group(1).split() if w not in NOT_TOPIC), '')   # "a unique little bug"
        if len(w) > 2 and re.search(r'\bthe %s\b' % w, low) and len(re.findall(r'\b%s\b' % w, low)) >= 3:
            return w
    return ''


def mood(s):
    end = ' '.join(SENT.split(s.lower())[-2:])
    return 'sad' if SAD.search(end) else 'happy' if HAPPY.search(end) else ''


def build():
    txt = open(SRC, encoding='utf-8', errors='replace').read()
    seen, out = set(), []
    for s in txt.split('<|endoftext|>'):
        s = re.sub(r'\s+', ' ', s).strip()
        if SHORTEST <= len(s) <= LONGEST and s.isascii() and s[-1] in '.!?"' and s not in seen:
            seen.add(s)
            out.append('%s\t%s\t%s' % (topic(s), mood(s), s))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='ascii') as f:
        f.write('\n'.join(out) + '\n')
    print('wrote %d stories to %s (%d with a topic)' % (len(out), OUT, sum(1 for x in out if x[0] != '\t')))


if __name__ == '__main__':
    if sys.argv[1:] == ['fetch']:
        os.makedirs(DIR, exist_ok=True)
        req = urllib.request.Request(URL, headers={'User-Agent': AGENT})
        with urllib.request.urlopen(req) as r, open(SRC, 'wb') as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
    elif sys.argv[1:] == ['build']:
        build()
    else:
        sys.exit(__doc__)
