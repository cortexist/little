"""Simple question-and-answer exchanges from HuggingFaceTB's "everyday-conversations-llama3.1-2k"
(Apache-2.0; https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k).

  python3 assistant_talk.py fetch   download the rows into sources/assistant/ (JSON, from the dataset viewer)
  python3 assistant_talk.py build   write talk/assistant.txt (not in the repository, like the books)

Each conversation (a user greets, then asks 2-4 questions) is cut into single exchanges, since
Little answers one question at a time and keeps nothing between them. Left out:
  greeting  "Hi" -> "Hello! How can I help you today?", thousands of the same
  context   questions that lean on an earlier turn ("What about dogs?", "Is it hard?")
  thanks    "Thanks!" -> "You're welcome!" (talk.txt has these)
  now       answers about the present or the newest things (smartphones, apps, streaming,
            "nowadays"): Little runs on a late-1990s PC and stays blurry about the present
  persona   the assistant speaking as a person or as a big AI service; "I'm just a language model,
            I don't have personal preferences, but" becomes "I'm a little language model, so I don't
            have a favorite, but"
  long      still longer than Little's 256-letter window after the answer is cut after a whole
            sentence (answers lead with the main point, so the first sentences stand alone)
A question's leading "Okay, I'll try that." or "That sounds delicious." is dropped, so the question
after it is kept. Accented letters are folded to ASCII."""
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, 'sources', 'assistant')
OUT = os.path.join(HERE, 'talk', 'assistant.txt')
NAME = 'HuggingFaceTB/everyday-conversations-llama3.1-2k'
API = 'https://datasets-server.huggingface.co/rows?dataset=%s&config=default&split=%s&offset=%d&length=100'
AGENT = 'little-data/1.0 (small training-data builder)'
SPLITS = {'train_sft': 2260, 'test_sft': 119}
CTX, MAXQ = 256, 140

GREETING = re.compile(r"^(hi|hello|hey|hi there|hello there|hey there|good (morning|afternoon|evening))[!. ]*$", re.I)
THANKS = re.compile(r"^(thanks|thank you|ok|okay|great|cool|awesome|perfect|got it|sounds good|that'?s (great|helpful|good))\b", re.I)
CONTEXT = re.compile(r"^(what about|how about|and |so |also |is it|are they|does it|do they|can it|can they|will it|"
                     r"was it|were they|is that|are those|that |it |they |this |these |those |what else|anything else|"
                     r"yes|no|sure|really|why is that|how so|like what|such as|which one|what kind)\b", re.I)
NOW = re.compile(r"\b(smartphones?|phone apps?|apps?|app store|streaming|stream|social media|instagram|tiktok|"
                 r"facebook|twitter|youtube|netflix|spotify|uber|wi-?fi|bluetooth|smart (tv|home|watch)|"
                 r"nowadays|these days|today'?s|currently|recently|latest|modern|newest|electric (cars?|vehicles?)|"
                 r"online shopping|video calls?|zoom|emails? (app|apps)|cloud|tablets?|ai|artificial intelligence|"
                 r"online|website|websites|platforms?|downloads?|in my area|near me|nearby|in your area|all-time|record holder|holds the record|world record|today|tonight|tomorrow|right now|this week|this weekend|forecast|20[0-9][0-9])\b", re.I)
FILLER = re.compile(r"^(that|okay|ok|alright|all right|i see|great|thanks|thank you|got it|sounds|cool|awesome|perfect|"
                    r"i'll|i will|yes|no|sure|wow|interesting|oh|really|good|nice|hmm|makes sense|i think i)\b[^?]*?[.!]\s+",
                    re.I)
CONTEXT_ANY = re.compile(r"\b(he|she|him|his|her|they|them|their|these|those|this one|one more|another (one|example)|anything else|what else|instead|that one|those ones|"
                         r"the first one|the second one|you mentioned|you said)\b", re.I)
LEANS_BACK = re.compile(r"^(exactly|that's right|you're right|in that case|yes, that|no, that|that's correct|correct)\b", re.I)
NO_PREF = re.compile(r"^I'?m (just )?a (large )?language model, (and )?I don'?t have personal (preferences|opinions)"
                     r"( or (opinions|preferences|tastes))?,? but( I can (tell you|suggest|say) that)?", re.I)
PERSONA = re.compile(r"\b(as an ai|i'?m an ai|i am an ai|ai assistant|language model|i don'?t have personal|"
                     r"my personal|i personally|when i was|my (family|kids|wife|husband|friend))\b", re.I)


def fetch():
    os.makedirs(DIR, exist_ok=True)
    for split, n in SPLITS.items():
        for off in range(0, n, 100):
            path = os.path.join(DIR, '%s-%04d.json' % (split, off))
            if os.path.exists(path):
                continue
            req = urllib.request.Request(API % (NAME, split, off), headers={'User-Agent': AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            json.loads(data)                       # a page that is not JSON stops here
            with open(path, 'wb') as f:
                f.write(data)
            time.sleep(0.5)
    print('fetched into', DIR)


def ascii_text(s):
    s = s.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    s = s.replace('–', '-').replace('—', ' - ').replace('…', '...').replace(' ', ' ')
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    return re.sub(r'\s+', ' ', s).strip()


PLEASANTRY = re.compile(r"^(that sounds [^.!?]*|that's (a )?(great|good|wonderful|fun|exciting|awesome|nice)[^.!?]*|"
                        r"great( question| idea| choice)?|good (question|idea|choice)|congratulations[^.!?]*|"
                        r"what a [^.!?]*|i'm glad[^.!?]*|how exciting|sounds (fun|great|good))[.!]\s+", re.I)


def polish(a):
    """no "That sounds great!" before the answer, and no question back after it: Little keeps
    nothing between questions, so it cannot go on with the talk"""
    while PLEASANTRY.match(a):
        a = PLEASANTRY.sub('', a, count=1)
    a = a[:1].upper() + a[1:]
    while True:
        m = re.search(r'(?<=[.!])\s+[^.!?]*\?$', a)
        if not m:
            break
        a = a[:m.start()]
    return a


def fit(q, a):
    """the answer cut after whole sentences to fit the window, or '' if not even a first one fits"""
    if len(q) + len(a) + 2 <= CTX:
        return a
    cut = ''
    for m in re.finditer(r'[.!?](?= [A-Z]|$)', a):
        if len(q) + m.end() + 2 > CTX:
            break
        cut = a[:m.end()]
    return cut if len(cut) >= 40 and not cut.startswith(('I can help', 'Here are', 'Here is')) else ''


def conversations():
    for fn in sorted(os.listdir(DIR)):
        if fn.endswith('.json'):
            for row in json.load(open(os.path.join(DIR, fn), encoding='utf-8'))['rows']:
                r = row['row']
                yield fn.split('-')[0], r.get('full_topic', ''), r['messages']


def exchanges():
    """(split, topic, question, answer, reason or '')"""
    seen = set()
    for split, topic, msgs in conversations():
        for u, a in zip(msgs, msgs[1:]):
            if u['role'] != 'user' or a['role'] != 'assistant':
                continue
            q, ans = ascii_text(u['content']), ascii_text(a['content'])
            q0 = q
            while FILLER.match(q) and '?' in q:
                q = FILLER.sub('', q, count=1)
            q = q[:1].upper() + q[1:]
            m = NO_PREF.match(ans)
            if m:
                rest = ans[m.end():].strip()
                if rest.split(' ', 1)[0] in ('Many', 'Some', 'You', 'Popular', 'Most', 'A', 'An', 'The', 'There', 'People', 'One'):
                    rest = rest[:1].lower() + rest[1:]      # but not "leBron James"
                ans = "I'm a little language model, so I don't have a favorite, but " + rest
            ans = polish(ans)
            why = ('greeting' if GREETING.match(q) else
                   'thanks' if THANKS.match(q) or re.search(r'\bthank', q0, re.I) else
                   'context' if CONTEXT.match(q) or CONTEXT_ANY.search(q) or LEANS_BACK.match(ans) else
                   'now' if NOW.search(q + ' ' + ans) else
                   'persona' if PERSONA.search(ans.replace("I'm a little language model", '')) else
                   'long' if len(q) > MAXQ or not fit(q, ans) else
                   'repeat' if (q.lower(), ans.lower()) in seen else '')
            if not why:
                ans = fit(q, ans)
            seen.add((q.lower(), ans.lower()))
            yield split, topic, q, ans, why


def build():
    kept, n = 0, {}
    with open(OUT, 'w', encoding='ascii') as f:
        f.write('# Exchanges from HuggingFaceTB/everyday-conversations-llama3.1-2k (Apache-2.0),\n'
                '# cut into single questions by ../assistant_talk.py. Not in the repository.\n'
                '# One exchange per block: "User: question", "Little: answer".\n')
        for split, topic, q, a, why in exchanges():
            n[why or 'kept'] = n.get(why or 'kept', 0) + 1
            if not why:
                f.write('\n# %s %s\nUser: %s\nLittle: %s\n' % (split, ascii_text(topic), q, a))
                kept += 1
    print('wrote', OUT, n)


if __name__ == '__main__':
    {'fetch': fetch, 'build': build}[sys.argv[1]]()
