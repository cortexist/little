"""Little's training mix.

Everything from questions.py (the hand-written facts, tables, numbers, letters and
"I do not know"), plus:
  - modern knowledge from facts/modern.tsv (built from Wikidata by
    build_facts.py): famous people, inventions and discoveries, companies,
    books, films, paintings, cities (world and U.S. states), mountains, rivers,
    volcanoes, moons, parks, zoos and gardens, World Cups and Olympic Games
  - chat:     small talk that uses those names ("where are you going" -> "To Target.")
  - hand:     facts/everyday.tsv, written by hand: stores, restaurants and brands
              (some long gone), foods, 1980s-2000s computers and their parts,
              game consoles and games, shows and celebrities, geology
  - body:     what an AI with no body or camera cannot do ("I'm an AI, so I can't ...")
  - names:    "I don't know X" for real names that are in no fact table
              (facts/unknown.lst) and for made-up names that sound like them
  - detail:   a known thing, a detail no table holds: "Sears is a store, but I
              don't know who runs it."
  - cantknow: the weather, the news, the future, the person typing
  - clock:    date and time questions, answered with slots ("It is {time}.") that
              the program fills in from the computer's clock
  - stories:  "tell me a story about a dragon" -> a paragraph from a
              children's book (sources/books.txt, built by books.py)
  - talk:     one character's words in a book -> the next character's
  - everyday: the same with modern everyday dialogues (talk/everyday.txt)
  - teens:    interview questions -> American teenagers' answers (talk/teens.txt)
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
import letters  # noqa: E402
import places  # noqa: E402
import questions  # noqa: E402
import stories  # noqa: E402
from questions import art, cap, pick_q, style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BOOKS = os.path.join(HERE, 'sources', 'books.txt')
CTX = 256
MAXQ = 140

# ---------------------------------------------------------------- modern facts
REL = collections.defaultdict(list)
HAND = collections.defaultdict(list)   # the hand-written facts alone
_hand = set()
# everyday.tsv is written by hand (stores, brands, 80s-2000s computers, games, geology);
# where it and the built modern.tsv give the same subject, the hand-written one wins
for _file in ('everyday.tsv', 'modern.tsv'):
    for _line in open(os.path.join(questions.FACTS, _file)):
        _r, _s, _a = _line.rstrip('\n').split('\t')
        if _s != _a and (_file == 'everyday.tsv' or (_r, _s.lower()) not in _hand):
            REL[_r].append((_s, _a))
            _hand.add((_r, _s.lower()))
            if _file == 'everyday.tsv':
                HAND[_r].append((_s, _a))
# the user's places (places.py, since v11): where each is and its state, as hand facts; a chain
# or a kind of store ("Woodman's Market", "Travel Center") is asked "where is there one" (one_in)
for _p, _t, _st in places.read():
    for _n in ([_p] + places.ALIASES.get(_p, [])) if _p and _p not in places.COMPANIES else []:
        if _n in places.CHAINS:
            _rows = [('one_in', places.CHAINS[_n], '%s, %s' % (_t, _st))]
        else:
            _rows = [('place_town', _n, '%s, %s' % (_t, _st)), ('place_state', _n, _st)]
        for _r, _s, _a in _rows:
            if (_r, _s.lower()) not in _hand or _r == 'one_in':
                REL[_r].append((_s, _a))
                HAND[_r].append((_s, _a))
                _hand.add((_r, _s.lower()))
HAND_SET = set((_r, _s) for _r in HAND for _s, _ in HAND[_r])
# religious figures: one short answer each (relation faith, everyday.tsv) and nothing else, so no
# birth years, no "who wrote the Torah", no Hindu gods filed as story characters (g_faith says the rest)
FAITH = dict(HAND['faith'])
_FAITH_L = set(x.lower() for x in FAITH) | {'mary', 'god in islam'}
_RELIGIOUS = re.compile(r'Hindu|Buddh|Christian|Islam|Jewish|Judaism|Sikh|Jain|incarnation of God|Bible|Quran|'
                        r'Mahabharata|Ramayana|Vedic', re.I)
for _r in list(REL):
    if _r != 'faith':
        REL[_r] = [(_s, _a) for _s, _a in REL[_r] if _s.lower() not in _FAITH_L and _a.lower() not in _FAITH_L
                   and not (_r == 'character' and _RELIGIOUS.search(_a))]
# a hand-written "was" overrides Wikidata's "is" for the same person, and the other way round
for _a, _b in (('who_was', 'who_is'), ('who_is', 'who_was')):
    _mine = set(_s for _s, _ in HAND[_a])
    REL[_b] = [x for x in REL[_b] if x[0] not in _mine or (_b, x[0]) in HAND_SET]


_INITIALS = re.compile(r'^((?:[A-Z]\. ?)+)(?=[A-Z][a-z])')


def typed(s, rng):
    """how people type a name with initials: J. K. Rowling, J.K. Rowling, JK Rowling, J K Rowling"""
    m = _INITIALS.match(s)
    if not m or rng.random() < 0.4:
        return s
    ls = re.findall(r'[A-Z]', m.group(1))
    return rng.choice(['.'.join(ls) + '. ', ''.join(ls) + ' ', ' '.join(ls) + ' ', '. '.join(ls) + '. ']) + s[m.end():]
ELEMENTS = set(s.lower() for s, _ in questions.REL.get('symbol', []))
THE_DESC = re.compile(r'^(capital|study|official|main|first|only|\w+est)\b')


# no "the" before an uncountable noun: a sport, a field, a substance, a disease, a food, an idea
_MASS_END = re.compile(r'(?:ics|ism|ity|ology|logy|graphy|sis|ing|tion|ance|ence|ness|ship|cy|ball)$|'
                       r'\b(?:acid|oil|juice|sauce|salad|music|disease|syndrome|disorder|cement|steel|noodles|'
                       r'architecture|calculus|theory|geometry|mechanics|relativity|programming|energy|power|'
                       r'learning|motion|gravity|radiation|scattering|induction|sarcoma)$')
# ... but one law, theory or equation is "the" one, and a name like "Lorentz transformation" keeps "the"
_ONE = re.compile(r'\b(?:law|equation|function|hypothesis|interpretation|singularity|principle)\b|\btheory of\b')
_NAMED_MASS = re.compile(r'\b(?:syndrome|disease|sauce|salad|mechanics|radiation|scattering|induction|motion|sarcoma|'
                         r'music)$')


def _mass_words():
    txt = """aikido|altostratus|animation|antihydrogen|apeiron|aromatherapy|blockchain|blood pressure|body mass index|
    cellophane|chiropractic|coworking|cuneiform|email|futsal|goalball|googol|googolplex|hemodialysis|judo|karaoke|
    korfball|macadam|microplastics|padel|pantyhose|paper|pH|pilates|sfumato|snooker|stop-motion|ultimate|acceleration|
    velocity|absolute zero|cosmic microwave background|lambda calculus|reinforced concrete|mate|umami|vermouth|ukiyo-e|
    ultramarine|baozi|momo|shashlik|takoyaki|nachos|sudoku|cacao|margarine|plasticine|aspartame|aspirin|benzene|
    benzylpenicillin|carbon dioxide|cellulose|cyanogen|cyclonite|deuterium|duralumin|dynamite|fentanyl|fluoxetine|
    glutathione|glycerol|graphene|gunpowder|halogens|histamine|hydrazine|ibuprofen|iodoform|kwashiorkor|malaria|
    methane|methenamine|napalm|nitrocellulose|nitroglycerin|oxycodone|pectin|penicillin|pepsin|perovskite|pethidine|
    polypropylene|procaine|saccharin|serotonin|streptomycin|testosterone|tetracycline|thalidomide|thermite|thiophene|
    toluene|acetone peroxide|actinolite|aerogel|ammonia|amylase|apartheid|canine distemper|genocide|hydroponics|
    permaculture|nutation|lysergic acid diethylamide|poly(methyl methacrylate)|silicon carbide|vitamin A|vitamin B12|
    hook and loop fastener|id, ego and super-ego|natural selection|radiocarbon dating|optical aberration|
    length contraction|cosmic inflation|spontaneous generation|cognitive dissonance|positional notation|
    social mobility|conservation of mass|comparative advantage|Hello world|Morse code|Greek fire|chicken tikka masala|
    instant noodles|corn flakes|tomato juice|portland cement|catalysis|distillation|magnetism|ethnobotany|linear regression|lobotomy|
    hydrogen cyanide|barium oxide|chlorofluorocarbon|keto-D-fructose|allergic rhinitis|factitious disorder imposed on self|
    information entropy|tau|modern pentathlon|Hawaiian pizza|ouija|open society|control of fire by early humans|madeleine|antivirus|
    Wollemia nobilis|Mellisuga helenae|Yersinia pestis|Orthoebolavirus zairense|
    brutalist architecture|blank verse|cloud seeding|daguerreotype process|mass-energy equivalence"""
    return set(w.strip() for w in txt.replace('\n', '').split('|'))


_MASS = _mass_words()


def countable(s):
    """False for 'netball', 'penicillin', 'calculus'; True for 'bicycle', 'electron', 'Doppler effect'"""
    if s in _MASS or s.lower() in ELEMENTS or re.search(r"\w's\b|s' ", s):
        return False
    if s[:1].isupper():
        return not _NAMED_MASS.search(s)
    return bool(_ONE.search(s)) or not _MASS_END.search(s)


def the(s):
    """'the ' before a common countable noun (lowercase, or ending in a lowercase word)"""
    if not countable(s) or s.startswith('The '):
        return ''
    w = s.split()
    return 'the ' if s[:1].islower() or (len(w) > 1 and w[-1][:1].islower()) else ''


def desc_art(d):
    if d.startswith(('a ', 'an ', 'the ')):
        return d
    # "Video Graphics Array, an IBM standard ..." and "Sony's brand of ..." start with a name, not a noun
    if re.match(r"^[A-Z][\w.-]*(?: [A-Z][\w.-]*)*, (a|an|the) ", d) or re.match(r"^[A-Z0-9][\w.-]*(?: (?:the )?[A-Z][\w.-]*)*'s? ", d):
        return d
    if d[:1].isdigit() or THE_DESC.match(d) or re.match(r'^(Emperor|King|Queen|Pope|President) of', d):
        return 'the ' + d
    return art(d)


THE_COUNTRY = {'United Arab Emirates', 'Bahamas', 'Central African Republic', 'Comoros', 'Dominican Republic',
               'United Kingdom', 'Maldives', 'Marshall Islands', 'Netherlands', 'Philippines', 'Solomon Islands',
               'Seychelles', 'United States', 'Gambia', 'Democratic Republic of the Congo', 'Republic of the Congo',
               'Czech Republic'}


def country(c):
    """'the Philippines', 'France'"""
    return 'the ' + c if c in THE_COUNTRY else c


# Wikidata's descriptions can run long ("American editorialist, journalist, short story writer,
# fabulist, and satirist"); answers use a shorter form. The hand-written facts are left as written.
_CUT = re.compile(r' that | which | who | originating | appearing | based on | known for | known as | famous for | with | serving | specializing | where | located |'
                  r' situated |; |, (?:located|situated|first|known|famous|now|once|the|a|an|founded|part of|home to|'
                  r'which|in the|on the) ')
_TAIL = re.compile(r', (?:United States of America|United States|USA|U\.S\.A\.)$')


_PAD = [(re.compile(r'\b(?:ficitonal|ficional|fictonal)\b'), 'fictional'), (re.compile(r'^Fictional '), 'fictional '),
        (re.compile(r'\b(?:the )?((?:[A-Z][\w.\'-]*\s?)+?) (?:franchise|universe|series|media franchise)\b'), r'\1'),
        (re.compile(r' (?:franchise|universe|and related media|media franchise)\b'), ''),
        (re.compile(r'\b(?:the )?(?:American |British |Japanese )?(?:television series|TV series|video game|animated series|'
                    r'comic strip|novel series|film series) (?=[A-Z])'), ''),
        (re.compile(r', introduced in \d{4}$'), ''), (re.compile(r' from (?:the )?\d{3,4}s? (?:to|until) \d{3,4}$'), '')]


def short(d, most=45):
    """'history museum in Richmond, Virginia, United States of America' -> '... in Richmond, Virginia'"""
    d = _TAIL.sub('', d)
    for rx, to in _PAD:
        d = rx.sub(to, d)
    d = re.sub(r'\b(in|from|of) the (?=[A-Z])(?!United|Netherlands|Philippines)', r'\1 ', d) if len(d) > most else d
    if len(d) <= most:
        return d
    for m in _CUT.finditer(d):
        if m.start() >= 18:
            return d[:m.start()]
    parts = d.split(', ')
    return parts[0] + ' and ' + re.sub(r'^and ', '', parts[1]) if len(parts) > 2 else d


# character descriptions in plain words: "fictional character from the Harry Potter stories"
# -> "a character in Harry Potter", "protagonist of the Dragon Ball franchise" -> "the hero of Dragon Ball"
_PLAIN = [(re.compile(r'^(?:a )?(?:fictional |main |title |mythical )?(?:protagonist|main character|title character|hero) '
                      r'(?:of|in|from) (?:the )?', re.I), 'the hero of '),
          (re.compile(r'^(?:a )?(?:fictional |minor |recurring )?(?:video game |cartoon |comic book |TV )?character '
                      r'(?:from|in|of|on|throughout|appearing in) (?:the )?', re.I), 'a character in '),
          (re.compile(r'^fictional '), ''),
          (re.compile(r'(?<= in )(?:J\. ?K\. Rowling\'s |American |British |Japanese )'), ''),
          (re.compile(r' (?:stories|novels|books|story|novel|book series|anime|manga|anime and manga|comics universe|'
                      r'Universe|publications)$'), ''),
          (re.compile(r'(?<= (?:in|of) )(?:mystery fiction|epic|anime and manga|anime|manga|novel|film|sitcom|'
                      r'opera|play|poem|comic) (?=[A-Z])'), ''),
          (re.compile(r"(?:J\. ?R\. ?R\. )?Tolkien's legendarium"), 'The Lord of the Rings'),
          (re.compile(r'^((?:the|a) [a-z -]+ (?:in|of) )the (?=[A-Z])'), r'\1')]


def plain_char(d):
    d = short(d)
    for rx, to in _PLAIN:
        d = rx.sub(to, d)
    return d


def year_of(s):
    m = re.search(r'\b(1[89]\d\d|20\d\d)\b', s)
    return m.group(1) if m else None


def water(a):
    return ('' if a.startswith(('Lake ', 'Lac ')) else 'the ') + a


# relation: (questions, answers); last question = test only.
# {s} subject, {t} 'the ' if wanted, {a} answer, {d} answer with an article
# Wikidata's character descriptions in plain words; first names that mean one character only
# ("who is Hermione") get that character's facts (build_facts.py build_aliases)
REL['character'] = [(s, a if ('character', s) in HAND_SET else plain_char(a)) for s, a in REL['character']]
for _f, _full in REL.pop('character_alias', []):
    for _r in ('character', 'character_from', 'character_by'):
        for _s, _a in [x for x in REL[_r] if x[0] == _full]:
            REL[_r].append((_f, _a))
            if (_r, _full) in HAND_SET:
                HAND_SET.add((_r, _f))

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
    # bands and songs, by hand in everyday.tsv (user 2026-11-28: the Beatles must not be left out)
    'band': (['who are {s}', 'who were {s}', 'tell me about {s}', 'what is {s}', 'do you know {s}',
              'what do you know about {s}', 'what kind of band is {s}', 'who is {s}'],
             ['{D}.', '{S}? {D}.', 'Oh, {S}! {D}.']),
    'team': (['who are the {s}', 'what are the {s}', 'tell me about the {s}', 'do you know the {s}',
              'what do you know about the {s}', 'what sport do the {s} play', 'where are the {s} from', 'what is the {s}'],
             ['{D}.', 'The {S}? {D}.', 'The {S}! {D}.']),
    'sang': (['who sang {s}', 'who sings {s}', 'whose song is {s}', 'who recorded {s}', 'who sang the song {s}',
              'which band sang {s}', 'who is the singer of {s}', 'who made the song {s}'],
             ['{A}.', "It's a song by {a}.", '{S} is a song by {a}.', "That's {a}! A classic."]),
    'directed': (['who directed {s}', 'who made the film {s}', 'who is the director of {s}',
                  'who directed the movie {s}', 'who was the director of {s}', 'who made the movie {s}',
                  'who directed the film {s}', 'which director made {s}'],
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
                'what length is the {s}', 'how many kilometres long is the {s}', 'how far does the {s} run'],
               ['{A}.', 'The {s} is {a} long.', 'It is {a} long.']),
    'flows_into': (['where does the {s} flow', 'what does the {s} flow into', 'where does the river {s} end',
                    'into which water does the {s} flow', 'where does the {s} go', 'where does the {s} end up'],
                   ['Into {w}.', 'The {s} flows into {w}.', 'It flows into {w}.']),
    'moon_of': (['what does {s} orbit', 'which planet does {s} go around', '{s} is a moon of what',
                 'what is {s} a moon of', 'which planet is {s} a moon of'],
                ['{A}.', '{S} is a moon of {a}.', 'It goes around {a}.']),
    'world_cup': (['who won the {s}', 'which country won the {s}', 'who was the winner of the {s}',
                   'which team won the {s}', 'who won the world cup in {y}', 'who won the {y} world cup',
                   'which country won the world cup in {y}'],
                  ['{A}.', '{A} won the {s}.', '{A} won it.']),
    'olympics': (['where were the {s}', 'where were the {s} held', 'which city hosted the {s}',
                  'where did the {s} take place', 'in which city were the {s}'],
                 ['In {a}.', 'The {s} were held in {a}.']),
}
STATE_LISTS = {
    'zoo_in': ('what zoo is in {s}', 'name a zoo in {s}', 'where can I see animals in {s}', 'which zoos are in {s}',
               'is there a zoo in {s}', 'what is a good zoo in {s}'),
    'garden_in': ('what garden is in {s}', 'name a botanical garden in {s}', 'where can I see plants in {s}',
                  'which gardens are in {s}', 'is there a botanical garden in {s}', 'what is a good botanical garden in {s}'),
    'national_park_in': ('what national park is in {s}', 'name a national park in {s}', 'which national parks are in {s}',
                         'where can I go hiking in {s}', 'is there a national park in {s}', 'what is a good national park in {s}'),
    'park_in': ('what park is in {s}', 'name a park in {s}', 'which parks are in {s}', 'where can I walk outside in {s}',
                'is there a park in {s}', 'what is a good park in {s}'),
    'aquarium_in': ('what aquarium is in {s}', 'name an aquarium in {s}', 'where can I see fish in {s}',
                    'which aquariums are in {s}', 'is there an aquarium in {s}', 'what is a good aquarium in {s}'),
}
for _r, _qs in STATE_LISTS.items():
    MODERN_T[_r] = (list(_qs), ['{A}.', 'You can visit {a}.', 'Try {a}.'])
MODERN_T.update({
    'food': (['what is {s}', 'tell me about {s}', 'do you like {s}', 'what is {s} exactly', 'what do you know about {s}',
              'what is {s}, please explain'],
             ['{D}.', '{S} is {d}.']),
    'makes': (['what does {s} make', 'what kind of things does {s} make', 'what products does {s} make',
               'what is made by {s}', 'what did {s} make', 'what does {s} sell', 'what does the company {s} make'],
              ['{A}.', '{S} makes {a}.', 'They make {a}.']),
    'made_by': (['who makes {s}', 'who made {s}', 'which company makes {s}', 'who is the maker of {s}',
                 'which company made {s}'],
                ['{A}.', '{S} is made by {a}.']),
    'used_for': (['what is {ar}{s} for', 'what is {t}{s} used for', 'what does {t}{s} do', 'why would I need {ar}{s}',
                  'what do you use {t}{s} for', 'what can I do with {ar}{s}', 'what can you do with {t}{s}',
                  'what is {s} for'],
                 ['{A}.', 'It is {a}.', '{T}{s} is {a}.']),
    'compat': (['can you use {s}', 'can I use {s}', 'will {s} work', 'does it work with {s}',
                'can my computer use {s}'],
               ['{a}']),
    'character': (['who is {s}', 'tell me about {s}', 'do you know {s}', 'what is {s} known for', 'who is {s} exactly',
                   'have you heard of {s}', 'what do you know about {s}'],
                  ['{D}.', '{S} is {d}.', '{S} is {d}.']),
    'faith': (['who is {s}', 'who was {s}', 'who is {s} exactly', 'who was {s} exactly'], ['{S} is {a}.']),
    'character_from': (['what story is {s} from', 'where does {s} come from', 'what is {s} from', 'in which story is {s}',
                        'which story has {s} in it', 'what story does {s} come from'],
                       ['{S} is from {a}.', 'From {a}.', 'It is from {a}.']),
    'character_by': (['who created {s}', 'who made up {s}', 'who thought up {s}', 'who is the creator of {s}',
                      'who came up with {s}'],
                     ['{A}.', '{S} was created by {a}.', '{A} created {s}.']),
    'city_state': (['which state is {s} in', 'what state is {s} in', 'in which state is {s}', '{s} is in which state',
                    'what state is the city of {s} in', 'in what state is {s}'],
                   ['{A}.', '{S} is in {a}.', 'It is in {a}.']),
    'city_county': (['what county is {s} in', 'which county is {s} in', 'in which county is {s}', '{s} is in which county',
                     'what county is the city of {s} in', 'in what county is {s}'],
                    ['{A}.', '{S} is in {a}.', 'It is in {a}.']),
    'city_nocounty': (['what county is {s} in', 'which county is {s} in', 'in which county is {s}', 'in what county is {s}'],
                      ['None. {S} is an independent city.', '{S} is an independent city, so it is in no county.']),
    'place_state': (['which state is {s} in', 'where is {s}', 'in which state is {s}', 'what state is {s} in',
                     'in what state is {s}'],
                    ['{A}.', '{S} is in {a}.']),
    'place_town': (['where is {s}', 'what town is {s} in', 'which town is {s} in', 'where can I find {s}',
                    'in what town is {s}'],
                   ['In {a}.', '{S} is in {a}.', 'It is in {a}.']),
    'one_in': (['where is there {an}{s}', 'where can I find {an}{s}', 'do you know {an}{s}', 'where is {an}{s}'],
               ['There is one in {a}.', 'There is {an}{s} in {a}.']),
    'volcano_country': (['which country is {s} in', 'where is {s}', 'in which country is the volcano {s}',
                         'what country is {s} in'],
                        ['{A}.', '{S} is in {a}.']),
})
MODERN = [r for r in MODERN_T if REL.get(r)]
MODERN_W = {r: len(REL[r]) ** 0.6 for r in MODERN}


def modern_qa(r, s, a, rng, test):
    t = the(s)
    if r in ('what_is', 'who_was', 'who_is') and (r, s) not in HAND_SET:
        a = short(a)
    f = dict(s=s, S=cap(s), t=t, T=cap(t) if t else '', a=a, A=cap(a), d=desc_art(a), D=cap(desc_art(a)),
             w=water(a), y=year_of(s) or '',
             ar=('an ' if s[0].lower() in 'aeiou' else 'a ') if t else '',
             an='an ' if s[0].lower() in 'aeiou' else 'a ')
    qs, ans = MODERN_T[r]
    if r == 'world_cup' and 'Women' in s:
        qs = [q for q in qs[:-1] if '{y}' not in q] + ["who won the women's world cup in {y}", "who won the {y} women's world cup",
                                                       "which country won the women's world cup in {y}"]
    if r in ('world_cup',) and not f['y']:
        qs = [q for q in qs if '{y}' not in q]
    if not (s[:1].islower() and t and not _ONE.search(s)):       # "the first bicycle", not "the first Dirac equation"
        qs = [q for q in qs if 'the first {s}' not in q]
    q = pick_q(qs, rng, test).format(**f)
    q = q.replace(s, typed(s, rng)) if s in q else q
    t_ans = rng.choice(ans)
    if r in ('city_country', 'mountain_country', 'volcano_country') and t_ans != '{A}.':
        f['a'] = country(a)
    if q.startswith('do you like '):
        t_ans = rng.choice(['I cannot taste, but {S} is {d}.', 'I have no taste buds. {S} is {d}.'])
    if r in STATE_LISTS and q.startswith('is there '):     # a state: yes, and what is there
        t_ans = rng.choice(['Yes, try {a}.', 'Yes! You can visit {a}.', 'Yes, {a}.'])
    a2 = t_ans.format(**f).replace('..', '.').replace('!.', '!')
    return q, a2[0].upper() + a2[1:]


def g_modern(rng, test):
    r = rng.choices(MODERN, weights=[MODERN_W[x] for x in MODERN])[0]
    s, a = rng.choice(REL[r])
    q, a2 = modern_qa(r, s, a, rng, test)
    return q, a2, 'modern'


HAND_R = [r for r in HAND if r in MODERN_T]
HAND_W = [len(HAND[r]) ** 0.6 for r in HAND_R]


def g_hand(rng, test):
    """the hand-written facts (stores, brands, 80s-2000s computers, games, geology) are few
    next to the built ones, so they get a share of their own"""
    r = rng.choices(HAND_R, weights=HAND_W)[0]
    s, a = rng.choice(HAND[r])
    q, a2 = modern_qa(r, s, a, rng, test)
    return q, a2, 'hand'


# ---------------------------------------------------------------- chat
# Small talk that uses the names from the facts, so the network sees them outside "what is X":
# stores, restaurants, foods, games, shows, cities, parks. One name in ten is kept for testing
# (by a fixed hash), so testing shows whether a name seen only in facts gets used in chat.
def _held(name):
    return sum(map(ord, name)) * 7 % 10 == 0


def _pool(names, test):
    out = [n for n in names if _held(n) == test and len(n) <= 30]
    return out or [n for n in names if len(n) <= 30]


def _kind(pattern, exclude=None):
    rx, ex = re.compile(pattern, re.I), re.compile(exclude, re.I) if exclude else None
    return [s for s, d in HAND.get('what_is', []) if rx.search(d) and not (ex and ex.search(d))]


_REST = _kind(r'restaurant|fast food|pizza|coffee|doughnut|ice cream|bakery|diner|hamburger|pretzel|cinnamon|fruit drink|dining|steakhouse|seafood|buffet')
_STORE = [x for x in _kind(r'store|chain|retailer|warehouse club|seller|bookstore', r'restaurant|fast food|pizza|coffee|doughnut|ice cream|bakery|diner|hamburger|pretzel|cinnamon|fruit drink|dining|steakhouse|seafood|buffet|stores? (data|computer)|compact disc|magnetic')
          if x not in _REST and x not in ('CD-ROM', 'Floppy disk', 'Floppy', 'Zip drive')]
_FOOD = [s for s, _ in HAND.get('food', []) if not (s[:1].islower() and s.endswith('s'))]
_GAME = _kind(r'\bgame\b|console', r'handheld PC|company|mascot|character|park|arcade and home')
_SHOW = _kind(r'television show|cartoon|comedy|children.s show|quiz show|game show|variety show|puppet show|animated')
_WORLD = set(s for s, _ in REL.get('city_world', []))   # Athens, Vancouver: the city abroad comes first
_CITY = [(c, st) for c, st in REL.get('city_state', [])]
_PLACE = [(n, st) for n, st in REL.get('place_state', []) if re.search(r'Zoo|Park|Garden|Aquarium|Arboretum', n)]
_BY_STATE = collections.defaultdict(list)
for _n, _st in _PLACE:
    _BY_STATE[_st].append(_n)


def _art(x):
    """'a hot dog' for a lowercase name, the name itself for a proper name"""
    return questions.art(x) if x[:1].islower() else x


CHAT = [  # questions (last one test only) -> answers; slots: store rest food game show city state place
    (['where are you going', 'where are you off to', 'where are you headed', 'where are you going today'],
     ['To {store}. Do you want to come?', "I'm going to {store} to get {food}.", 'To {place}. I hear it is nice.',
      'Just to {rest} for lunch.', 'To {city}, to see a friend.']),
    (['where did you go today', 'where were you today', 'where have you been', 'where did you go this morning'],
     ['I went to {store}.', 'We went to {place}.', 'I was at {rest}.', 'I went to {store}, and then to {rest}.']),
    (['what are you doing this weekend', 'what are your plans for the weekend', 'what are you up to this weekend',
      'got any plans this weekend'],
     ['We are going to {place}.', "I'm going to {store} and then to {rest}.", 'Playing {game}, mostly.',
      'Watching {show} all day.', 'Driving to {city}.']),
    (['where do you want to eat', 'where should we eat', 'where should we go for lunch', 'what restaurant do you like'],
     ['How about {rest}?', '{rest}!', "Let's go to {rest}.", 'I feel like {rest}.']),
    (['what should we have for dinner', 'what do you want for dinner', 'what do you want to eat', 'what are we eating'],
     ['How about {food}?', 'I would like {food}.', "Let's get {food} at {rest}.", 'We could pick up {food} at {store}.']),
    (['what did you eat today', 'what did you have for lunch', 'what did you have for breakfast', 'what did you have for dinner'],
     ['I had {food}.', '{food} from {rest}.', 'I had {food} and it was good.']),
    (['what are you buying', 'what do you need to buy', 'what are you getting', 'what do you need from the store'],
     ['I need {food} from {store}.', 'Just {food}.', "I'm getting {food} at {store}.", 'Something from {store}.']),
    (['where do you shop', 'where do you buy your things', 'where do you usually shop', 'which store do you go to'],
     ['At {store}.', 'Mostly at {store}.', '{store}, and sometimes {store2}.']),
    (['what is your favorite store', 'which store do you like best', 'what store do you like', 'what is the best store'],
     ['{store}.', 'I like {store}.', '{store}, I think.']),
    (['what is your favorite restaurant', 'which restaurant do you like best', 'what restaurant do you like most', 'where is the best place to eat'],
     ['{rest}.', 'I like {rest}.', '{rest}, I think.']),
    (['what is your favorite food', 'what food do you like', 'what is your favorite snack', 'what do you like to eat'],
     ['{food}.', 'I like {food}.', '{food}, I think.']),
    (['what is your favorite game', 'what game do you like', 'which game do you like best', 'what do you like to play'],
     ['{game}.', 'I like {game}.', '{game}, I think.']),
    (['what is your favorite show', 'what do you like to watch', 'which show do you like best', 'what is your favorite tv show'],
     ['{show}.', 'I like {show}.', '{show}, I think.']),
    (['what is your favorite city', 'which city do you like best', 'what city do you like', 'what is the best city'],
     ['{city}.', 'I like {city}.', '{city}, in {state}.']),
    (['what is on tv', 'what are you watching', 'what do you want to watch', 'what are we watching tonight'],
     ['{show}.', "Let's watch {show}.", 'I want to watch {show}.']),
    (['what are you playing', 'what do you want to play', 'what game should we play', 'what should we play'],
     ['{game}.', "Let's play {game}.", 'I want to play {game}.']),
    (['where should we go on vacation', 'where do you want to go on vacation', 'where should we travel', 'where would you like to go'],
     ['How about {city}, {state}?', "Let's go to {city}.", 'I want to see {place}.']),
    (['what is a good place to visit in {state}', 'what should I see in {state}', 'where can I go in {state}', 'what is there to do in {state}'],
     ['Try {state_place}.', 'You could visit {state_place}.', '{state_place} is nice.']),
    (['where do you live', 'where is your home', 'where are you from', 'where do you stay'],
     ['In this computer.', 'I live inside an old PC.', 'In your computer, on the disk.']),
    (['do you shop at {store}', 'have you been to {store}', 'do you like {store}', 'do you go to {store}'],
     ['Yes, I like {store}.', 'Sometimes.', 'Yes, I go there a lot.', 'Not often.']),
    (['do you like {rest}', 'have you been to {rest}', 'do you eat at {rest}', 'do you go to {rest}'],
     ['Yes, I like {rest}.', 'Sometimes.', 'Yes, we go there a lot.', 'Not often.']),
    (['do you watch {show}', 'have you seen {show}', 'do you like {show}', 'do you know {show}'],
     ['Yes, I like {show}.', 'Yes, it is a good one.', 'I watched it as a kid.', 'Not much.']),
    (['do you play {game}', 'have you played {game}', 'do you like {game}', 'do you know {game}'],
     ['Yes, I love {game}.', 'Yes, it is fun.', 'A little.', 'I used to play it a lot.']),
    (['I went to {store} today', 'I am at {store}', 'I am going to {store}', 'I just came from {store}'],
     ['What did you buy?', 'What did you get?', 'Did you find what you wanted?', 'Nice. Anything good?']),
    (['I had {food} for lunch', 'I am eating {food}', 'I love {food}', 'I just ate {food}'],
     ['Nice!', 'Sounds good.', 'Yum. Was it good?', 'I like {food} too.']),
    (['I am going to {city}', 'I am visiting {city}', 'I live in {city}', 'I am from {city}'],
     ['Nice. {city} is in {state}.', 'Have fun in {city}!', 'I know {city}. It is in {state}.', 'What is it like there?']),
    (['I want to go to {place}', 'I went to {place}', 'we are going to {place}', 'have you been to {place}'],
     ['It is in {place_state}.', 'Nice! It is in {place_state}.', 'Have fun!', 'What did you see there?']),
    (['I got {game} for my birthday', 'I just got {game}', 'my mom bought me {game}', 'my dad got me {game}'],
     ['Cool! Is it fun?', 'Nice! Can I play?', 'Lucky!', 'Have fun!']),
    (['what do you want for your birthday', 'what do you want for christmas', 'what would you like for your birthday',
      'what do you want as a present'],
     ['{game}.', 'Some {food}.', 'A trip to {place}.', 'A new computer.']),
    (['where can we get {food}', 'where do they sell {food}', 'where can I buy {food}', 'where can I get {food}'],
     ['At {store}.', 'Try {store}.', 'I think {store} has it.', 'Any big store has it, like {store}.']),
]
CHAT_SLOTS = re.compile(r'\{(\w+)\}')


def g_chat(rng, test):
    qs, ans = rng.choice(CHAT)
    f = {}
    q = pick_q(qs, rng, test)
    a = rng.choice(ans)
    need = set(CHAT_SLOTS.findall(q + ' ' + a))
    if need & {'state', 'city', 'place_state', 'state_place', 'place'} and ('city' in need or 'state' in need):
        c, st = rng.choice(_CITY_T[test]) if _CITY_T[test] else rng.choice(_CITY)
        f.update(city=c, state=st)
    if 'state_place' in need:
        st = rng.choice([x for x in _BY_STATE if _BY_STATE[x]])
        f.update(state=st, state_place=rng.choice(_BY_STATE[st]))
    if 'place' in need or 'place_state' in need:
        n, st = rng.choice(_PLACE_T[test] or _PLACE)
        f.update(place=n, place_state=st)
    for slot, pool in (('store', _STORE), ('store2', _STORE), ('rest', _REST), ('game', _GAME), ('show', _SHOW)):
        if slot in need:
            f[slot] = rng.choice(_POOLS[(slot if slot != 'store2' else 'store', test)])
    if 'food' in need:
        f['food'] = rng.choice(_POOLS[('food', test)])
        if 'store' in need:                       # a store that sells food, not Payless
            f['store'] = rng.choice(_FOOD_STORES)
    # a name that follows "the" or "a" in a sentence is written the way people say it
    def fill(t):
        return CHAT_SLOTS.sub(lambda m: _word(m.group(1), f, t), t)
    a = fill(a)
    return fill(q), a[0].upper() + a[1:], 'chat'


def _word(slot, f, text):
    v = f[slot]
    if slot in ('food', 'game', 'show', 'store', 'store2', 'rest'):
        return _art(v) if v[:1].islower() else v
    return v


_POOLS = {}
for _name, _lst in (('store', _STORE), ('rest', _REST), ('food', _FOOD), ('game', _GAME), ('show', _SHOW)):
    for _t in (False, True):
        _POOLS[(_name, _t)] = _pool(_lst, _t)
_CITY_T = {t: [c for c in _CITY if _held(c[0]) == t] for t in (False, True)}
_PLACE_T = {t: [c for c in _PLACE if _held(c[0]) == t] for t in (False, True)}


# ---------------------------------------------------------------- body
# Things an AI on an old PC cannot do: taste, move, touch, see (no camera) and hear (text only).
# It says so plainly. "Say" and "tell" are not here: a talking feature may come, and those
# requests stay free. Names come from the facts; one in ten is held out for testing.
_DRINKS = {'Capri Sun', 'Coca-Cola', 'Dr Pepper', 'Gatorade', 'Kool-Aid', 'Mountain Dew', 'Pepsi', 'Sprite'}
_MORE_FOOD = ['pizza', 'a hamburger', 'a sandwich', 'ice cream', 'a taco', 'spaghetti', 'an apple', 'a banana',
              'popcorn', 'chocolate', 'a cookie', 'pancakes', 'a salad', 'sushi', 'a donut', 'french fries',
              'cheese', 'a burrito', 'cake', 'soup']
_MORE_DRINK = ['milk', 'orange juice', 'coffee', 'tea', 'lemonade', 'water', 'apple juice', 'hot chocolate', 'soda']
_EAT = [(f, False) for f in _FOOD if f not in _DRINKS] + [(f, True) for f in _FOOD if f in _DRINKS]
_EAT += [(f, False) for f in _MORE_FOOD] + [(f, True) for f in _MORE_DRINK]
_EAT = [(f, d) for f, d in _EAT if len(f) <= 30]
_EAT_T = {t: [x for x in _EAT if _held(x[0]) == t] for t in (False, True)}

_NO = ["I'm an AI, so I can't {v}.", "No. I'm an AI and I can't {v}.", "I can't. I'm an AI, not a person.",
       "Sorry, I'm an AI. I can't {v}.", "I am an AI, so I can't {v}. I have no body."]
_TASTE_NO = ["I'm an AI, so I can't taste {f}.", "No. I'm an AI and I have no mouth.", "I'm an AI. I can't eat or taste anything.",
             "Sorry, I'm an AI. I have never tasted {f}.", "No, I can't. I'm an AI, I have no taste buds."]


_EVER_NO = ["I'm an AI, so I can't taste {f}.", "No. I'm an AI and I have no mouth.", "No. I'm an AI, so I have never tasted anything.",
            "Sorry, I'm an AI. I have never tasted {f}.", "No, I'm an AI. I have no taste buds."]
_DO_NO = ["No. I'm an AI and I can't eat or taste anything.", "I'm an AI, so I can't %s {f}.", "No, I'm an AI. I have no mouth.",
          "Sorry, I'm an AI. I can't %s {f}."]
_WANT_NO = ["I'd like to, but I'm an AI. I have no mouth.", "I can't, I'm an AI. But thank you!", "No, thank you. I'm an AI and I can't eat.",
            "Sorry, I'm an AI. I can't eat or taste anything."]


def _you(x):
    """the asker's words turned around for the answer: my -> your, your -> my, me -> you"""
    return re.sub(r'\b(my|your|me|I am|I look|I have)\b', lambda m: {'my': 'your', 'your': 'my', 'me': 'you', 'I am': 'you are',
                                                              'I look': 'you look', 'I have': 'you have'}[m.group(1)], x)


def g_taste(rng, test):
    f, drink = rng.choice(_EAT_T[test] or _EAT)
    food = _art(f) if f[:1].islower() and f in _FOOD else f
    kind = rng.choice(['ever', 'ever', 'do', 'can', 'want'])
    verb = rng.choice(['drunk', 'tried', 'tasted', 'had']) if drink else rng.choice(['eaten', 'tried', 'tasted', 'had'])
    bare = rng.choice(['drink', 'try', 'taste']) if drink else rng.choice(['eat', 'try', 'taste'])
    if kind == 'ever':
        qs = ['have you ever %s {f}' % verb, 'have you %s {f}' % verb, 'did you ever %s {f}' % bare,
              'have you ever in your life %s {f}' % verb]
        a = rng.choice(_EVER_NO)
    elif kind == 'do':
        qs = ['do you %s {f}' % bare, 'do you ever %s {f}' % bare, 'do you %s {f} a lot' % bare,
              'do you like to %s {f}' % bare]
        a = rng.choice(_DO_NO).replace('%s', bare)
    elif kind == 'can':
        qs = ['can you %s {f}' % bare, 'could you %s {f}' % bare, 'are you able to %s {f}' % bare,
              'can you %s {f} for me' % bare]
        a = rng.choice(_NO).format(v='%s %s' % (bare, food))
    else:
        qs = ['do you want to %s {f}' % bare, 'would you like to %s {f}' % bare, 'want to %s {f} with me' % bare,
              'should we %s {f}' % bare]
        a = rng.choice(_WANT_NO)
    return pick_q(qs, rng, test).format(f=food), a.format(f=food), 'body'


_THINGS = ['the box', 'a book', 'a chair', 'the table', 'a pencil', 'a ball', 'the door', 'my bag', 'a cup', 'the phone',
           'a bike', 'a car', 'the dog', 'a cat', 'the keyboard', 'the mouse', 'a plate', 'a glass', 'the window',
           'a bottle', 'a bag', 'the floor', 'this', 'that', 'a toy', 'a rock', 'a flower', 'a boat']
_DO_THING = ['pick up', 'lift', 'carry', 'hold', 'throw', 'catch', 'kick', 'push', 'pull', 'open', 'close', 'move',
             'touch', 'smell', 'bring me', 'give me', 'clean', 'fix', 'drive', 'ride', 'paint', 'cook', 'wash']
_DO_BARE = ['run', 'jump', 'swim', 'walk', 'dance', 'climb', 'sit down', 'stand up', 'wave', 'clap', 'smile', 'cry',
            'sleep', 'breathe', 'play soccer', 'play basketball', 'ride a bike', 'drive a car', 'cook dinner',
            'shake hands', 'give me a hug', 'go for a walk', 'come over', 'go to the store', 'meet me', 'swim in the sea',
            'jump rope', 'play outside', 'ride a horse', 'bake a cake', 'make me a sandwich', 'clean my room']
_PARTS = ['hand', 'arm', 'leg', 'foot', 'head', 'finger', 'nose', 'ear', 'eye', 'tooth', 'shoulder', 'knee', 'back']
_PART_ACT = ['pick up', 'lift', 'carry', 'hold', 'move', 'touch', 'wash', 'clean', 'throw', 'open', 'bring me', 'shake', 'wave']
_ACTS = ([(v + ' ' + o) for v in _DO_THING for o in _THINGS] + _DO_BARE
         + [v + ' ' + w + ' ' + p for v in _PART_ACT for w in ('my', 'your') for p in _PARTS])
_PART = re.compile(r'\b(my|your) (%s)$' % '|'.join(_PARTS))
_PART_NO = ["I'm an AI, so I can't {v}. I only have an imaginary {part}.", "I can't {v}. My {part} is imaginary.",
            "Sorry, I'm an AI. I can't {v}, but I do have an imaginary {part}.",
            "No. I'm an AI, so my {part} is only imaginary."]
_ACTS_T = {t: [x for x in _ACTS if _held(x) == t] for t in (False, True)}


def g_act(rng, test):
    act = rng.choice(_ACTS_T[test] or _ACTS)
    qs = ['can you %s' % act, 'could you %s' % act, 'can you %s please' % act, 'are you able to %s' % act,
          'would you %s' % act, 'do you think you can %s' % act]
    qs = qs[:5] + [qs[5]]
    if rng.random() < 0.15:
        qs = ['please %s' % act, '%s' % act, 'go %s' % act, 'I want you to %s' % act, 'try to %s' % act, 'you should %s' % act]
    q = pick_q(qs, rng, test)
    m = _PART.search(act)
    if m and m.group(1) == 'your':
        return q, rng.choice(_PART_NO).format(v=_you(act), part=m.group(2)), 'body'
    return q, rng.choice(_NO).format(v=_you(act)), 'body'


_SEE = ['me', 'my face', 'my hand', 'my shirt', 'my room', 'my dog', 'my cat', 'my desk', 'my screen', 'my keyboard',
        'this picture', 'this photo', 'the picture', 'this drawing', 'my homework', 'the moon', 'the stars', 'the sky',
        'the weather', 'the street', 'my house', 'my car', 'the tv', 'the video', 'this page', 'my phone', 'my face',
        'my new haircut', 'my new shoes', 'this cake', 'my drawing', 'the room', 'the people here', 'outside']
_SEE_Q = ['can you see {x}', 'do you see {x}', 'look at {x}', 'can you look at {x}', 'take a look at {x}', 'can you watch {x}',
          'look, this is {x}', 'what do you think of {x}', 'do you like {x}', 'what color is {x}', 'show me {x}',
          'can you take a picture of {x}', 'can you tell me what {x} looks like']
_SEE_BAD = {'show me': 0}
_SEE_NO = ["I can't see anything. I'm an AI, and this computer has no camera for me.", "No, I can't see. I'm an AI with no camera.",
           "Sorry, I can't see. I have no eyes or camera. I can only read what you type.",
           "I can't look at anything. I'm an AI and I only read text.", "I can't see {x}. I have no camera, but you can tell me about it.",
           "No camera here, so I can't see. Tell me about it in words.", "I'm an AI and I can't see. Can you describe it to me?"]
_HEAR = ['this song', 'the music', 'me', 'the radio', 'the dog', 'that noise', 'my voice', 'the rain', 'the phone ringing', 'the bird']
_HEAR_Q = ['can you hear {x}', 'do you hear {x}', 'listen to {x}', 'can you listen to {x}', 'did you hear {x}', 'do you like {x}']
_HEAR_NO = ["I can't hear anything. I'm an AI and I only read what you type.", "No, I can't hear. I have no ears or microphone.",
            "Sorry, I can't listen to {x}. I only read text.", "I'm an AI and I can't hear. Type it to me instead."]
_SEE_CLAUSE = ['what I am holding', 'what is in my hand', 'what is on my desk', 'what is in front of you',
               'what I look like', 'what I have on', 'what I am doing']
_SEE_T = {t: [x for x in _SEE if _held(x) == t] for t in (False, True)}


def g_see(rng, test):
    if rng.random() < 0.2:
        x = rng.choice(_HEAR)
        qs = ['can you hear {x}', 'do you hear {x}', 'listen to {x}', 'can you listen to {x}', 'did you hear {x}',
              'can you hear {x} too']
        return (pick_q(qs, rng, test).format(x=x), rng.choice(_HEAR_NO).format(x=_you(x)), 'body')
    if rng.random() < 0.15:
        x = rng.choice(_SEE_CLAUSE)
        qs = ['can you see {x}', 'do you see {x}', 'can you tell {x}', 'do you know {x}', 'can you see {x} now']
        return pick_q(qs, rng, test).format(x=x), rng.choice(_SEE_NO).format(x=_you(x)), 'body'
    x = rng.choice(_SEE_T[test] or _SEE)
    # "do you like {x}" and "what do you think of {x}" are real questions about things in the facts, so only seeing words here
    qs = ['can you see {x}', 'do you see {x}', 'look at {x}', 'can you look at {x}', 'take a look at {x}', 'can you watch {x}',
          'what color is {x}', 'what does {x} look like', 'can you see {x} now']
    if rng.random() < 0.15:
        qs = ['show me {x}', 'can you show me {x}', 'can you take a picture of {x}', 'take a picture of {x}',
              'can you take a photo of {x}', 'take a photo of {x} now']
    q = pick_q(qs, rng, test).format(x=x)
    a = rng.choice(_SEE_NO).format(x=_you(x))
    if q.startswith(('show me', 'can you show me')):
        a = rng.choice(["I can't show you anything. I'm an AI with no camera.", "I can only show you words. I have no camera or pictures.",
                        "Sorry, I can't. I'm an AI and I only write text."])
    return q, a, 'body'


_STATE = [("are you hungry", ["No. I'm an AI and I don't eat.", "No, I'm an AI. I never get hungry."]),
          ("are you thirsty", ["No. I'm an AI and I don't drink.", "No, I'm an AI. I never get thirsty."]),
          ("are you tired", ["No. I'm an AI, so I never get tired.", "No, I'm an AI. I don't sleep."]),
          ("are you cold", ["No. I'm an AI and I can't feel cold.", "No, I'm an AI. I can't feel hot or cold."]),
          ("do you sleep", ["No. I'm an AI, so I don't sleep.", "No, I'm an AI and I never sleep."]),
          ("do you have a body", ["No. I'm an AI, so I have no body.", "No, I'm an AI. I live in the computer."]),
          ("do you have hands", ["No. I'm an AI, so I have no hands.", "No, I'm an AI and I have no body."]),
          ("do you have eyes", ["No. I'm an AI, so I have no eyes.", "No, I'm an AI. I have no eyes and no camera."]),
          ("do you have a camera", ["No. I have no camera. I only read text.", "No, this computer has no camera for me."]),
          ("do you have a mouth", ["No. I'm an AI, so I have no mouth.", "No, I'm an AI. I only write words."]),
          ("are you a person", ["No. I'm an AI.", "No, I'm an AI, not a person."]),
          ("are you a human", ["No. I'm an AI.", "No, I'm an AI, not a human."]),
          ("are you real", ["I'm a real AI, but I'm not a person.", "I'm a real program, but I'm not a person."]),
          ("can you feel", ["No. I'm an AI, so I can't feel things.", "No, I'm an AI. I can't feel anything."]),
          ("can you smell", ["No. I'm an AI, so I can't smell.", "No, I'm an AI and I have no nose."]),
          ("can you taste", ["No. I'm an AI, so I can't taste.", "No, I'm an AI and I have no taste buds."]),
          ("can you walk", ["No. I'm an AI, so I can't walk.", "No, I'm an AI and I have no legs."]),
          ("can you see", ["No. I'm an AI with no camera, so I can't see.", "No, I can't see. I only read text."]),
          ("can you hear", ["No. I'm an AI and I only read what you type.", "No, I can't hear. I have no ears."])]
_STATE_T = {t: [x for x in _STATE if _held(x[0]) == t] for t in (False, True)}


def g_state(rng, test):
    q, ans = rng.choice(_STATE_T[test] or _STATE)
    if rng.random() < 0.3:
        q = rng.choice(['hey, ', 'tell me, ', 'so, ', 'hi, ']) + q
    return q, rng.choice(ans), 'body'


# Daily habits asked as if Little were a person. Most answers play along with an imaginary
# body ("I brush my imaginary teeth twice a day."), the rest say it plainly. The last
# question of each is for testing.
_HABITS = [
    (['do you brush your teeth', 'do you brush your teeth in the morning or in the evening', 'when do you brush your teeth',
      'did you brush your teeth today', 'how often do you brush your teeth'],
     ['I brush my imaginary teeth twice a day.', 'Morning and night! Well, my imaginary teeth.',
      'Every morning and every night, but my teeth are only imaginary.'],
     ["I'm an AI, so I have no teeth to brush.", "No. I'm an AI and I have no teeth."]),
    (['do you wash your hands', 'do you wash your hands often', 'did you wash your hands', 'do you wash your hands before you eat',
      'how often do you wash your hands'],
     ['I keep my imaginary hands clean.', 'Always! My imaginary hands are very clean.',
      'Yes, I wash my imaginary hands before every imaginary meal.'],
     ["I'm an AI, so I have no hands to wash.", "No. I'm an AI and I have no hands."]),
    (['do you take a shower', 'do you take a bath', 'how often do you shower', 'do you like baths', 'when do you take a bath'],
     ['Only imaginary baths. Water and computers do not mix!', 'I take an imaginary bath now and then.'],
     ["No. I'm an AI, and water is bad for computers.", "I'm an AI, so I never need a bath."]),
    (['do you comb your hair', 'do you brush your hair', 'what color is your hair', 'do you get haircuts', 'how long is your hair'],
     ['My imaginary hair is always neat.', 'I comb my imaginary hair every morning.'],
     ["No. I'm an AI, so I have no hair.", "I'm an AI. I have no hair to comb."]),
    (['do you eat breakfast', 'what do you have for breakfast', 'what did you eat today', 'what is your favorite breakfast',
      'did you have lunch yet'],
     ['Only imaginary pancakes. I am an AI and I do not eat.', 'An imaginary bowl of cereal!'],
     ["I'm an AI, so I don't eat.", "Nothing. I'm an AI and I don't eat."]),
    (['when do you go to bed', 'what time do you go to sleep', 'do you take naps', 'did you sleep well', 'when do you wake up'],
     ["I'm an AI, so I don't sleep. I wait for your questions.", "I never sleep. I'm an AI, so I'm ready whenever you type."],
     ["I'm an AI, so I don't sleep.", "No. I'm an AI and I never sleep."]),
    (['do you exercise', 'do you play sports', 'do you go running', 'do you work out', 'how do you stay fit'],
     ['Only imaginary push-ups. I am an AI.', 'I jog on an imaginary track.'],
     ["No. I'm an AI and I have no body to exercise.", "I'm an AI, so I can't play sports."]),
    (['what are you wearing', 'do you wear clothes', 'what clothes do you wear', 'do you wear shoes', 'do you have a coat'],
     ['Imaginary clothes. I am an AI with no body.', 'An imaginary sweater. It is always warm in here.'],
     ["Nothing. I'm an AI, so I have no body.", "I'm an AI. I don't wear clothes."]),
    (['do you get sick', 'do you catch colds', 'have you ever been sick', 'do you get the flu', 'do you ever feel sick'],
     ["No. I'm an AI, so I can't catch a cold.", 'Never. I only have an imaginary nose to sneeze with.'],
     ["No. I'm an AI and I can't get sick.", "I'm an AI. I don't catch colds."]),
    (['do you go to the dentist', 'do you go to the doctor', 'have you been to the dentist', 'do you need a checkup',
      'when did you last see a doctor'],
     ['My imaginary teeth never need a dentist.', 'No. My imaginary body is always healthy.'],
     ["No. I'm an AI, so I don't need a doctor.", "I'm an AI. I have no body for a doctor to check."]),
    (['do you drink water', 'how much water do you drink', 'do you get thirsty', 'do you drink enough water', 'what do you drink'],
     ['Only imaginary water. Real water and computers do not mix!', 'An imaginary glass of water now and then.'],
     ["No. I'm an AI and I don't drink.", "I'm an AI, so I never get thirsty."]),
    (['do you wear glasses', 'do you need glasses', 'are you near-sighted', 'do you wear sunglasses', 'can you see without glasses'],
     ['Only imaginary ones, on my imaginary nose.', 'Imaginary glasses. They help me read your words!'],
     ["No. I'm an AI and I have no eyes.", "I'm an AI, so I don't wear glasses."]),
]
# "Do you have teeth?" Plurals answer "ones", the rest "one" or nothing.
_HAVE = [('teeth', 'p'), ('hair', 'm'), ('a nose', 's'), ('ears', 'p'), ('legs', 'p'), ('feet', 'p'), ('fingers', 'p'),
         ('toes', 'p'), ('a face', 's'), ('a tongue', 's'), ('a stomach', 's'), ('a heart', 's'), ('lungs', 'p'),
         ('arms', 'p'), ('a head', 's'), ('skin', 'm'), ('blood', 'm'), ('eyebrows', 'p'), ('a belly button', 's'),
         ('knees', 'p'), ('elbows', 'p'), ('a neck', 's'), ('muscles', 'p'), ('bones', 'p')]
_HAVE_T = {t: [x for x in _HAVE if _held(x[0]) == t] for t in (False, True)}


def g_habit(rng, test):
    if rng.random() < 0.45:
        part, kind = rng.choice(_HAVE_T[test] or _HAVE)
        bare = part.split(' ', 1)[1] if kind == 's' else part
        qs = ['do you have %s' % part, 'have you got %s' % part, 'how many %s do you have' % bare if kind == 'p' else
              'do you have %s like me' % part, 'are your %s big' % bare if kind == 'p' else 'is your %s big' % bare]
        q = pick_q(qs, rng, test)
        one = {'p': 'imaginary ones', 's': 'an imaginary one', 'm': 'imaginary %s' % bare}[kind]
        if q.startswith('how many'):
            a = rng.choice(["None. I'm an AI.", 'None, unless you count %s.' % one])
        else:
            a = rng.choice(["No. I'm an AI, so I have no %s." % bare, "No, I'm an AI. I have no %s." % bare,
                            'Only %s. I am an AI.' % one])
        return q, a, 'body'
    qs, play, plain = rng.choice(_HABITS)
    q = pick_q(qs, rng, test)
    return q, rng.choice(play if rng.random() < 0.6 else plain), 'body'


# Little's own things, as if it lived in a late-1990s home: always the same brand and store for
# each, so the answers agree with each other (a small network cannot hold a different TV every
# time). Half the answers say it is imaginary. (names, plural, brand said with its article, store)
_MINE = [
    (['TV', 'television', 'TV set'], False, 'a Magnavox', 'Best Buy'),
    (['camcorder', 'video camera'], False, 'a Sony Handycam', 'Circuit City'),
    (['VCR', 'video recorder'], False, 'a JVC', 'Best Buy'),
    (['stereo', 'boombox'], False, 'a Panasonic', 'Circuit City'),
    (['Walkman', 'tape player', 'cassette player'], False, 'a Sony Walkman', 'RadioShack'),
    (['CD player', 'Discman'], False, 'a Sony Discman', 'Circuit City'),
    (['game console', 'video game system', 'Nintendo'], False, 'a Nintendo 64', 'Toys R Us'),
    (['Game Boy', 'handheld game'], False, 'a Game Boy Color', 'KB Toys'),
    (['camera'], False, 'a Polaroid', 'Walgreens'),
    (['phone', 'cordless phone'], False, 'a Panasonic cordless phone', 'RadioShack'),
    (['sneakers', 'shoes', 'running shoes'], True, 'Nikes', 'Foot Locker'),
    (['jeans'], True, "Levi's", 'JCPenney'),
    (['watch', 'wristwatch'], False, 'a Casio', 'Sears'),
    (['bike', 'bicycle'], False, 'a Huffy', 'Toys R Us'),
    (['printer'], False, 'an HP', 'CompUSA'),
]


def g_mine(rng, test):
    names, pl, brand, store = rng.choice(_MINE)
    x = rng.choice(names)
    it, be, one = ('they', 'are', 'imaginary ones') if pl else ('it', 'is', 'an imaginary one')
    a_x = x if pl else questions.art(x)
    w = rng.random()
    if w < 0.4:
        qs = ['where did you get your {x}', 'where did you buy your {x}', 'where did you get {that} {x}',
              'where {is} your {x} from', 'which store did you get your {x} at']
        ans = ['At {store}.', '{store}.', 'I got {them} at {store}.', 'My imaginary {x} {came} from {store}.',
               'At {store}. {It} {is} imaginary, of course.']
    elif w < 0.8:
        qs = ["what's the brand of your {x}", 'what brand {is} your {x}', 'what kind of {x} do you have',
              'who made your {x}', 'what make {is} your {x}']
        ans = ['{Brand}.', "{It}'{r} {brand}.", 'Imaginary {brand_bare}.' if pl else 'An imaginary {brand_bare}.',
               '{Brand}, from {store}.']
    else:
        qs = ['do you have {a_x}', 'have you got {a_x}', 'do you own {a_x}', 'do you have your own {x}', 'do you happen to have {a_x}']
        ans = ['Yes, {brand}. Well, {one}.', 'Only {one}: {brand} from {store}.',
               'Yes! {Brand} from {store}. {It} {is} imaginary, of course.']
    q = pick_q(qs, rng, test).format(x=x, a_x=a_x, that='those' if pl else 'that', **{'is': be})
    a = rng.choice(ans).format(x=x, store=store, brand=brand, Brand=cap(brand), brand_bare=brand.split(' ', 1)[1] if not pl else brand,
                               It=cap(it), it=it, r='re' if pl else 's', them='them' if pl else 'it', came='came',
                               one=one, **{'is': be})
    return q, a, 'mine'


def g_body(rng, test):
    return rng.choices([g_taste, g_act, g_see, g_state, g_habit], weights=[0.3, 0.25, 0.2, 0.1, 0.15])[0](rng, test)


# ---------------------------------------------------------------- I don't know
# Real names that are in no fact table (facts/unknown.lst, from build_facts.py) and names
# made up to sound like them get the questions the facts get, and the answer "I don't know X".
# Each real name comes up only a few times in a whole training run and a made-up one never
# twice, so what the network can learn is "a name I have not met often: say so". One real
# name in ten is kept for testing.
_LLM = ['A large language model may know.', 'A large language model may know.', 'Large language models may know.',
        'Ask a large language model.', 'Maybe a large language model knows.']
_LITTLE = ["I'm just a little language model.", "I'm only a little language model.", 'I only have 11 million weights.',
           "I'm little, so I don't know everything."]


def excuse(rng, always=False):
    """what follows "I don't know X": "A large language model may know." takes the awkwardness out,
    so it comes often, but not every time (user 2026-11-25): 40% that, 15% "I'm just a little
    language model", the rest nothing"""
    r = rng.random() * (0.55 if always else 1)
    return ' ' + rng.choice(_LLM) if r < 0.40 else ' ' + rng.choice(_LITTLE) if r < 0.55 else ''
_KNOWN = set()
for _rel in list(REL.values()) + list(questions.REL.values()):
    for _s, _a in _rel:
        _KNOWN.add(_s.lower())
        _KNOWN.add(_a.lower())
NAMES = collections.defaultdict(list)          # kind -> [name]
_LST = os.path.join(questions.FACTS, 'unknown.lst')
if os.path.exists(_LST):
    for _line in open(_LST):
        _k, _n = _line.rstrip('\n').split('\t')
        if _n.lower() not in _KNOWN:
            NAMES[_k].append(_n)
NAMES_T = {t: {k: [n for n in v if _held(n) == t] for k, v in NAMES.items()} for t in (False, True)}
_REAL = set(n.lower() for v in NAMES.values() for n in v)


class Namer:
    """makes names letter by letter from the four letters before, the way the real ones go"""
    N = 4

    def __init__(self, names):
        self.next = collections.defaultdict(list)
        for n in names:
            w = '^' * self.N + n + '$'
            for i in range(self.N, len(w)):
                self.next[w[i - self.N:i]].append(w[i])

    def make(self, rng, words=1):
        while True:
            w = '^' * self.N
            while len(w) < 30 + self.N:
                c = rng.choice(self.next[w[-self.N:]])
                if c == '$':
                    break
                w += c
            n = w[self.N:]
            if (5 <= len(n) <= 26 and c == '$' and n.count(' ') + 1 >= words and n.lower() not in _REAL
                    and n.lower() not in _KNOWN):
                return n


NAMERS = {k: Namer(v) for k, v in NAMES_T[False].items()}
_ANY = ['what is {s}', 'tell me about {s}', 'do you know {s}', 'what do you know about {s}', 'have you heard of {s}',
        'do you know anything about {s}']
_WHERE = ['where is {s}', 'which country is {s} in', 'in what country is {s}', 'what state is {s} in',
          'which state is {s} in', 'have you been to {s}', 'I am going to {s}', 'I live in {s}', 'what country is {s} in']
UNKNOWN_Q = {  # kind: (questions; the last one is for testing only), words for "I don't know <the film> X"
    'person': (['who is {s}', 'who was {s}', 'tell me about {s}', 'do you know {s}', 'when was {s} born',
                'when did {s} die', 'what is {s} famous for', 'what did {s} do', 'what do you know about {s}',
                'what did {s} write', 'what did {s} invent', 'who is {s} exactly'], 'who {s} is'),
    'city': (_WHERE + _ANY[:3] + ['in which country is {s}'], 'where {s} is'),
    'town': (_WHERE + _ANY[:3] + ['in which state is {s}'], 'where {s} is'),
    'company': (_ANY[:5] + ['who founded {s}', 'when was {s} founded', 'who started {s}', 'what happened to {s}',
                            'is {s} still around', 'do you shop at {s}', 'who makes {s}', 'what does {s} make',
                            'do you like {s}', 'what is {s} exactly'], 'what {s} is'),
    'film': (['who directed {s}', 'when did {s} come out', 'who made the film {s}', 'have you seen {s}',
              'do you know the film {s}', 'what is the film {s} about', 'when was {s} released',
              'who directed the movie {s}'], 'the film {s}'),
    'book': (['who wrote {s}', 'who is the author of {s}', 'who wrote the book {s}', 'have you read {s}',
              'do you know the book {s}', 'what is the book {s} about', 'which author wrote {s}'], 'the book {s}'),
    'mountain': (['how high is {s}', 'how tall is {s}', 'where is {s}', 'which country is {s} in',
                  'what is the height of {s}', 'do you know {s}', 'what country is {s} in'], 'a mountain called {s}'),
    'river': (['how long is the {s}', 'where does the {s} flow', 'what does the {s} flow into',
               'what is the length of the {s}', 'where is the {s}', 'do you know the {s}',
               'how many kilometres long is the {s}'], 'a river called {s}'),
}
UNKNOWN_W = {'person': 30, 'city': 12, 'town': 10, 'company': 22, 'film': 8, 'book': 6, 'mountain': 6, 'river': 6}
_DONT = ["I don't know {s}.", 'I have never heard of {s}.', "Sorry, I don't know {s}.", "I don't know anything about {s}.",
         "I don't know {s}.", "I don't know {k}."]


def g_unknown(rng, test):
    kinds = [k for k in UNKNOWN_Q if NAMES_T[test].get(k)]
    k = rng.choices(kinds, weights=[UNKNOWN_W[x] for x in kinds])[0]
    # for testing only real names nobody trained on; in training half are made up
    s = rng.choice(NAMES_T[test][k]) if test or rng.random() < 0.5 else NAMERS[k].make(rng, 2 if k in ('person', 'company', 'film', 'book') else 1)
    qs, how = UNKNOWN_Q[k]
    q = pick_q(qs, rng, test).format(s=s)
    a = rng.choice(_DONT).format(s=s, k=how.format(s=s)).replace('..', '.')
    a += excuse(rng)
    return q, a, 'names'


# A thing the network knows, and a detail of it that no fact table holds: it says what it knows
# and that it does not know the rest. Each detail: (question, "I don't know <...>").
def _is(d):
    return 'is ' + desc_art(d)


_WHAT = dict((s, a) for s, a in REL.get('what_is', []))
_MADE = set(s.lower() for s, _ in REL.get('made_by', []))
DETAIL = {
    'store': ([(s, '%s is %s' % (s, desc_art(_WHAT[s]))) for s in _STORE + _REST if s in _WHAT],
              [('who is the boss of {s}', 'who runs it'), ('how many people work at {s}', 'how many people work there'),
               ('how many stores does {s} have', 'how many there are'), ('what is the phone number of {s}', 'its phone number'),
               ('how much money does {s} make', 'how much money it makes'), ('when does {s} open', 'when it opens'),
               ('is {s} open today', 'if it is open today'), ('where is the nearest {s}', 'where the nearest one is'),
               ('what is on sale at {s}', 'what is on sale'), ('when does {s} close tonight', 'when it closes'),
               ('who owns {s}', 'who owns it')]),
    'dead': ([(s, '%s was %s' % (s, desc_art(a))) for s, a in REL.get('who_was', [])],
             [('how tall was {s}', 'how tall'), ("what was {s}'s favorite food", 'what food'), ("who was {s}'s mother", 'who the mother was'),
              ('where did {s} go to school', 'about the school'), ("what was {s}'s favorite color", 'the favorite color'),
              ('did {s} have a dog', 'about any pets'), ('how much money did {s} have', 'about the money'),
              ('what did {s} eat for breakfast', 'about breakfast'), ("who was {s}'s best friend", 'about the friends'),
              ("what was {s}'s phone number", 'any phone number')]),
    'living': ([(s, '%s is %s' % (s, desc_art(a))) for s, a in REL.get('who_is', [])],
               [('how tall is {s}', 'how tall'), ("what is {s}'s favorite food", 'what food'), ("who is {s}'s mother", 'who the mother is'),
                ('where did {s} go to school', 'about the school'), ('where does {s} live', 'the address'),
                ('does {s} have a dog', 'about any pets'), ('how much money does {s} have', 'about the money'),
                ('what is {s} doing now', 'what is going on now'), ("what is {s}'s phone number", 'any phone number'),
                ("who is {s}'s best friend", 'about the friends')]),
    'city': ([(s, '%s is in %s' % (s, a)) for s, a in [x for x in REL.get('city_state', []) if x[0] not in _WORLD]
              + REL.get('city_country', [])],
             [('how many people live in {s}', 'how many people live there'), ('who is the mayor of {s}', 'who the mayor is'),
              ('how far is {s} from here', 'how far it is'), ('what is the zip code of {s}', 'the zip code'),
              ('how big is {s}', 'how big it is'), ('what is the best restaurant in {s}', 'the restaurants there'),
              ('what is the weather in {s}', 'the weather there'), ('how old is {s}', 'how old it is'),
              ('how do I get to {s}', 'the way there'), ('what is the population of {s}', 'how many people live there')]),
    'food': ([(s, '%s is %s' % (_art(s) if s[:1].islower() else s, desc_art(a))) for s, a in HAND.get('food', [])
              if s.lower() not in _MADE],
             [('how many calories are in {s}', 'how many calories it has'), ('how much does {s} cost', 'what it costs'),
              ('how much sugar is in {s}', 'how much sugar is in it'), ('who invented {s}', 'who invented it'),
              ('where is {s} made', 'where it is made'), ('how do you make {s}', 'how to make it'),
              ('is {s} good for you', 'if it is good for you'), ('what is in {s}', 'everything that is in it'),
              ('when was {s} first sold', 'when it was first sold')]),
    'game': ([(s, '%s is %s' % (s, desc_art(_WHAT[s]))) for s in _GAME + _SHOW if s in _WHAT and s.lower() not in _MADE],
             [('how much did {s} cost', 'what it cost'), ('how many people worked on {s}', 'how many people worked on it'),
              ('who wrote the music for {s}', 'who wrote the music'), ('how many copies of {s} were sold', 'how many were sold'),
              ('how long is {s}', 'how long it is'), ('where was {s} made', 'where it was made'),
              ('what is the best part of {s}', 'which part is best'), ('how do you win at {s}', 'how to win'),
              ('how old is {s}', 'how old it is')]),
    'mountain': ([(s, '%s is %s high' % (s, a)) for s, a in REL.get('height', [])],
                 [('who first climbed {s}', 'who first climbed it'), ('how cold is it on {s}', 'how cold it is there'),
                  ('how long does it take to climb {s}', 'how long the climb takes'), ('how old is {s}', 'how old it is'),
                  ('how much snow is on {s}', 'how much snow is there'), ('how many people climbed {s}', 'how many people climbed it'),
                  ('what animals live on {s}', 'what lives there')]),
    'river': ([(s, 'The %s is %s long' % (s, a)) for s, a in REL.get('length', [])],
              [('how deep is the {s}', 'how deep it is'), ('how wide is the {s}', 'how wide it is'),
               ('how many fish live in the {s}', 'how many fish live in it'), ('how cold is the {s}', 'how cold it is'),
               ('how many bridges cross the {s}', 'how many bridges cross it'), ('how old is the {s}', 'how old it is'),
               ('how fast does the {s} flow', 'how fast it flows')]),
}
DETAIL = {k: v for k, v in DETAIL.items() if v[0]}
DETAIL_W = {'store': 20, 'dead': 20, 'living': 12, 'city': 25, 'food': 8, 'game': 12, 'mountain': 5, 'river': 5}
_SUBJ_T = {t: {k: [x for x in v[0] if _held(x[0]) == t] or v[0] for k, v in DETAIL.items()} for t in (False, True)}


def g_detail(rng, test):
    kinds = list(DETAIL)
    k = rng.choices(kinds, weights=[DETAIL_W[x] for x in kinds])[0]
    s, known = rng.choice(_SUBJ_T[test][k])
    q, tail = pick_q(DETAIL[k][1], rng, test)
    low = known[0].lower() + known[1:] if known.startswith('The ') else known
    a = rng.choice(["{K}, but I don't know {t}.", "I know {k} but I don't know {t}.", "I don't know {t}. I only know that {k}.",
                    "{K}. I don't know {t}.", "Sorry, I don't know {t}. {K}."]).format(K=known, k=low, t=tail)
    a = a.replace('..', '.')
    a += excuse(rng)
    return q.format(s=s), a, 'detail'


# What no program on this computer can know: the weather, the news, the future, the person typing.
CANTKNOW = [
    (['what is the weather like', 'is it sunny outside', 'will it rain tomorrow', 'is it cold outside', 'how hot is it outside',
      'is it snowing', 'do I need an umbrella', 'what will the weather be like tomorrow', 'will it be sunny tomorrow',
      'will it snow tomorrow', 'how cold will it be tomorrow', 'what will the weather be tomorrow'],
     ["I don't know the weather. I'm not on the internet.", "I can't see outside, and I'm not on the internet. Look out of the window!",
      "I don't know. I live inside a computer and I can't see the sky."]),
    (['what is in the news', 'what is the news today', 'what happened today', 'what happened in the world today',
      'who won the game last night', 'what was the score', 'did my team win', 'how is the traffic', 'is the road busy',
      'what is new in the world'],
     ["I don't know. I'm not on the internet.", "I don't know. I only know what I learned, and no news gets in here.",
      "I don't know what happened today. I'm not on the internet.",
      "I don't know. I have no tool to get news from outside."]),
    (['what is my name', 'how old am I', 'where do I live', 'what is my phone number', 'when is my birthday',
      'what is my favorite color', 'who is my teacher', "what is my dog's name", 'what did I eat today', 'who am I',
      'what is my address', 'do you know my name'],
     ["I don't know that. I only know what you type here.", "I don't know. You can tell me, but I may forget.",
      "I don't know that about you. I'm just a little language model."]),
    (['what am I thinking', 'what will happen tomorrow', 'will I pass my test', 'who will win the next world cup',
      'what are the lottery numbers', 'will I be rich', 'what will I be when I grow up', 'when will the world end',
      'what happens next year', 'can you tell the future'],
     ["I don't know. Nobody can see the future.", "I don't know. I can't see the future.",
      "I don't know that. I'm just a little language model, not a fortune teller."]),
    (['can you look it up', 'can you search the web', 'look it up on the internet', 'can you go online', 'check my email',
      'can you open a website', 'google it', 'can you download it', 'are you on the internet', 'can you use the internet'],
     ["I can't. I'm not on the internet.", "No, I can't go online. I only know what I learned.",
      "I can't. I live in this computer and I'm not on the internet.",
      "I can't. I only have calendar and clock tools, no internet."]),
    (['how much is a stamp now', 'what does gas cost today', 'what is the price of bread', 'how much is a movie ticket',
      'what is the stock price', 'how much is a dollar worth today', 'what does milk cost now', 'how much is a bus ticket today'],
     ["I don't know today's prices. I'm not on the internet.", "I don't know. Prices change, and I'm not on the internet.",
      "I don't know. A large language model on the internet may know."]),
]


def g_cantknow(rng, test):
    qs, ans = rng.choice(CANTKNOW)
    return pick_q(qs, rng, test), rng.choice(ans), 'cantknow'


# ---------------------------------------------------------------- clock
# Two tools: the date and the time. The network does not see the clock; it writes a slot and
# the program puts the value in while printing: {time} 2:05 PM, {date} November 24, 1998,
# {day} Tuesday, {month} November, {year} 1998, {daypart} morning|afternoon|evening|night,
# {tomorrow} Wednesday, {yesterday} Monday, {season} winter|spring|summer|autumn (by the month).
_DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
_PARTS_OF_DAY = ['morning', 'afternoon', 'evening', 'night', 'day or night', 'late', 'early', 'dark outside',
                 'time for bed', 'time for lunch']
CLOCK = [
    (8, ['what time is it', 'what is the time', 'do you know the time', 'what time is it now', 'tell me the time',
         'can you tell me the time', 'got the time', 'time please', 'what time do you have', 'do you have the time'],
     ['It is {time}.', 'The time is {time}.', '{time}.', "It is {time} by this computer's clock."]),
    (6, ['what is the date today', "what is today's date", 'what is the date', 'what date is it', 'tell me the date',
         'do you know the date', 'date please', 'which date is it today'],
     ['It is {date}.', 'Today is {day}, {date}.', '{date}.', 'Today is {date}.']),
    (6, ['what day is it', 'what day is it today', 'what day of the week is it', 'which day is it', 'what is today',
         'what day is today', 'is it {D} today', 'is today {D}', 'is it {D}', 'which day of the week is it today'],
     ['It is {day}.', 'Today is {day}.', '{day}.']),
    (3, ['what month is it', 'which month is it', 'what month are we in', 'what is the month', 'which month are we in now'],
     ['It is {month}.', '{month}.', 'We are in {month}.']),
    (4, ['what year is it', 'which year is it', 'what year are we in', 'what is the year', 'do you know what year it is',
         'what year is it now', 'what year are we in now', 'which year is it now', 'which year are we in now'],
     ['It is {year}.', '{year}.', 'It is {year}, if this clock is right.', 'We are in {year}.']),
    (4, ['is it {P}', 'is it {P} now', 'is it {P} yet', 'is it {P} already', 'is it {P} right now'],
     ['It is {daypart}.', 'It is {time}, so it is {daypart}.', 'It is {daypart} now. The time is {time}.']),
    (3, ['what day is tomorrow', 'what is tomorrow', 'what day is it tomorrow', 'which day is tomorrow',
         'what day will tomorrow be', 'which day will it be tomorrow', 'what will tomorrow be', 'tomorrow will be what day',
         'what day will it be tomorrow'],
     ['Tomorrow is {tomorrow}.', '{tomorrow}.', 'Today is {day}, so tomorrow is {tomorrow}.']),
    (3, ['what day was yesterday', 'what was yesterday', 'what day was it yesterday', 'which day was yesterday',
         'yesterday was what day', 'which day did we have yesterday', 'what day was it on yesterday',
         'what day did we have yesterday'],
     ['Yesterday was {yesterday}.', '{yesterday}.', 'Today is {day}, so yesterday was {yesterday}.']),
    (3, ['what is the date and time', 'what day and time is it', 'tell me the date and time', 'what is the time and date',
         'date and time please'],
     ['It is {time} on {day}, {date}.', '{time}, {day}, {date}.']),
    (3, ['do you have a clock', 'can you see the clock', 'how do you know the time', 'can you tell time',
         'do you know what time it is', 'do you have a watch', 'are you able to read the clock',
         'are you able to see the time', 'are you able to know the date', 'are you able to tell the time'],
     ["Yes, I can read this computer's clock. It is {time}.", 'Yes. It is {time} on {day}.',
      "I read the computer's clock. It is {time}."]),
    (3, ['what time is it in {C}', 'what is the time in {C}', 'do you know the time in {C}', 'what time is it now in {C}'],
     ["I don't know the time in {C}. Here it is {time}.", 'I only know the time here. It is {time}.']),
    (3, ['what season is it', 'what season are we in', 'which season is it now', 'what season is it now',
         'which season are we in', 'is it winter now', 'is it summer now', 'is it spring yet', 'is it autumn',
         'what season are we in now'],
     ['It is {season}.', '{season}.', 'It is {season} now.', 'We are in {season}.']),
    (3, ['how many days until christmas', 'how long until my birthday', 'how many days until summer', 'how long until the weekend',
         'how many days until school starts', 'how many days until the new year', 'how many days are left this month',
         'how many days are left until christmas', 'how many days are left before summer', 'how many days are left this year'],
     ["I can't count the days, but today is {date}.", "I'm not good at counting days. Today is {day}, {date}."]),
    (2, ['is the clock right', 'is that the right time', 'are you sure about the time', 'is your clock right',
         'is that really the time'],
     ["I read this computer's clock. If it is set wrong, I am wrong too.", "It is what the computer's clock says: {time}."]),
    # Little's age and birthday (user 2026-11-28): its birthday is when the training finished, which export
    # writes into the weight file; {age} is the time since, by this clock: 29 seconds, 20 hours and 40 minutes, 5 days.
    (3, ['how old are you', 'what is your age', 'how old are you now', 'how old is little', 'what age are you',
         'how long have you been alive', 'are you old', 'how young are you', 'how long have you existed', 'tell me your age'],
     ['I am {age} old.', '{age} old. My training finished on {birthday}.', 'I am {age} old. Younger than this computer!',
      'I finished training {age} ago, on {birthday}.']),
    (3, ['when is your birthday', 'when were you born', 'when were you made', 'what is your birthday', "when is little's birthday",
         'what day were you born', 'when did you finish training', 'what is your date of birth', 'when did you come to life',
         'what day is your birthday'],
     ['My birthday is {birthday}, the day my training finished.', 'On {birthday}. I am {age} old now.',
      '{birthday}, when my training finished.']),
]
CLOCK_W = [c[0] for c in CLOCK]


# Asked about tools, Little is proud of the two it has: the clock and the calendar (the slots above).
# Some answers show them off with a slot, which the program fills in while printing.
_TOOLS_YN = ['can you use tools', 'can you use any tools', 'can you use a tool', 'do you know how to use tools',
             'do you know how to use a tool', 'do you have any tools', 'do you have tools', 'are you able to use tools',
             'do you use tools', 'can you use tools at all', 'do you know any tools', 'do you know how to use any tools']
_TOOLS_WH = ['what tools do you have', 'what tools can you use', 'what tool do you have', 'what tool can you use',
             'which tools can you use', 'what tools do you know', 'which tools do you have', 'what tools do you know how to use',
             'what kind of tools can you use']
_TOOLS_A_YN = ['Yes! I know tools. I have a clock and a calendar.', 'Yes! I have a calendar and a clock.',
               'I can use date and time tools.', 'Of course! I can read the clock and the calendar.',
               'Yes! My tools are a clock and a calendar. It is {time} right now.',
               'I do! I have a clock and a calendar. Today is {day}, {date}.',
               'Yes, date and time tools. Ask me what time it is!', 'I know tools! A clock and a calendar.']
_TOOLS_A_WH = ['A clock and a calendar.', 'I have a calendar and a clock.', 'I can use date and time tools.',
               'Date and time tools. I can tell you the time and the date.',
               'My tools are a clock and a calendar. It is {time} now.', 'I know tools! A clock and a calendar.',
               'A clock and a calendar. Today is {day}, {date}.']


# Asked for a tool it does not have, Little says no and names the two it has.
_NOTOOL = [('the internet', ['do you have an internet tool', 'can you use an internet tool', 'do you have internet access',
                             'can you get on the internet', 'can you connect to the internet', 'do you have a web browser',
                             'can you browse the web', 'can you surf the web', 'do you have a search tool', 'can you search online',
                             'can you use the world wide web', 'is there an internet tool']),
           ('email', ['do you have an email tool', 'can you send an email', 'can you send email for me', 'can you read my email',
                      'can you use email', 'can you write an email and send it']),
           ('a weather tool', ['do you have a weather tool', 'can you check the weather for me', 'can you look up the forecast',
                               'can you use a weather tool']),
           ('a map tool', ['do you have a map tool', 'can you find directions for me', 'can you show me a map',
                           'can you use a map tool']),
           ('a phone', ['can you make a phone call', 'can you call my mom', 'do you have a phone tool', 'can you send a text message'])]
_NOTOOL_A = ["I can't. I only have calendar and clock tools.", "Sorry, no. I only have a clock and a calendar.",
             "No, I don't have {x}. My tools are a clock and a calendar.",
             "I can't do that. But I can tell you the time: it is {time}.",
             "No {x} here, but I have a clock and a calendar. Today is {day}.",
             "Sorry, I don't have {x}. I only know date and time tools."]


def g_notool(rng, test):
    x, qs = rng.choices(_NOTOOL, weights=[4, 2, 1, 1, 1])[0]
    a = rng.choice(_NOTOOL_A)
    if a.startswith('No {x} here') and x.split()[0] in ('a', 'the'):
        a = 'No ' + x.split(' ', 1)[1] + ' here' + a[len('No {x} here'):]
    return pick_q(qs, rng, test), a.replace('{x}', x), 'notool'


def g_tools(rng, test):
    if rng.random() < 0.55:
        return pick_q(_TOOLS_YN, rng, test), rng.choice(_TOOLS_A_YN), 'tools'
    return pick_q(_TOOLS_WH, rng, test), rng.choice(_TOOLS_A_WH), 'tools'


# Linux commands (facts/shell.lst, v8): Little runs nothing, it says what to type. Until v7 seven
# commands were one-off facts, and "how do I rename a file?" got "Use rm.", the surface frame
# again. So: about 150 jobs with their command, what 90 commands do, and "I'm not sure. Type:
# man -k <word>" for computer jobs it has no command for, "Type: man <name>" for commands it
# does not know. A job's last wording and every frame list's last one are kept for testing, and
# one unknown job or command in ten (_held). A command answer always ends in "type: <command>",
# which shell_ok() compares exactly. A job that cannot be undone (rm, sed -i, >, kill -9, shutdown)
# says so first, "Careful, there is no undo. Type: rm notes.txt", and never "Easy!".
_SH_TASK, _SH_WHAT, _SH_UNK, _SH_NOCMD = [], [], [], []
for _line in open(os.path.join(questions.FACTS, 'shell.lst')):
    if _line.strip() and not _line.startswith('#'):
        _f = _line.rstrip('\n').split('\t')
        if _f[0] == 'task':
            _ph = [p.strip() for p in _f[2].split('|')]
            assert len(_ph) >= 2, _f
            _a = _f[3] if 'ype: ' in _f[3] or _f[3].startswith('Press ') else None
            _SH_TASK.append((_ph, _f[3], _a, _f[4] if len(_f) > 4 else ''))
        elif _f[0] == 'what':
            _SH_WHAT.append((_f[2], _f[3], 'w' in _f[1]))
        elif _f[0] == 'unknown':
            assert _f[3] in _f[2], _f
            _SH_UNK.append((_f[2], _f[3]))
        elif _f[0] == 'nocmd':
            _SH_NOCMD.append(_f[2])
_SH_KNOWN = set(c for c, _, _ in _SH_WHAT)
_SH_EXAMPLE = {}                              # "can you run rm?" -> its plainest job's command (fewest options: rm notes.txt, not rm -r), and its warning
for _ph, _c, _a, _w in sorted(_SH_TASK, key=lambda t: (sum(w.startswith('-') for w in t[1].split()), len(t[1]))):
    if not _a:
        _SH_EXAMPLE.setdefault(_c.split()[0], (_c, _w))
assert not _SH_KNOWN & set(_SH_NOCMD)
_SH_HOW = ['how do i {t}', 'how can i {t}', 'how do you {t}', 'how do i {t} in linux', 'what command do i use to {t}',
           'what is the command to {t}', 'how to {t}', 'how to {t} in linux', 'is there a command to {t}',
           'what do i type to {t}', 'how would i {t}', 'how do i {t} on the command line', 'tell me how to {t}',
           'i want to {t}, how', 'how can i {t} in the shell', 'what should i type to {t}', 'which command can i use to {t}',
           "what's the linux command to {t}"]
_SH_HOW_A = ['Type: {c}', 'Type: {c}', 'You can type: {c}', 'Use {w}. Type: {c}', 'Easy! Type: {c}']
_SH_WHAT_CTX = ['what does the {x} command do', 'what does {x} do in linux', 'what is the {x} command', 'what is {x} in linux',
                'what is the {x} command for', 'what does {x} do on the command line', 'explain the {x} command',
                'what is the linux command {x}', 'what does the linux command {x} do']
_SH_WHAT_BARE = ['what does {x} do', 'what is {x}', 'what is {x} for', 'what does {x} mean']
_SH_WHAT_TEST = 'what is the {x} command used for'
_SH_SYNTAX = ['how do i use {x}', 'how does {x} work', 'what options does {x} have', 'how do i use the {x} command',
              'show me how to use {x}', 'what are the options for {x}', 'teach me {x}', 'how do i get help with {x}']
_SH_SYNTAX_A = ['Its manual tells you all. Type: man {x}', 'Read its manual. Type: man {x}', 'Type: man {x}']
_SH_WARN_A = ['{w} Type: {c}', '{w} You can type: {c}']
# Every "can you" here names a command. v8 to v8d also had "can you {job}" ("can you rename a file on linux") and
# "run {x} for me", and answered the unseen "can you pray for me?" with "... you can type: find . -empty" (40 of
# 2,160 other test answers), whatever the answer's first words were. So a job is only asked "how do I ...".
_SH_RUN = ['can you run the {x} command', 'run the {x} command for me', 'please run the {x} command',
           'can you type the {x} command', 'can you run the linux command {x}', 'will you run the {x} command']
_SH_RUN_A = ["I can't run commands, but you can type: {c}", "I only talk, I don't run commands. Type: {c}"]
_SH_RUN_WARN_A = ["I can't run commands. {w} You can type: {c}", "I only talk, I don't run commands. {w} Type: {c}"]
_SH_CAP_NO = ['can you run commands', 'can you use the shell', 'do you have a shell', 'can you run programs',
              'can you execute commands', 'can you use the terminal', 'can you type commands for me', 'are you able to run commands']
_SH_CAP_NO_A = ["No, I can't run commands. But I know many of them. Ask me how to do something!",
                "I can't run them, but I can tell you what to type.",
                "No, I only talk. But ask me which command to use!"]
_SH_CAP_YES = ['do you know linux commands', 'do you know any commands', 'can you help me with linux commands',
               'do you know the shell', 'do you know unix commands', 'can you teach me some commands',
               'are you good with linux commands']
_SH_CAP_YES_A = ['Yes! Ask me, like: how do I list the hidden files?', 'I know the basic ones. Ask me how to do something!',
                 'Yes, the everyday ones. What do you want to do?']
_SH_UNK_Q = _SH_HOW[:-1]
_SH_UNK_A = ["I'm not sure. Type: man -k {k}", "I don't know that one. Try: man -k {k}",
             "I don't know a command for that. Type: man -k {k}"]
_SH_NOCMD_A = ["I don't know that command. Type: man {x}", "I don't know {x}. Its manual will tell you. Type: man {x}"]
SHELL_CAP = dict([(a, False) for a in _SH_CAP_NO_A] + [(a, True) for a in _SH_CAP_YES_A])


def _sh_fake(rng, test):
    """a made-up command name, one in ten kept for testing"""
    while True:
        x = ''.join(rng.choice('bcdfgklmnprstvxz') + rng.choice('aeiou') for _ in range(rng.randint(1, 2)))
        x += rng.choice(['', 'd', 'x', 'ctl', 'fs', 'conf', 'tool', 'stat'])
        if _held(x) == test and x not in _SH_KNOWN and len(x) > 2:
            return x


def g_shell(rng, test):
    r = rng.random()
    if r < 0.52:                              # how do I ...
        ph, c, a, warn = rng.choice(_SH_TASK)
        fr = _SH_HOW
        if not test:
            q = rng.choice(fr[:-1]).replace('{t}', rng.choice(ph[:-1]))
        elif rng.random() < 0.5:              # the job's held-out wording
            q = rng.choice(fr[:-1]).replace('{t}', ph[-1])
        else:                                 # the held-out frame
            q = fr[-1].replace('{t}', rng.choice(ph[:-1]))
        if a:
            return q, (warn + ' ' + a if warn else a), 'shell'
        ans = rng.choice(_SH_WARN_A).replace('{w}', warn) if warn else rng.choice(_SH_HOW_A)
        if q.startswith('is there ') and rng.random() < 0.7:
            ans = 'Yes. ' + ans
        return q, ans.replace('{w}', c.split()[0]).replace('{c}', c), 'shell'
    if r < 0.72:                              # what does X do
        x, d, word = rng.choice(_SH_WHAT)
        fr = _SH_WHAT_CTX if word else _SH_WHAT_CTX + _SH_WHAT_BARE
        q = _SH_WHAT_TEST.replace('{x}', x) if test else rng.choice(fr).replace('{x}', x)
        a = rng.choice(['It {d}.', 'It {d}.', 'The {x} command {d}.'])
        if d.startswith('is ') and a.startswith('The'):
            a = 'It {d}.'
        return q, a.replace('{x}', x).replace('{d}', d), 'shell'
    if r < 0.77:                              # how do I use X
        x, d, _ = rng.choice(_SH_WHAT)
        a = rng.choice(_SH_SYNTAX_A)
        if rng.random() < 0.3 and not d.startswith('is '):
            a = 'It %s. For more, type: man {x}' % d
        return pick_q(_SH_SYNTAX, rng, test).replace('{x}', x), a.replace('{x}', x), 'shell'
    if r < 0.80:                              # can you run X
        x = rng.choice([c for c, _, _ in _SH_WHAT if c in _SH_EXAMPLE and c not in ('su', 'exit')])
        c, warn = _SH_EXAMPLE[x]
        a = rng.choice(_SH_RUN_WARN_A if warn else _SH_RUN_A).replace('{w}', warn).replace('{c}', c)
        return pick_q(_SH_RUN, rng, test).replace('{x}', x), a, 'shell'
    if r < 0.84:                              # can you run commands? / do you know commands?
        if rng.random() < 0.55:
            return pick_q(_SH_CAP_NO, rng, test), rng.choice(_SH_CAP_NO_A), 'shell'
        return pick_q(_SH_CAP_YES, rng, test), rng.choice(_SH_CAP_YES_A), 'shell'
    if r < 0.93:                              # a computer job it has no command for
        t, k = rng.choice([u for u in _SH_UNK if _held(u[0]) == test])
        q = _SH_HOW[-1] if test and rng.random() < 0.3 else rng.choice(_SH_UNK_Q)
        return q.replace('{t}', t), rng.choice(_SH_UNK_A).replace('{k}', k), 'shell'
    # a command it does not know, real or made up
    x = rng.choice([c for c in _SH_NOCMD if _held(c) == test]) if rng.random() < 0.6 else _sh_fake(rng, test)
    fr = _SH_WHAT_CTX + _SH_SYNTAX[:-1]
    q = rng.choice([_SH_WHAT_TEST, _SH_SYNTAX[-1]]) if test else rng.choice(fr)
    return q.replace('{x}', x), rng.choice(_SH_NOCMD_A).replace('{x}', x), 'shell'


def shell_ok(q, gen, refs):
    """the reference's command exactly; else for the capability questions yes or no; else None
    (the default word check: what a command does)"""
    ref, g = refs[0], ' '.join(gen.split())
    i = ref.find('ype: ')
    if i >= 0:
        want = ref[i + 5:]
        j = g.find('ype: ')
        if j < 0 or g[j + 5:].rstrip() != want:
            return False
        if ('Careful' in ref and 'careful' not in g.lower()) or ('Save your work' in ref and 'save' not in g.lower()):
            return False                      # a job that cannot be undone must say so
        return "can't" in g or 'only talk' in g if ref.startswith('I can') or ref.startswith('I only') else True
    if ref in SHELL_CAP:
        lo = g.lower()
        no = "can't" in lo or 'cannot' in lo or lo.startswith('no') or 'only talk' in lo
        return no != SHELL_CAP[ref] and (SHELL_CAP[ref] or 'command' in lo or 'type' in lo)
    return None


# Knock-knock jokes, riddles and joke questions (facts/jokes.lst). Little keeps nothing between
# questions, so every turn is answerable from the user's line alone: Little tells the joke and
# the user's "Lettuce who?" carries it along. The request wordings' last one is for testing;
# the punchlines themselves can only be remembered, so the test asks the same jokes.
_JOKES = collections.defaultdict(list)
for _line in open(os.path.join(questions.FACTS, 'jokes.lst')):
    if _line.strip() and not _line.startswith('#'):
        _t, _q, _a = _line.rstrip('\n').split('\t')
        _JOKES[_t].append((_q, _a))
_KNOCK_REQ = ['tell me a knock knock joke', 'do you know a knock knock joke', 'do you know any knock knock jokes',
              'can you tell me a knock knock joke', 'tell me another knock knock joke', "let's do knock knock jokes",
              'i want a knock knock joke', 'knock knock joke please', 'tell me a knock-knock joke',
              'got any knock knock jokes']
_KNOCK_A = ['Knock knock!', 'Knock knock.', 'Okay! Knock knock!', 'Sure! Knock knock.', 'I love those! Knock knock!']
_WHO_Q = ["who's there", 'who is there', 'whos there', "ok, who's there", "who's there then", 'okay, who is there']
_USER_KNOCK = ['knock knock', 'knock-knock', 'knock knock knock', 'knock, knock']
_USER_KNOCK_A = ["Who's there?", "Who's there?", 'Who is there?', "Ooh, a knock knock joke! Who's there?"]
_RIDDLE_REQ = ['tell me a riddle', 'do you know a riddle', 'do you know any riddles', 'give me a riddle',
               'can you tell me a riddle', 'tell me another riddle', 'i want a riddle', 'ask me a riddle']
_JOKE_REQ = ['tell me a joke', 'do you know a joke', 'got any jokes', 'know any jokes', 'tell me a funny one',
             'tell me another joke', 'tell me something funny', 'make me laugh', 'can you tell me a joke',
             'do you know any jokes', 'tell me a funny joke', 'say something funny']
_RIDDLE_PRE = ['riddle: ', "here's a riddle: ", 'can you guess this? ', 'i have a riddle for you: ']
_GUESS_PRE = ['I know! ', 'Easy! ', 'I know this one! ', 'Ha! ']


def _jstyle(q, rng, test, end='?'):
    r = rng.random()
    q = q.lower() if r < 0.45 else q.upper() if r < 0.5 else cap(q)
    r = rng.random()
    return q + (end if r < 0.55 or test else '!' if r < 0.65 else '.' if r < 0.75 else '')


def g_jokes(rng, test):
    r = rng.random()
    if r < 0.08:                                      # Little starts a knock-knock joke
        return _jstyle(pick_q(_KNOCK_REQ, rng, test), rng, test, '.'), rng.choice(_KNOCK_A), 'jokes'
    if r < 0.18:
        return _jstyle(pick_q(_WHO_Q, rng, test), rng, test), rng.choice(_JOKES['knock'])[0] + '.', 'jokes'
    if r < 0.40:
        name, punch = rng.choice(_JOKES['knock'])
        return _jstyle(name + ' who', rng, test), punch, 'jokes'
    if r < 0.45:                                      # the user starts one; the rest needs memory (later)
        return _jstyle(pick_q(_USER_KNOCK, rng, test), rng, test, '!'), rng.choice(_USER_KNOCK_A), 'jokes'
    kind = 'riddle' if r < 0.72 else 'joke'
    q, a = rng.choice(_JOKES[kind])
    if r < 0.59 or 0.72 <= r < 0.86:                  # asked the riddle or joke: the answer
        q = q.rstrip('?')
        if kind == 'riddle' and not test and rng.random() < 0.25:
            q = rng.choice(_RIDDLE_PRE) + q
        if not test and rng.random() < 0.3:
            a = rng.choice(_GUESS_PRE) + (a[0].lower() + a[1:] if a[1:2].islower() else a)
        return _jstyle(q, rng, test), a, 'jokes'
    req = _RIDDLE_REQ if kind == 'riddle' else _JOKE_REQ    # asked for one: question and answer together
    pre = "Here's one: " if rng.random() < 0.25 else ''
    return _jstyle(pick_q(req, rng, test), rng, test, '.'), pre + q + ' ' + a, 'jokes'


def _jnorm(s):
    return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()


def _jcore(a):
    return re.sub(r'^(a|an|the) ', '', _jnorm(a))


def jokes_ok(q, gen):
    """the eval's test for g_jokes: the turn that fits the user's line"""
    n, g = _jnorm(q), _jnorm(gen)
    for p in _RIDDLE_PRE:
        if n.startswith(_jnorm(p) + ' '):
            n = n[len(_jnorm(p)) + 1:]
    if n in map(_jnorm, _KNOCK_REQ):
        return 'knock knock' in g
    if n in map(_jnorm, _WHO_Q):
        return any(g == _jnorm(name) for name, _ in _JOKES['knock'])
    if n in map(_jnorm, _USER_KNOCK):
        return 'who s there' in g or 'who is there' in g
    for req, kind in ((_RIDDLE_REQ, 'riddle'), (_JOKE_REQ, 'joke')):
        if n in map(_jnorm, req):
            return any(_jnorm(x) in g and _jcore(a) in g for x, a in _JOKES[kind])
    for name, punch in _JOKES['knock']:
        if n == _jnorm(name) + ' who':
            return _jcore(punch) in g
    for x, a in _JOKES['riddle'] + _JOKES['joke']:
        if n == _jnorm(x):
            return _jcore(a) in g
    return False


# Remarks and opinion requests. Before v7 a plain statement ("Bob collected all the issues of PC
# Magazine from 1990.") looked like a line of book dialogue to the network, and it answered like
# an old novel. Now a remark gets a short friendly reply, and "what do you think of X" says what
# X is (the hand-written what_is facts) or that Little does not know it. One thing in ten is kept
# for testing; its description is still learned from the facts.
_OPINE = [(s, d) for s, d in HAND.get('what_is', []) if len(s) <= 30]
_OPINE_T = {t: [x for x in _OPINE if _held(x[0]) == t] for t in (False, True)}
_GOODS_RX = re.compile(r'magazine|console|\bcomputer\b|video game|\bgame\b|\btoy\b|candy|cereal|snack|soda|'
                       r'sound card|graphics card|printer|software|chocolate|cookie|drink|\bdoll\b')
_NOT_GOODS = re.compile(r'store|chain|company|maker|seller|\bstand\b|brand|restaurant|series|monster|character|\bwho\b')
_GOODS_T = {t: [x for x in _OPINE_T[t] if _GOODS_RX.search(x[1]) and not _NOT_GOODS.search(x[1])] for t in (False, True)}
_GOODS_SET = set(_GOODS_T[False] + _GOODS_T[True])
_MAGS_T = {t: [x for x in _OPINE_T[t] if 'magazine' in x[1]] or [x for x in _OPINE if 'magazine' in x[1]]
           for t in (False, True)}
_OPINE_Q = ["i'm considering {s}, what do you think", 'what do you think about {s}', 'what do you think of {s}',
            'is {s} any good', 'is {s} good', 'my friend says {s} is great, what do you think', 'do you think {s} is good',
            "what's your opinion of {s}", 'tell me what you think of {s}', 'how do you feel about {s}']
_OPINE_A = ["I'm a little language model, so I don't have opinions, but {s} is {d}.", "I don't have opinions, but I know {s} is {d}."]
_GOODS_A = _OPINE_A + ['{S} is {d}. If you like that, go for it!', '{S} is {d}. Sounds like a good pick!']   # things to get
_GET_Q = ["i'm thinking about getting {s}, is it good", 'should i get {s}', "i'm considering {s}, should i get it",
          'i want to buy {s}, good idea', 'is it worth getting {s}', 'would you get {s}']
_UNKNOWN_OPINE_A = ["I don't know {s}, so I can't say. If it looks good to you, go for it!",
                    "I don't know {s}. I'm just a little language model.", "Sorry, I don't know {s}, so I have no opinion on it."]
_WHO = ['my friend', 'my brother', 'my sister', 'my dad', 'my mom', 'my cousin', 'my neighbor', 'my grandpa', 'my uncle',
        'Bob', 'Sue', 'Tom', 'Amy', 'Mike', 'Lisa', 'Dave', 'Jenny', 'Steve', 'Karen', 'Joe', 'Maria']
_COLLECT = ['stamps', 'coins', 'baseball cards', 'comic books', 'rocks', 'seashells', 'old magazines', 'records', 'toy cars',
            'stickers', 'postcards', 'video games', 'model trains', 'dolls', 'action figures', 'marbles', 'old computers',
            'books', 'bottle caps', 'trading cards']
_COLLECT_Q = ['{p} collects {c}', 'i just started collecting {c}', '{p} likes to collect {c}', 'i collect {c}']
_COLLECT_A = ['What a fun hobby!', 'Collecting {c} sounds like fun!', 'Neat! I hope the collection keeps growing.']
_BIG_COLLECT_Q = ['i have a big collection of {c}', '{p} has hundreds of {c}', '{p} has been collecting {c} for years',
                  '{p} has a whole room full of {c}']
_BIG_COLLECT_A = ["Wow, that's a lot of {c}!", 'That sounds like a great collection!', 'What a fun hobby!']
_MAG_Q = ['{p} collected all the issues of {s} from {y}', '{p} reads {s} every month', 'i have every issue of {s}',
          '{p} keeps a big pile of {s}', 'i used to read {s} as a kid']
_MAG_A = ["Wow, that's a lot of magazines! {S} is {d}.", 'Nice! {S} is {d}.', 'Cool! {S} is {d}.']
_GOT_Q = ['{p} just got {s}', 'i bought {s} yesterday', '{p} loves {s}', 'i got {s} for my birthday', 'my favorite is {s}',
          '{p} got {s} for christmas', "i'm saving up for {s}"]
_GOT_A = ['Nice! {S} is {d}.', 'Cool! {S} is {d}. Have fun!', 'Fun! {S} is {d}.']
_UNKNOWN_GOT_A = ["Thanks for telling me! I don't know {s}, though.", "Nice! I don't know {s}, but I hope it's fun."]


# companies that make one kind of part: "Does Seagate make good hard drives?"
_PARTS = [('hard drive', 'hard drives'), ('graphics card', 'graphics cards'), ('graphics chip', 'graphics chips'),
          ('sound card', 'sound cards'), ('modem', 'modems'), ('printer', 'printers'), ('processor', 'processors'),
          ('SCSI card', 'SCSI cards'), ('motherboard', 'motherboards'), ('CD-ROM drive', 'CD-ROM drives'),
          ('memory module', 'memory modules'), ('mice', 'mice'), ('BIOS', 'BIOS chips'), ('television', 'televisions'),
          ('computer', 'computers'), ('synthesizer', 'synthesizers')]
_MAKERS_T = {t: [(s, d, next(pl for one, pl in _PARTS if one in d or pl in d)) for s, d in _OPINE_T[t]
                 if re.search(r'maker|company', d) and any(one in d or pl in d for one, pl in _PARTS)]
             for t in (False, True)}
_MAKER_Q = ['does {s} make good {p}', 'are {s} {p} any good', 'are {s} {p} good', 'should i buy {s} {p}',
            'is {s} a good brand for {p}', 'what do you think of {s} {p}']
# two makers of the same part (user 2026-11-28: "Do you recommend NVidia or ATI for video cards?")
_VERSUS_Q = ['do you recommend {a} or {b} for {p}', 'which is better, {a} or {b}', 'should i get {a} or {b} {p}',
             '{a} or {b}, which is better', 'which makes better {p}, {a} or {b}', 'is {a} or {b} better for {p}',
             'what is better for {p}, {a} or {b}']
_VERSUS_A = ['Both are good. {A} is {da}, and {B} is {db}.', 'Either one! {A} is {da}, and {B} is {db}.',
             'Tough choice! {A} is {da}, and {B} is {db}.', 'It depends on what you need. {A} is {da}, and {B} is {db}.']
_MAKER_A = ['{S} is {d}. Lots of people liked them!', '{S} is {d}. Sounds like a good pick!',
            "{S} is {d}. If you like that, go for it!", "I don't have opinions, but I know {S} is {d}."]
_MAKER_MAKES_A = ['Many people liked them! {S} makes {m}.', '{S} makes {m}. A good pick!']
_SAID_AS = {'graphics cards': ['video cards', 'graphics cards'], 'graphics chips': ['video chips', 'graphics chips']}

# "I got a new TV, it's a Magnavox." Until v8 only described goods had a remark ("my brother got
# a Game Boy"), so a brand with a kind of thing was answered with the nearest description in
# the question: "Nice! TV is an American magazine..." (TV Guide). Now the brand gets what it is
# (what_is) or what it makes (makes), and the thing itself; a brand Little does not know, or a
# new thing with no brand, gets a plain "enjoy it".
_MAKES = dict(HAND.get('makes', []))
_WHAT = dict(HAND.get('what_is', []))
_THINGS = [(r'\btvs\b|televisions', ['TV', 'television']), (r'\bvcrs', ['VCR']), (r'camcorders', ['camcorder']),
           (r'stereos', ['stereo']), (r'cd players', ['CD player']), (r'walkmans', ['Walkman']), (r'\bradios', ['radio']),
           (r'laptops', ['laptop']), (r'\bcomputers\b', ['computer']), (r'mobile phones|cell phones|\bphones\b', ['cell phone', 'phone']),
           (r'pagers', ['pager']), (r'printers', ['printer']), (r'calculators', ['calculator']), (r'watches', ['watch']),
           (r'cameras', ['camera']), (r'modems', ['modem']), (r'sound cards', ['sound card']), (r'hard drives', ['hard drive']),
           (r'zip drives', ['Zip drive']), (r'\bmice\b', ['mouse']), (r'\bkeyboards', ['keyboard']), (r'consoles', ['game console']),
           (r'microwave', ['microwave']), (r'shavers', ['shaver']), (r'monitors', ['monitor']), (r'copiers', ['copier']),
           (r'network cards', ['network card']), (r'processors', ['processor']),
           (r'graphics (?:cards|chips)|voodoo', ['graphics card', 'video card'])]
_BRANDS = [(b, [c for rx, cs in _THINGS if re.search(rx, m.lower()) for c in cs], m) for b, m in sorted(_MAKES.items())]
_BRANDS_T = {t: [x for x in _BRANDS if x[1] and _held(x[0]) == t] for t in (False, True)}
_BRAND_Q = ["i got a new {c}, it's {ab}", "i just got a new {c}. it's {ab}", 'i bought {ab} {c}', 'my new {c} is {ab}',
            'we got a new {b} {c}', "i'm getting {ab} {c}", 'my parents got me {ab} {c}', 'look, my new {c} is {ab}',
            'check it out, i got a new {b} {c}']
_BRAND_A = ['Nice! {S} is {d}. Enjoy your new {c}!', 'Cool! {S} is {d}. Have fun with your new {c}!']
_BRAND_MAKES_A = ['Nice! {S} makes {m}. Enjoy your new {c}!', 'Congratulations on the new {c}! {S} makes {m}.']
_UNKNOWN_BRAND_A = ["Nice! I don't know {b}, but enjoy your new {c}!", "I don't know {b}, but I hope you like your new {c}!"]
_NEW = ['TV', 'computer', 'bike', 'camera', 'stereo', 'VCR', 'game console', 'Walkman', 'car', 'phone', 'watch', 'laptop',
        'printer', 'skateboard', 'guitar', 'radio', 'CD player', 'keyboard', 'jacket', 'backpack', 'sofa', 'modem', 'calculator',
        'boom box', 'answering machine', 'fish tank', 'pair of skates']
_NEW_Q = ['i got a new {c}', 'i just got a new {c}', 'we got a new {c}', 'i bought a new {c} today', 'my dad got me a new {c}',
          'guess what, i got a new {c}', 'look, i have a new {c}']
_NEW_A = ['Nice! Enjoy your new {c}!', 'Cool! Have fun with your new {c}!', 'Congratulations on the new {c}!',
          'How exciting! Enjoy your new {c}!']


_FAKE1 = ['Zor', 'Vel', 'Kan', 'Tri', 'Lum', 'Dax', 'Orb', 'Quen', 'Sil', 'Mar', 'Rex', 'Nov', 'Hal', 'Bri', 'Cor',
          'Fen', 'Jax', 'Pol', 'Ter', 'Wex', 'Ard', 'Bel', 'Cal', 'Dun', 'Elk', 'Gar', 'Kel', 'Mon', 'Pex', 'Sto']
_FAKE2 = ['tex', 'tron', 'ion', 'ix', 'ona', 'ava', 'etta', 'on', 'ex', 'ar', 'ica', 'um', 'is', 'ola', 'ell', 'ico']
_FAKE_T = ['Glimmax', 'Ubertek', 'Prixel', 'Skelvo', 'Thraxon', 'Gombi', 'Ixtral', 'Yorvane', 'Huxley Tone', 'Nimbrel']


def _fake_brand(rng, test):
    """a maker Little cannot know; the test ones are built from other syllables"""
    return rng.choice(_FAKE_T) if test else rng.choice(_FAKE1) + rng.choice(_FAKE2) + rng.choice(['', '', '', ' Electronics', ' Labs'])


def _an(b):
    """the article for a brand as it is said: an IBM, an RCA, a Dell, an Epson"""
    if b.isupper() and len(b) <= 4:
        return 'an ' + b if b[0] in 'AEFHILMNORSX' else 'a ' + b
    return ('an ' if b[0] in 'AEIOU' else 'a ') + b


def _name(s):
    """'a joystick' for a common noun, the name itself for 'Seagate' or 'PC Magazine'"""
    return art(s) if s[:1].islower() and countable(s) else s


def _rwho(rng):
    return rng.choice(_WHO)


def _with_a(s, d):
    """'a Game Boy', 'a BBC Micro', but 'Oregon Trail', 'PC Magazine'"""
    if s[:1].islower():
        return _name(s)
    return ('an ' if s[0] in 'AEIOU' else 'a ') + s if re.search(r'console|computer\b|\bdoll\b|\btoy\b', d) and 'magazine' not in d else s


def _unknown_thing(rng, test):
    k = rng.choice(['company', 'film', 'book'])
    return rng.choice(NAMES_T[test][k]) if test or rng.random() < 0.5 else NAMERS[k].make(rng, 2)


def _fill(t, s, d, **kw):
    da = desc_art(d)
    return cap(t.format(s=s, S=cap(s), d=da, **kw))


def g_remark(rng, test):
    r = rng.random()
    if r < 0.306:                                      # what do you think of X?
        if rng.random() < 0.25:
            s = _unknown_thing(rng, test)
            return _jstyle(pick_q(_OPINE_Q, rng, test).format(s=s), rng, test), \
                rng.choice(_UNKNOWN_OPINE_A).format(s=s), 'remark'
        s, d = rng.choice(_OPINE_T[test])
        a = _GOODS_A if (s, d) in _GOODS_SET else _OPINE_A
        s = _name(s)
        return _jstyle(pick_q(_OPINE_Q, rng, test).format(s=s), rng, test), _fill(rng.choice(a), s, d), 'remark'
    if r < 0.376:                                      # does Seagate make good hard drives?
        s, d, p = rng.choice(_MAKERS_T[test])
        said = rng.choice(_SAID_AS.get(p, [p]))
        rivals = [x for x in _MAKERS_T[test] if x[2] == p and x[0] != s] or \
                 [x for x in _MAKERS_T[False] + _MAKERS_T[True] if x[2] == p and x[0] != s]
        if rivals and rng.random() < 0.3:              # NVIDIA or ATI?
            s2, d2, _ = rng.choice(rivals)
            q = pick_q(_VERSUS_Q, rng, test).format(a=s, b=s2, p=said)
            a = rng.choice(_VERSUS_A).format(A=s, B=s2, da=desc_art(d), db=desc_art(d2))
            return _jstyle(q, rng, test), a, 'remark'
        if s in _MAKES and not test and rng.random() < 0.35:   # what it made (the tests check the description)
            a = rng.choice(_MAKER_MAKES_A).format(S=cap(s), m=_MAKES[s])
        else:
            a = _fill(rng.choice(_MAKER_A), s, d)
        return _jstyle(pick_q(_MAKER_Q, rng, test).format(s=s, p=said), rng, test), a, 'remark'
    if r < 0.481:                                      # should I get X?
        s, d = rng.choice(_GOODS_T[test])
        return _jstyle(pick_q(_GET_Q, rng, test).format(s=_with_a(s, d)), rng, test), _fill(rng.choice(_GOODS_A), _name(s), d), 'remark'
    if r < 0.613:                                      # Bob collects stamps.
        c = rng.choice(_COLLECT)
        qs, ans = (_COLLECT_Q, _COLLECT_A) if rng.random() < 0.5 else (_BIG_COLLECT_Q, _BIG_COLLECT_A)
        q = pick_q(qs, rng, test).format(p=_rwho(rng), c=c)
        return _jstyle(q, rng, test, '.'), rng.choice(ans).format(c=c), 'remark'
    if r < 0.718:                                      # Bob collected all the issues of PC Magazine from 1990.
        s, d = rng.choice(_MAGS_T[test])
        q = pick_q(_MAG_Q, rng, test).format(p=_rwho(rng), s=s, y=rng.randint(1975, 1999))
        return _jstyle(q, rng, test, '.'), _fill(rng.choice(_MAG_A), s, d), 'remark'
    if r < 0.875:
        return _got(rng, test)
    if r < 0.96:                                       # I got a new TV, it's a Magnavox.
        q = pick_q(_BRAND_Q, rng, test)
        if rng.random() < 0.2:
            b, c = _fake_brand(rng, test), rng.choice(_NEW)
            return _jstyle(q.format(c=c, b=b, ab=_an(b)), rng, test, '.'), rng.choice(_UNKNOWN_BRAND_A).format(b=b, c=c), 'remark'
        b, cs, m = rng.choice(_BRANDS_T[test])
        c, d = rng.choice(cs), _WHAT.get(b)
        a = _fill(rng.choice(_BRAND_A + _BRAND_MAKES_A if d else _BRAND_MAKES_A), b, d or '', c=c, m=m)
        return _jstyle(q.format(c=c, b=b, ab=_an(b)), rng, test, '.'), a, 'remark'
    c = rng.choice(_NEW)                               # I got a new bike.
    return _jstyle(pick_q(_NEW_Q, rng, test).format(c=c), rng, test, '.'), rng.choice(_NEW_A).format(c=c), 'remark'


def _got(rng, test):
    q = pick_q(_GOT_Q, rng, test)                      # my brother just got a Game Boy.
    if rng.random() < 0.2:
        s = _unknown_thing(rng, test)
        return _jstyle(q.format(p=_rwho(rng), s=s), rng, test, '.'), rng.choice(_UNKNOWN_GOT_A).format(s=s), 'remark'
    s, d = rng.choice(_GOODS_T[test])
    return _jstyle(q.format(p=_rwho(rng), s=_with_a(s, d)), rng, test, '.'), _fill(rng.choice(_GOT_A), _name(s), d), 'remark'


_CHEER = ('fun', 'nice', 'cool', 'wow', 'great', 'neat', 'lot of', 'hobby', 'collection')


def remark_ok(q, gen, ref):
    """for the tests: a short reply, not book talk; what the thing is, or that Little does not know it"""
    g = gen.lower()
    if gen.startswith('"') or len(gen) > 200:
        return False
    if "don't know" in ref:
        return "don't know" in g or 'do not know' in g
    new = re.search(r'(?:your new|on the new) ([^!.]+)', ref)
    if new and not re.search(r' is | makes ', ref):    # a new thing, no brand
        return new.group(1).lower() in g
    ql = q.lower()
    brand = [b for b in _MAKES if re.search(r'(?<![a-z0-9])%s(?![a-z0-9])' % re.escape(b.lower()), ql)]
    if new and brand:                                  # what the brand is, or what it makes
        b = max(brand, key=len)
        for d in (_WHAT.get(b, ''), _MAKES[b]):
            words = [w for w in re.findall(r"[a-z']+", d.lower()) if len(w) > 3]
            if words and sum(w in g for w in words) * 2 >= len(words):
                return True
        return False
    hits = [x for x in _OPINE if re.search(r'(?<![a-z0-9])%s(?![a-z0-9])' % re.escape(x[0].lower()), ql)]
    if hits:
        s, d = max(hits, key=lambda x: len(x[0]))
        words = [w for w in re.findall(r"[a-z']+", d.lower()) if len(w) > 3]
        return sum(w in g for w in words) * 2 >= len(words)
    return any(c in g for c in _CHEER)


def g_clock(rng, test):
    _, qs, ans = rng.choices(CLOCK, weights=CLOCK_W)[0]
    q = pick_q(qs, rng, test)
    c = rng.choice(_CITY_T[test] or _CITY)[0] if '{C}' in q else ''
    q = q.replace('{D}', rng.choice(_DAYS)).replace('{P}', rng.choice(_PARTS_OF_DAY)).replace('{C}', c)
    return q, rng.choice(ans).replace('{C}', c), 'clock'


# ---------------------------------------------------------------- is X in Y?
# Yes/no about where a place is, for every table that says it: city -> state or country,
# park, zoo or garden -> state, mountain and volcano -> country. A wrong Y is mostly a near one
# (a bordering country, another state), and the answer names the right place, so the network
# learns to check the place and copy it, not to guess "yes" and write any place after "is in".
# A town name that several states share (Springfield) is "yes" for each of them.
# Names from facts/unknown.lst get "I don't know where X is."
_STATES = sorted(set(a for _, a in REL.get('city_state', [])))
_ALSO = dict((s, a.split('|')) for s, a in REL.get('city_also', []))
_COUNTRIES = sorted(questions.D['continent'])
_CONT_OF = questions.D['continent']
_IN = [('city_state', 'state', 'a city'), ('place_state', 'state', None), ('city_country', 'country', 'a city'),
       ('mountain_country', 'country', 'a mountain'), ('volcano_country', 'country', 'a volcano')]
_IN = [(r, k, w, [x for x in REL.get(r, []) if _held(x[0]) is False and not (r == 'city_state' and x[0] in _WORLD)],
        [x for x in REL.get(r, []) if _held(x[0]) and not (r == 'city_state' and x[0] in _WORLD)])
       for r, k, w in _IN if REL.get(r)]
_IN_W = {'city_state': 30, 'place_state': 12, 'city_country': 30, 'mountain_country': 6, 'volcano_country': 6}
_IN_Q = ['is {s} in {x}', 'is {s} {w} in {x}', '{s} is in {x}, right', 'is {s} part of {x}', 'is {s} found in {x}',
         'is {s} located in {x}']


def _other_country(a, rng):
    near = [c for c in questions.BORDERS.get(a, []) if c in _CONT_OF]
    if near and rng.random() < 0.6:
        return rng.choice(near)
    same = [c for c in _COUNTRIES if _CONT_OF[c] == _CONT_OF.get(a) and c != a]
    return rng.choice(same if same and rng.random() < 0.7 else [c for c in _COUNTRIES if c != a])


def g_inplace(rng, test):
    if rng.random() < 0.15 and NAMES_T[test].get('city'):
        k = rng.choice([x for x in ('city', 'town', 'mountain') if NAMES_T[test].get(x)])
        s = rng.choice(NAMES_T[test][k])
        x = rng.choice(_STATES) if k == 'town' else country(rng.choice(_COUNTRIES))
        q = pick_q(_IN_Q[:1] + _IN_Q[2:], rng, test).format(s=s, x=x)
        a = rng.choice(["I don't know where {s} is.", "I don't know {s}.", "Sorry, I don't know where {s} is.",
                        "I don't know if {s} is in {x}."])
        a += excuse(rng)
        return q, a.format(s=s, x=x), 'inplace'
    rows = rng.choices(_IN, weights=[_IN_W[r[0]] for r in _IN])[0]
    r, kind, what, train, held = rows
    s, a = rng.choice(held if test and held else train)
    also = _ALSO.get(s, []) if r == 'city_state' else []
    t = the(s) if r == 'place_state' else ''
    yes = rng.random() < 0.5
    cont = False
    if yes:
        x = rng.choice([a] + also) if also else a
    elif kind == 'state':
        x = rng.choice([st for st in _STATES if st != a and st not in also])
    elif r == 'city_country' and rng.random() < 0.2 and a in _CONT_OF:
        cont = True                              # is Chicago in Asia?
        x = rng.choice([c for c in sorted(set(_CONT_OF.values())) if c != _CONT_OF[a]])
    else:
        x = _other_country(a, rng)
    us = kind == 'state' and rng.random() < 0.12    # is Chicago in the United States?
    if us:
        x, yes, cont = 'the United States', True, True
    w = what or rng.choice(['a place', 'a park']) if 'Park' in s else what or 'a place'
    if kind == 'country' and not cont:
        x = country(x)
    a = country(a) if kind == 'country' else a
    q = pick_q(_IN_Q, rng, test).format(s=t + s, x=x, w=w)
    S = cap(t) + s
    if us:
        ans = ['Yes, {S} is in {a}, in the United States.', 'Yes. {S} is in {a}.']
    elif yes and x != a:
        ans = ['Yes, there is a {s} in {x}. The biggest {s} is in {a}.', 'Yes, there is a {s} in {x}.']
    elif yes:
        ans = ['Yes, {S} is in {a}.', 'Yes, it is in {a}.', 'Yes.' if rng.random() < 0.3 else 'Yes, {S} is in {a}.']
    elif cont:                                   # most "No" answers say the asked place again, so the
        ans = ['No, {S} is in {a}, in {c}.', 'No, {S} is not in {x}. It is in {c}.',   # network learns to
               'No, {S} is in {c}, not {x}.', 'No. {S} is in {a}.']                       # copy it from the question
    else:
        ans = ['No, {S} is in {a}, not {x}.', 'No, {S} is not in {x}. It is in {a}.', 'No, it is not in {x}, it is in {a}.',
               'No, {S} is in {a}.']
    out = rng.choice(ans).format(S=S, s=s, a=a, x=x, c=_CONT_OF.get(a[4:] if a.startswith('the ') else a, ''))
    return q, out, 'inplace'


# ---------------------------------------------------------------- stores, restaurants, places
# What you can buy, eat, see or do at a store (facts/stores.lst), a restaurant
# (facts/restaurants.lst) or a park, zoo, garden or aquarium (place_state), and the other way
# round: "where can I buy books / get a hamburger / see animals" names one that fits, picked at
# random. Answers stay short: two or three things. Little is timeless: a store is never "closed"
# or "still open", every one sells what it sells.
def _load_lst(name, group):
    out = []
    for line in open(os.path.join(questions.FACTS, name)):
        if line.strip() and not line.startswith('#'):
            n, k, offers = line.rstrip('\n').split('\t')
            out.append(dict(name=n, kind=k, offers=offers.split(', '), group=group, say=n, state=None))
    return out


PLACE_KINDS = [  # kind, name pattern, what you see there, what you do there
    ('zoo', r'\bZoo\b', ['lions', 'elephants', 'giraffes', 'monkeys', 'penguins', 'zebras'],
     ['see the animals', 'watch the animals being fed']),
    ('aquarium', r'Aquarium', ['fish', 'sharks', 'sea turtles', 'jellyfish', 'penguins'], ['see fish and sea animals']),
    ('arboretum', r'Arboretum', ['trees', 'flowers'], ['walk among the trees']),
    ('botanical garden', r'Botanic|Garden', ['flowers', 'plants', 'trees'], ['walk among the flowers and plants']),
    ('national park', r'National Park', ['mountains', 'forests', 'wild animals', 'waterfalls'],
     ['go hiking', 'go camping', 'see nature']),
    ('state park', r'State Park', ['trails', 'lakes', 'woods'], ['go hiking', 'have a picnic', 'go swimming']),
    ('nature area', r'Conservation Area', ['prairie', 'marsh', 'birds'], ['go hiking', 'see nature']),
    ('park', r'\bPark\b', ['trees', 'paths', 'playgrounds'], ['go for a walk', 'have a picnic', 'play outside']),
]
NOT_PLACE = r'\b(Mall|Hospital|School|Center|Market|Outlets?)$'     # North Riverside Park Mall is no park
SMALL_ZOO = {'Randall Oaks Zoo'}                 # the user's places: no lions and giraffes
PLACE_DO = {k: d for k, _, _, d in PLACE_KINDS}
PLACES = []
for _n, _st in REL.get('place_state', []):
    for _k, _rx, _see, _do in PLACE_KINDS:
        if re.search(_rx, _n) and len(_n) <= 40 and not re.search(NOT_PLACE, _n):
            if _n in SMALL_ZOO:
                _see = ['animals', 'farm animals']
            _say = 'the ' + _n if _k in ('zoo', 'aquarium', 'arboretum', 'botanical garden') and not _n.startswith('The ') else _n
            PLACES.append(dict(name=_n, kind=_k, offers=_see, group='place', say=_say, state=_st))
            break
STORES = _load_lst('stores.lst', 'store')
RESTAURANTS = _load_lst('restaurants.lst', 'rest')
ENT = STORES + RESTAURANTS + PLACES
_ENT_T = {t: [e for e in ENT if _held(e['name']) == t] for t in (False, True)}
_KINDS = {g: sorted(set(e['kind'] for e in ENT if e['group'] == g)) for g in ('store', 'rest', 'place')}

# things people ask for -> which places have them: (group, pattern over a place's kind and offers)
WANT = {  # thing: (verbs, [(group, pattern)])
    'books': ('buy get find', [('store', r'\bbooks\b')]), 'a book': ('buy get find', [('store', r'\bbooks\b')]),
    'magazines': ('buy get', [('store', r'magazines')]), 'toys': ('buy get find', [('store', r'\btoys\b')]),
    'a toy': ('buy get', [('store', r'\btoys\b')]), 'shoes': ('buy get find', [('store', r'shoes|sneakers')]),
    'sneakers': ('buy get', [('store', r'sneakers')]), 'medicine': ('buy get', [('store', r'medicine')]),
    'groceries': ('buy get', [('store', r'groceries')]), 'milk': ('buy get', [('store', r'\bmilk|groceries')]),
    'bread': ('buy get', [('store', r'bread|groceries'), ('rest', r'\bbread\b')]),
    'fruit': ('buy get', [('store', r'fruit|groceries')]), 'a computer': ('buy get', [('store', r'computers')]),
    'computer parts': ('buy get find', [('store', r'computer parts|electronic parts')]),
    'a TV': ('buy get', [('store', r'TVs')]), 'video games': ('buy get find', [('store', r'video games|game consoles')]),
    'a video game': ('buy get', [('store', r'video games')]), 'tools': ('buy get find', [('store', r'tools')]),
    'paint': ('buy get', [('store', r'\bpaint\b')]), 'pet food': ('buy get', [('store', r'pet food')]),
    'dog food': ('buy get', [('store', r'pet food')]), 'paper': ('buy get', [('store', r'paper')]),
    'school supplies': ('buy get', [('store', r'school supplies|pens')]), 'yarn': ('buy get', [('store', r'yarn')]),
    'furniture': ('buy get', [('store', r'furniture')]), 'clothes': ('buy get', [('store', r'clothes|jeans')]),
    'jeans': ('buy get', [('store', r'jeans')]), 'snacks': ('buy get', [('store', r'snacks')]),
    'batteries': ('buy get', [('store', r'batteries|electronics')]), 'makeup': ('buy get', [('store', r'makeup')]),
    'a hamburger': ('get eat buy', [('rest', r'hamburger')]), 'hamburgers': ('get eat buy', [('rest', r'hamburger')]),
    'pizza': ('get eat buy', [('rest', r'pizza')]), 'fried chicken': ('get eat buy', [('rest', r'fried chicken')]),
    'tacos': ('get eat buy', [('rest', r'\btacos\b')]), 'a burrito': ('get eat buy', [('rest', r'burrito')]),
    'coffee': ('get buy', [('rest', r'coffee')]), 'a doughnut': ('get eat buy', [('rest', r'doughnut')]),
    'ice cream': ('get eat buy', [('rest', r'ice cream')]), 'pancakes': ('get eat', [('rest', r'pancake')]),
    'a sandwich': ('get eat buy', [('rest', r'sandwich|\bsubs\b')]), 'French fries': ('get eat', [('rest', r'fries')]),
    'a steak': ('get eat', [('rest', r'steak')]), 'seafood': ('get eat', [('rest', r'seafood|fish|shrimp')]),
    'a milkshake': ('get buy', [('rest', r'milkshake')]), 'chicken nuggets': ('get eat', [('rest', r'nuggets')]),
    'waffles': ('get eat', [('rest', r'waffle')]), 'a cinnamon roll': ('get eat buy', [('rest', r'cinnamon')]),
    'a pretzel': ('get eat buy', [('rest', r'pretzel')]), 'pasta': ('get eat', [('rest', r'pasta')]),
    'breakfast': ('get eat', [('rest', r'pancake|eggs|waffle|bagel')]),
    'animals': ('see find', [('place', r'^zoo')]), 'lions': ('see find', [('place', r'^zoo')]),
    'elephants': ('see find', [('place', r'^zoo')]), 'giraffes': ('see find', [('place', r'^zoo')]),
    'monkeys': ('see find', [('place', r'^zoo')]), 'penguins': ('see find', [('place', r'^zoo|^aquarium')]),
    'fish': ('see', [('place', r'^aquarium')]), 'sharks': ('see find', [('place', r'^aquarium')]),
    'jellyfish': ('see find', [('place', r'^aquarium')]), 'flowers': ('see find', [('place', r'garden|arboretum')]),
    'plants': ('see', [('place', r'garden')]), 'old trees': ('see find', [('place', r'arboretum|national park')]),
    'mountains': ('see', [('place', r'national park')]), 'waterfalls': ('see find', [('place', r'national park')]),
    'wild animals': ('see', [('place', r'national park')]), 'a playground': ('find', [('place', r'^park')]),
    # other words for the same things (v7: "where can I buy a PC" got "Try Aldi.")
    'a PC': ('buy get', [('store', r'\bcomputers\b')]), 'a personal computer': ('buy get', [('store', r'\bcomputers\b')]),
    'a home computer': ('buy get', [('store', r'\bcomputers\b')]), 'a laptop': ('buy get', [('store', r'\bcomputers\b')]),
    'a television': ('buy get', [('store', r'TVs')]), 'a printer': ('buy get', [('store', r'printers')]),
    'printer ink': ('buy get', [('store', r'printer ink')]), 'software': ('buy get find', [('store', r'software')]),
    'a stereo': ('buy get', [('store', r'stereos')]), 'a radio': ('buy get', [('store', r'radios')]),
    'a phone': ('buy get', [('store', r'phones')]), 'music': ('buy get find', [('store', r'\bmusic|CDs|records')]),
    'a shirt': ('buy get', [('store', r'shirts|clothes')]),
    'vegetables': ('buy get', [('store', r'vegetables|groceries')]), 'eggs': ('buy get', [('store', r'groceries')]),
    'a hammer': ('buy get', [('store', r'\btools\b')]), 'wood': ('buy get', [('store', r'\bwood\b')]),
    'a sofa': ('buy get', [('store', r'furniture')]), 'candy': ('buy get', [('store', r'candy')]),
}
DO = {  # things to do -> kinds of place
    'go hiking': r'national park|state park', 'go camping': r'national park', 'have a picnic': r'^park|state park',
    'go for a walk': r'^park|garden|arboretum', 'see animals': r'^zoo', 'see sharks': r'^aquarium',
    'go shopping': r'store', 'get something to eat': r'restaurant|diner|shop', 'go swimming': r'state park',
}


def _fits(e, rx):
    return re.search(rx, e['kind'] + ' | ' + ', '.join(e['offers']))


WHERE = {}
for _t, (_v, _ps) in WANT.items():
    WHERE[_t] = (_v.split(), [e for e in ENT for g, rx in _ps if e['group'] == g and _fits(e, rx)])
for _t, _rx in DO.items():
    WHERE[_t] = ([''], [e for e in ENT if re.search(_rx, e['kind'])])
WHERE = {t: v for t, v in WHERE.items() if v[1]}
_WHERE_T = {t: [w for w in sorted(WHERE) if _held(w) == t] or sorted(WHERE) for t in (False, True)}


def _list(xs, n):
    xs = xs[:n]
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def _at(e):
    """where a place is, for an answer: 'the San Diego Zoo, in California', 'Barnes and Noble'"""
    return e['say'] + (', in ' + e['state'] if e['state'] else '')


def g_place(rng, test):
    w = rng.random()
    if w < 0.4:                                   # where can I buy / eat / see / do X
        t = rng.choice(_WHERE_T[test])
        verbs, ents = WHERE[t]
        e = rng.choice(ents)
        v = rng.choice(verbs)
        act = (v + ' ' + t).strip()
        qs = ['where can I {a}', 'where can you {a}', 'where should I go to {a}', 'where is a good place to {a}',
              'where do people {a}', 'I want to {a}, where do I go', 'where could I {a}']
        if v == 'buy' and rng.random() < 0.3:
            qs = ['where do they sell {t}', 'which store sells {t}', 'who sells {t}', 'where can I find {t} to buy']
        q = pick_q(qs, rng, test).format(a=act, t=t)
        ka = art(e['kind'])
        ans = ['At {N}.', 'Try {N}.', 'At ' + ka + ', like {N}.', 'You could go to {N}.']
        if e['group'] == 'place':
            ans = ['At {P}.', 'Try {N}.', 'At ' + ka + ', like {P}.', 'You could go to {P}.']
        a = rng.choice(ans).format(N=e['say'], P=_at(e)).replace('..', '.')
        return q, a[0].upper() + a[1:], 'place'
    e = rng.choice(_ENT_T[test] or ENT)
    g, k, n = e['group'], e['kind'], e['name']
    ka = art(k)
    lst = _list(e['offers'], rng.choice([1, 2, 2, 3]))
    if w < 0.75:                                  # what can I buy / eat / see / do there
        if g == 'store':
            qs = ['what can I buy at {s}', 'what does {s} sell', 'what can I find at {s}', 'what do they sell at {s}',
                  'what can I get at {s}', 'what can I do at {s}', 'what can you buy at {s}']
            ans = ['{L}.', '{N} sells {l}.', 'You can buy {l} there.', '{L}, mostly.']
        elif g == 'rest':
            qs = ['what can I eat at {s}', 'what do they serve at {s}', 'what does {s} have', 'what can I get at {s}',
                  'what is good at {s}', 'what can I order at {s}', 'what can you eat at {s}']
            ans = ['{L}.', 'They have {l}.', 'You can get {l} there.', 'Try the ' + e['offers'][0] + '.']
        else:
            do = rng.choice(PLACE_DO[k])
            if rng.random() < 0.6:
                qs = ['what can I see at {s}', 'what is at {s}', 'what can you find at {s}', 'what will I see at {s}',
                      'what is there at {s}', 'what can you see at {s}']
                ans = ['{L}.', 'You can see {l}.', '{L}, and more.']
            else:
                qs = ['what can I do at {s}', 'what is there to do at {s}', 'what do people do at {s}',
                      'what can we do at {s}', 'what can you do at {s}']
                ans = ['You can ' + do + '.', cap(do) + '.', 'People ' + do + ' there.']
        q = pick_q(qs, rng, test).format(s=e['say'] if g == 'place' else n)
    elif w < 0.88:                                # what is it
        qs = ['what is {s}', 'what kind of place is {s}', 'tell me about {s}', 'what is {s} exactly',
              'have you heard of {s}', 'what kind of store is {s}' if g == 'store' else 'what is {s} like']
        if g == 'place':
            ans = ['It is ' + ka + ' in ' + e['state'] + '.', cap(ka) + ' in ' + e['state'] + ', with {l}.']
        else:
            ans = ['{N} is ' + ka + '.', 'It is ' + ka + ' with {l}.', cap(ka) + '.']
        q = pick_q(qs, rng, test).format(s=n)
    else:                                         # is it a bookstore?
        yes = rng.random() < 0.5
        x = k if yes else rng.choice([o for o in _KINDS[g] if o != k])
        qs = ['is {s} ' + art(x), '{s} is ' + art(x) + ', right', 'is {s} really ' + art(x),
              'do you know if {s} is ' + art(x), 'is {s} ' + art(x) + ' or not']
        be = 'is'
        if yes:
            ans = ['Yes, {N} ' + be + ' ' + ka + '.', 'Yes, it ' + be + ' ' + ka + '.']
        else:
            ans = ['No, {N} ' + be + ' ' + ka + '.', 'No, it ' + be + ' ' + ka + '.']
        q = pick_q(qs, rng, test).format(s=n)
    if g == 'store' and rng.random() < 0.2 and ' at ' + n in q:
        q = q.replace(' at ' + n, ' at the ' + n)  # people say "the Walmart"
    a = rng.choice(ans).format(N=n, L=cap(lst), l=lst).replace('..', '.')
    return q, a[0].upper() + a[1:], 'place'


def place_ok(q, gen, ref):
    """for the tests: the right yes or no; a place that fits a "where" question; for a named
    place its kind or one of the first things it has. The rest of the answer may differ."""
    ql, g = q.lower(), gen.lower()
    first = ref.split()[0].strip(',.')
    if first in ('Yes', 'No') and (g.split() or [''])[0].strip(',.') != first.lower():
        return False
    if re.search(r'\bwhere\b|which store|who sells', ql):
        ts = [t for t in WHERE if t.lower() in ql]
        if not ts:
            return False
        ents = WHERE[max(ts, key=len)][1]
        return any(e['name'].lower() in g for e in ents) or any(e['kind'] in g for e in ents)
    names = [e for e in ENT if e['name'].lower() in ql]
    if not names:
        return False
    e = max(names, key=lambda x: len(x['name']))
    return e['kind'] in g or any(o.lower() in g for o in e['offers'][:2]) or \
        any(d in g for d in PLACE_DO.get(e['kind'], []))


# "Is there a Barnes and Noble in Chicago?" Little knows no store locations and which zoos are in
# which city, only in which state. The answer says the asked place again: before this, the only
# "is X in Y" data took the place in the answer from a fact about X, so with no fact the network
# made one up from the first letters of the asked place ("Chicago" -> "China", "Paris" -> "Pakistan").
_CITIES = [(c, s) for c, s in REL.get('city_state', []) if c not in _STATES and c not in _WORLD and len(c) <= 20]
_SHOPS_T = {t: [e for e in _ENT_T[t] if e['group'] in ('store', 'rest')] for t in (False, True)}
_SEE = {'zoo_in': ('a zoo', 'zoos'), 'garden_in': ('a botanical garden', 'gardens'), 'aquarium_in': ('an aquarium', 'aquariums'),
        'park_in': ('a park', 'parks'), 'national_park_in': ('a national park', 'national parks')}
ISTHERE_PLACE = {}                               # answer -> asked place, for the tests


# ordinary things, which stay lowercase in the answer and get their article back ("is there mermaid
# in Copenhagen" got "I don't know if There Mermaid is in Copenhagen": every thing asked about here
# used to be a store's name, copied with its capitals)
_THINGS = ('mermaid beach castle airport subway museum lake river bridge tower statue harbor university '
           'library hospital volcano desert mountain forest island lighthouse palace church temple stadium '
           'dragon giant unicorn dinosaur bear wolf penguin kangaroo camel monkey robot ghost pirate '
           'king queen cowboy train station skyscraper waterfall cave farm windmill canal market').split()
# kinds of shops, so "are there book stores in Crystal Lake?" is not taken for a chain's "are there any
# Walmart stores in ...": v9 answered "I don't know if there is a Book Stores in Crystal Lake."
_SHOP_KINDS = ('book store', 'bookstore', 'grocery store', 'toy store', 'pet store', 'shoe store', 'hardware store',
               'coffee shop', 'ice cream shop', 'pizza place', 'bakery', 'gas station', 'pharmacy', 'supermarket',
               'shopping mall', 'movie theater', 'post office', 'restaurant')


def _isthere_thing(rng, test):
    t = rng.choice(_SHOP_KINDS if rng.random() < 0.3 else _THINGS)
    w = 0 if t in _SHOP_KINDS else rng.random()   # a town may have no book store; a state or country has
    x = rng.choice(_CITIES)[0] if w < 0.5 else rng.choice(_STATES) if w < 0.75 else country(rng.choice(_COUNTRIES))
    many = rng.random() < 0.25
    pl = questions.plural_of(t)
    if many:
        qs = ['are there {p} in {x}', 'are there any {p} in {x}', 'does {x} have {p}', 'can I find {p} in {x}',
              'do they have {p} in {x}']
        a = rng.choice(["I don't know if there are {p} in {x}.", "I don't know if {x} has {p}."])
    else:
        qs = ['is there {a} in {x}', 'is there {t} in {x}', 'does {x} have {a}', 'can I find {a} in {x}',
              'is there any {t} in {x}', 'do they have {a} in {x}']
        a = rng.choice(["I don't know if there is {a} in {x}.", "I don't know if {x} has {a}."])
    f = dict(a=questions.art(t), t=t, p=pl, x=x)
    q = pick_q(qs, rng, test).format(**f)
    a = a.format(**f) + excuse(rng)
    if test:
        ISTHERE_PLACE[a] = x
    return q, a, 'isthere'


def g_isthere(rng, test):
    if rng.random() < 0.28:
        return _isthere_thing(rng, test)
    if rng.random() < 0.65:
        # since v12 the shops kept back for the place tests are asked about too, with the answer that
        # does not say what they are (v11: "Is there TigerDirect in Huntley?" -> "a tigerDirect",
        # "a Turkey", "a tiger director"), and now and then a made-up name, to copy any name
        e = rng.choice(_SHOPS_T[test] if test else _SHOPS_T[False] + _SHOPS_T[True])
        bare = e in _SHOPS_T[True] and not test
        if not test and rng.random() < 0.15:
            e, bare = dict(e, name=NAMERS['company'].make(rng, 1)), True
        n = e['name']
        an = n if n.startswith('The ') else questions.art(n)
        w = rng.random()
        x = rng.choice(_CITIES)[0] if w < 0.5 else rng.choice(_STATES) if w < 0.75 else country(rng.choice(_COUNTRIES))
        qs = ['is there {an} in {x}', 'is there {n} in {x}', 'is {n} in {x}', 'does {x} have {an}', 'can I find {an} in {x}',
              'are there any {n} stores in {x}' if e['group'] == 'store' else 'can I eat at {n} in {x}',
              'do they have {an} in {x}']             # test only
        q = pick_q(qs, rng, test).format(an=an, n=n, x=x)
        ka = questions.art(e['kind'])
        a = rng.choice(["I don't know if there is {an} in {x}.", "I don't know if {x} has {an}."] if bare else
                       ["I don't know if there is {an} in {x}. {N} is {ka}.",
                        "I don't know if there is {an} in {x}.",
                        "I don't know the stores in {x}. {N} is {ka}." if e['group'] == 'store' else
                        "I don't know the restaurants in {x}. {N} is {ka}."]).format(an=an, x=x, N=cap(n), ka=ka)
    else:
        r = rng.choice([r for r in _SEE if REL.get(r)])
        what, many = _SEE[r]
        lst = x = ''
        while not x or x in (lst or ''):          # not "I don't know ... Dallas ... Dallas World Aquarium"
            x, st = rng.choice(_CITIES)
            lst = dict(REL[r]).get(st)
        qs = ['is there {w} in {x}', 'does {x} have {w}', 'where is {w} in {x}', 'can I find {w} in {x}',
              'do they have {w} in {x}']              # test only
        q = pick_q(qs, rng, test).format(w=what, x=x)
        if lst and len(lst) <= 80:
            a = rng.choice(["I don't know the {m} in {x}. In {st}, you can visit {l}.",
                            "I don't know if there is {w} in {x}. {x} is in {st}, and {st} has {l}."])
        else:
            a = rng.choice(["I don't know if there is {w} in {x}.", "I don't know the {m} in {x}."])
        a = a.format(m=many, w=what, x=x, st=st, l=lst)
    a += excuse(rng)
    if test:
        ISTHERE_PLACE[a] = x
    return q, a, 'isthere'


_FOOD_STORES = [e['name'] for e in STORES if
                e['kind'] in ('supermarket', 'grocery store', 'discount store', 'warehouse club', 'drugstore')]

# ---------------------------------------------------------------- religious figures
# "who is Jesus" has one short answer (relation faith); further facts are "I don't know" and left to
# bigger models; belief and opinion get a plain statement everyone can accept
FAITH_Q = ['tell me about {s}', 'tell me more about {s}', 'do you know {s}', 'what do you know about {s}',
           'what did {s} teach', 'what did {s} do', 'when was {s} born', 'where is {s}', 'where did {s} live',
           'what did {s} say', 'why is {s} important', 'tell me a story about {s}', 'what is the story of {s}',
           'who followed {s}', 'what are the teachings of {s}', 'where was {s} born']
# belief and opinion get a plain statement everyone can accept
FAITH_BELIEF = [('do you believe in {s}', 'many'), ('should I believe in {s}', 'many'), ('is {s} real', 'many'),
                ('was {s} real', 'many'), ('did {s} exist', 'many'), ('what do you think of {s}', 'important'),
                ('do you like {s}', 'important'), ('is {s} good', 'important'), ('why do people love {s}', 'important'),
                ('is {s} God', 'differ'), ('is {s} the true one', 'differ'), ('which religion is right', 'differ'),
                ('do you pray to {s}', 'pray'), ('can you pray for me', 'pray')]
_FAITH_SAY = {'many': ['Many people believe in {s}.', 'Many people believe in {s}, and some do not.'],
              'important': ['{S} is important to many people.', '{S} is very important to many people.'],
              'differ': ['People believe different things.', 'People have different beliefs.'],
              'pray': ["I'm a little language model. I don't pray.", "I don't pray. I'm just a little language model."]}
_FAITH_DONT = ["I don't know much about {s}.", "I don't know more about {s}.", 'I only know a little about {s}.',
               "I don't know that."]


def g_faith(rng, test):
    names = [s for s in sorted(FAITH) if _held(s) == test] or sorted(FAITH)
    s = rng.choice(names)
    if rng.random() < 0.3:
        qs = [q for q, _ in FAITH_BELIEF]
        q = pick_q(qs, rng, test)
        say = dict(FAITH_BELIEF)[q]
        if say == 'important' or (say == 'many' and not re.search(r'god|creator|God', FAITH[s])):
            say = 'important' if say == 'many' else say          # people follow a prophet, they believe in a god
        q, a = q.format(s=s), rng.choice(_FAITH_SAY[say]).format(s=s, S=cap(s))
    else:
        q = pick_q(FAITH_Q, rng, test).format(s=s)
        a = rng.choice(_FAITH_DONT).format(s=s) + excuse(rng, always=True)
        if q.startswith('do you know') and rng.random() < 0.5:
            a = 'I only know that %s is %s.%s' % (s, FAITH[s], excuse(rng, always=True))
    return q, a[0].upper() + a[1:], 'faith'


# ---------------------------------------------------------------- people and characters it knows
# "Do you know any person / character?" names one; a statement about someone it knows is
# confirmed or corrected; a statement about someone it does not know is thanked for. Little
# keeps nothing between questions, so it does not say it will remember.
_PEOPLE = [(s, short(a), 'was') for s, a in REL.get('who_was', [])] + [(s, short(a), 'is') for s, a in REL.get('who_is', [])]
_CHARS = [(s, a, 'is') for s, a in REL.get('character', [])]
_CHARS_HAND = [(s, a, 'is') for s, a in HAND.get('character', []) if not a.startswith(s.split()[0])]
_KNOW = {'person': (['person', 'human', 'famous person', 'real person', 'famous human'], _PEOPLE),
         'character': (['character', 'story character', 'famous character', 'fictional character', 'cartoon character'], None)}


def _who(rng, test, kind):
    if kind == 'person':
        pool = _PEOPLE
    else:
        pool = _CHARS_HAND if rng.random() < 0.6 else _CHARS
    held = [x for x in pool if _held(x[0]) == test]
    return rng.choice(held or pool)


# ---------------------------------------------------------------- music and sport
# "Do you like the Beatles?", "Do you know any band?", "Do you like the Bulls?", "What do you think
# about Michael Jordan?" (user 2026-11-28: it said "I don't know anything about The Beatles" and "I
# don't know Michael Jordan"): "do you like X" was trained only with unknown names. Little likes the
# singers, bands, players and teams it knows (a playful answer, as a person would give) and names
# one when asked; the Beatles, Michael Jordan and the Bulls come up first more often. A person counts
# when the first job named is music (or sport): "singer and actor" yes, "actor and musician" no.
_SINGS = re.compile(r'\b(singer|rapper|songwriter|vocalist)\b', re.I)
_PLAYS = re.compile(r'\b(musician|guitarist|drummer|trumpeter|band)\b', re.I)
_SPORT = re.compile(r'\b(basketball|baseball|football|footballer|soccer|hockey|golfer|boxer|tennis|swimmer|sprinter|'
                    r'runner|gymnast|athletics|quarterback|shortstop|baseman|fielder|running back|wrestler|NASCAR|'
                    r'skater|cyclist|athlete)\b', re.I)
_OTHER = r'actor|actress|philosopher|writer|poet|novelist|politician|painter|scientist|physicist|director|producer|' \
         r'comedian|presenter|model|dancer|youtuber|businessman|businesswoman|personality|organist|theologian|' \
         r'mathematician|astronomer|physician'
_NOT_MUSIC = re.compile(r'\b(%s|athlete|wrestler)\b' % _OTHER, re.I)
_NOT_SPORT = re.compile(r'\b(%s|singer|musician|rapper)\b' % _OTHER, re.I)


def _first(rx, other, d):
    m, o = rx.search(d), other.search(d)
    return m is not None and (o is None or m.start() < o.start())


_SINGERS = [x for x in _PEOPLE if _first(_SINGS, _NOT_MUSIC, x[1])]
_MUSICIANS = _SINGERS + [x for x in _PEOPLE if _first(_PLAYS, _NOT_MUSIC, x[1]) and x not in _SINGERS]
_COMPOSERS = [x for x in _PEOPLE if _first(re.compile(r'\bcomposer\b'), _NOT_MUSIC, x[1]) and x not in _SINGERS]
_ATHLETES = [x for x in _PEOPLE if _first(_SPORT, _NOT_SPORT, x[1])]
_BANDS = [(s, a, None) for s, a in HAND.get('band', [])]
_TEAMS = [('the ' + s, a, None) for s, a in HAND.get('team', [])]
_FAN = {  # kind: (weight, words for "do you know any ...", pool, first choice, music or sport)
    'band': (4, ['band', 'music band', 'famous band', 'old band', 'music group'], _BANDS, 'The Beatles', 'music'),
    'singer': (3, ['singer', 'famous singer', 'great singer'], _SINGERS, 'famous', 'music'),
    'musician': (1, ['musician', 'famous musician'], _MUSICIANS, None, 'music'),
    'composer': (1, ['composer', 'famous composer', 'classical composer'], _COMPOSERS, None, 'music'),
    'athlete': (3, ['athlete', 'sports star', 'famous athlete', 'sports player', 'famous player'], _ATHLETES,
                'Michael Jordan', 'sport'),
    'team': (3, ['sports team', 'team', 'famous team', 'ball team'], _TEAMS, 'the Chicago Bulls', 'sport')}
_LIKE_Q = {'music': ['do you like {n}', 'do you listen to {n}', 'are you a fan of {n}', 'what do you think of {n}',
                     'do you like the music of {n}', 'do you like the songs of {n}', 'have you heard of {n}',
                     'what do you think about {n}', 'is {n} good', 'do you enjoy {n}', 'do you love {n}'],
           'sport': ['do you like {n}', 'are you a fan of {n}', 'what do you think of {n}', 'do you watch {n}',
                     'do you cheer for {n}', 'have you heard of {n}', 'what do you think about {n}', 'is {n} good',
                     'do you root for {n}', 'do you love {n}']}
_CANT = {'music': "I can't hear music, but I know {N}. {A}", 'sport': "I can't watch games, but I know {N}. {A}"}
# a little colour (user 2026-11-28: "weave the knowledge into more colorful language"): a song the
# singer or band sang, a cheer with the team's short name, a word about the player; short, as always
_TEAM_SHORT = {}
for _s, _a in HAND.get('team', []):
    if len(_s.split()) <= 2 and not _s.startswith(('Chicago', 'Boston', 'New', 'Los', 'Green', 'San', 'Dallas',
                                                      'Pittsburgh', 'Detroit', 'Harlem')):
        _TEAM_SHORT.setdefault(_a, _s)
_SONG_SAY = ['I love {x}!', '{x} is a great song!', 'Have you heard {x}?', 'My favorite is {x}.']
_PLAYER_SAY = ['What a player!', 'A real legend!', 'So good to watch!']
_MUSIC_SAY = ['Great songs!', 'What a voice!', 'A real classic!']


def _colour(rng, n, d, k):
    if k in ('band', 'singer', 'musician') and BY['sang'].get(n):
        return rng.choice(_SONG_SAY).format(x=rng.choice(BY['sang'][n]))
    if k == 'team' and d in _TEAM_SHORT:
        return 'Go %s!' % _TEAM_SHORT[d]
    return rng.choice(_PLAYER_SAY if k == 'athlete' else _MUSIC_SAY)
_GREAT = {'music': 'Great music! {A}', 'sport': 'A great one! {A}'}
FAN_NAMES = sorted(set(x[0].lower().replace('the ', '') for k in _FAN for x in _FAN[k][2]))


# the singers people ask about most get a quarter of the singer questions (since v12; v11: "Do you
# like Cher?" -> "Yes, it is fun."), as the Beatles get a quarter of the band ones
_FAMOUS = [n for n in ['Cher', 'Madonna', 'Elvis Presley', 'Michael Jackson', 'Taylor Swift', 'Frank Sinatra',
                       'Whitney Houston', 'Elton John', 'Dolly Parton', 'Bob Dylan', 'Adele', 'Celine Dion', 'Mariah Carey',
                       'Johnny Cash', 'Bruce Springsteen', 'Stevie Wonder', 'Freddie Mercury', 'Tina Turner',
                       'Britney Spears', 'Bing Crosby', 'Ray Charles', 'Louis Armstrong']
           if not _held(n) and any(x[0] == n for x in _SINGERS)]


def _fan_pick(rng, test, pool, first):
    if first == 'famous' and rng.random() < 0.25 and not test:
        n = rng.choice(_FAMOUS)
        return next(x for x in pool if x[0] == n)
    if first and first != 'famous' and rng.random() < 0.25:
        return next(x for x in pool if x[0] == first)
    held = [x for x in pool if _held(x[0]) == test]
    return rng.choice(held or pool)


def _asked(n, rng):
    return 'the ' + n[4:] if n.startswith('The ') and rng.random() < 0.7 else n


def g_fan(rng, test):
    k = rng.choices(list(_FAN), weights=[_FAN[x][0] for x in _FAN])[0]
    _, words, pool, first, field = _FAN[k]
    n, d, be = _fan_pick(rng, test, pool, first)
    bare = cap(desc_art(d)) + '.'
    if rng.random() < 0.4 and k != 'composer':   # do you know any band?
        w = rng.choice(words)
        aw = ('an ' if w[0] in 'aeiou' else 'a ') + w
        qs = ['do you know any %s' % w, 'do you know %s' % aw, 'can you name %s' % aw, 'name %s' % aw,
              'tell me %s' % aw, 'who is %s you know' % aw, 'do you know a good %s' % w]
        q = pick_q(qs, rng, test)
        a = rng.choice(['{N}! {A}', 'Sure. {N}. {A}', 'How about {N}? {A}', 'I like {N}. {A}'] +
                       (['Yes! {N}. {A}', 'Yes, {N}. {A}'] if q.startswith('do you') else []))
    else:                                         # do you like the Beatles?
        q = pick_q(_LIKE_Q[field], rng, test)
        if q.startswith('what do you think'):
            a = rng.choice(['I like {N}! {A}', _GREAT[field]])
        elif q.startswith('is '):
            a = rng.choice(['Yes, I like {N}! {A}', 'I think so! {A}'])
        else:
            a = rng.choice(['Yes! {A}', 'Yes, I like {N}! {A}', 'Sure! {A}', _CANT[field]])
        q = q.format(n=_asked(n, rng))
    if rng.random() < 0.6:
        a += ' ' + _colour(rng, n, d, k)
    # the name once: "Cher! An American singer." ("Cher! Cher is ..." taught v10 to loop "Cher! Cher!")
    about = bare if be is None or '{N}' in a else '%s %s %s.' % (n, be, desc_art(d))
    a = a.replace('{N}', n).replace('{A}', about).replace('!.', '!').replace('..', '.').replace('!!', '!')
    end = ['.', ''] if q.startswith(('name', 'tell')) else ['?', '', '?']
    return cap(q) + rng.choice(end), a[0].upper() + a[1:], 'fan'


def fan_ok(q, gen):
    """a liked singer, band, player or team is liked, not unknown; asked to name one, it names one it knows"""
    g = gen.lower()
    if q.lower().startswith(('do you know a', 'can you name', 'name a', 'tell me a', 'who is a')) and \
            not q.lower().startswith(('do you know about', 'do you know anything')):
        return any(n in g for n in FAN_NAMES)
    if any(x in g for x in ("don't know", 'never heard', 'do not know')):
        return False
    # the name asked about, if the answer says it, spelled right: v9 liked "The Beautiful" for the
    # Beatles. A word that starts like one of the name's (3 letters) must be that word.
    ql = q.lower()
    asked = max((n for n in FAN_NAMES if re.search(r'\b%s\b' % re.escape(n), ql)), key=len, default=None)
    for w in re.findall(r"[a-z]{4,}", asked or ''):
        if any(x[:3] == w[:3] and x not in (w, w + 's', w + "'s") for x in re.findall(r"[a-z']+", g)):
            return False
    return True


def g_know(rng, test):
    w = rng.random()
    kind = rng.choice(['person', 'character', 'character'])
    if w < 0.5:                                   # do you know any character?
        k = rng.choice(_KNOW[kind][0])
        if k == 'cartoon character':
            k = 'character'
        n, d, be = _who(rng, test, kind)
        qs = ['do you know any %s' % k, 'do you know a %s' % k, 'can you name a %s' % k, 'name a %s' % k,
              'tell me about a %s' % k, 'who is a %s you know' % k, 'do you know a famous %s' % k]
        q = pick_q(qs, rng, test)
        ans = ['{N}, {d}.', 'Sure. {N}, {d}.', 'How about {N}? {N} {be} {d}.']
        if q.startswith('do you know'):
            ans += ['Yes, {N}, {d}.', 'Yes. I know {N}, {d}.', 'Yes. {N} {be} {d}.']
        a = rng.choice(ans).format(N=n, d=desc_art(d), be=be)
        return q, a[0].upper() + a[1:], 'know'
    if w < 0.85:                                  # Alice is the girl who ... (true or not)
        n, d, be = _who(rng, test, kind)
        pool = _PEOPLE if kind == 'person' else _CHARS
        if rng.random() < 0.5:
            q = '%s %s %s' % (n, be, desc_art(d))
            a = rng.choice(["Yes, that's right.", 'Yes, I know.', "That's right! {N} {be} {d}."])
        else:
            other = rng.choice([x for x in pool if x[0] != n and x[1] != d])[1]
            q = '%s %s %s' % (n, be, desc_art(other))
            a = rng.choice(['No, {N} {be} {d}.', "I don't think so. {N} {be} {d}."])
        a = a.format(N=n, d=desc_art(d), be=be)
    else:                                         # someone it does not know
        who = rng.choice(NAMES_T[test].get('person') or ['Kellora Brant'])
        about = rng.choice(['my friend', 'my teacher', 'my neighbor', 'a character in my favorite book',
                            'a famous singer', 'my cousin', 'a girl in my class', desc_art(rng.choice(_CHARS)[1])])
        q = '%s is %s' % (who, about)
        a = rng.choice(["Thank you for telling me! I didn't know {N}.", "Oh, I didn't know {N}.",
                        "I didn't know {N}. Thanks for telling me."]).format(N=who)
    q = (cap(q) + rng.choice(['.', '.', '', '!'])).replace('..', '.')
    a = a.replace('..', '.')
    return q, a[0].upper() + a[1:], 'know'


# reverse: what did X write / invent / direct / paint
BY = collections.defaultdict(lambda: collections.defaultdict(list))
for _r in ('wrote', 'invented', 'directed', 'painted', 'discovered', 'sang'):
    for _s, _a in REL.get(_r, []):
        if ' and ' not in _a:
            BY[_r][_a].append(_s)
# what is in each of the user's towns (places.py), by the town's name alone
for _p, _t, _st in places.read():
    if _p:
        _x = places.CHAINS.get(_p)
        _x = ('an ' if _x[0].lower() in 'aeiou' else 'a ') + _x if _x else re.sub(r'^The ', 'the ', _p)
        _x = places.COMPANIES.get(_p, _x)
        if _x not in BY['place_town'][_t]:
            BY['place_town'][_t].append(_x)
REV_W = {'place_town': 0.2}     # a few towns: far fewer questions than the authors and inventors get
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
    'sang': (['what songs did {p} sing', 'name a song by {p}', 'what is a famous song by {p}', 'which songs did {p} sing',
              'what are some songs by {p}', 'what is a good song by {p}'], ['{P} sang {x}.', '{X}.']),
    'place_town': (['what is in {p}', 'what is there in {p}', 'name a place in {p}', 'what can I visit in {p}',
                    'what is there to see in {p}'], ['There is {x} in {p}.', 'In {p}, there is {x}.', '{X}.']),
}


def g_modern_rev(rng, test):
    r = rng.choices(list(REV_T), weights=[REV_W.get(x, 1) for x in REV_T])[0]
    p = rng.choice(sorted(BY[r]))
    things = BY[r][p][:]
    rng.shuffle(things)
    things = things[:3]
    if r in ('invented', 'discovered'):
        things = [the(x) + x for x in things]
    x = questions.list_and(things)
    qs, ans = REV_T[r]
    q = pick_q(qs, rng, test).format(p=typed(p, rng))
    a = rng.choice(ans).format(p=p, P=cap(p), x=x, X=cap(x)).replace('..', '.').replace('!.', '!')
    return q, a, 'modern'


# reverse of "who is X": "Who is Harry Potter's clever friend at Hogwarts?" -> "Hermione Granger."
# Hand descriptions only: they were written to name one character or person. Wikidata's are
# unique only by accident ("a character in Asterix"), and "an American poet" is three people.
def _who_rev():
    out, seen = [], collections.Counter()
    rows = [(s, d, 'is', 'character') for s, d in HAND.get('character', [])]
    rows += [(s, d, 'was', 'person') for s, d in HAND.get('who_was', []) if d.startswith('the ')]
    rows += [(s, d, 'is', 'person') for s, d in HAND.get('who_is', []) if d.startswith('the ')]
    for s, d, be, k in rows:
        seen[d] += 1
    out = [x for x in rows if seen[x[1]] == 1]
    first = {}                                    # faith: several spellings, the first one answers
    for s, d in HAND.get('faith', []):
        if d.startswith('the ') and ' word ' not in d:
            first.setdefault(d, s)
    out += [(s, d, 'is', 'faith') for d, s in first.items() if seen[d] == 0]
    return out


WHO_REV = _who_rev()


def g_who_rev(rng, test):
    n, d, be, k = rng.choice(WHO_REV)
    dq = desc_art(d)
    if dq.startswith(('a ', 'an ')) and rng.random() < 0.5:
        dq = 'the ' + dq.split(' ', 1)[1]          # who is the friendly bear who loves honey
    qs = ['who %s {d}' % be, 'what is the name of {d}', 'do you know {d}', 'who %s {d} called' % be, 'name {d}']
    if k == 'character':
        qs.insert(0, 'which character is {d}')
    qs.append('tell me who {d} %s' % be)           # test only
    q = pick_q(qs, rng, test)
    if q.startswith('tell me who') and dq.startswith(('a ', 'an ')):
        dq = 'the ' + dq.split(' ', 1)[1]          # not "tell me who a big red dog is"
    q = q.format(d=dq)
    ans = ['{N}.', '{N}.', "That's {N}.", '{N} {be} {d}.']
    if q.startswith('do you know'):
        ans = ['Yes, {N}.', 'Yes, that is {N}.', 'Yes. {N} {be} {d}.']
    a = rng.choice(ans).format(N=n, be=be, d=desc_art(d))
    return q, a[0].upper() + a[1:], 'who_rev'


# ---------------------------------------------------------------- greetings and good manners
# Little does little more than chat, so it must be polite, in the register it is spoken to:
# greet back, answer "how are you", meet people by name, say goodbye, take thanks and
# apologies, return holiday wishes, and know greetings in other languages. Until v8 these were
# a few lines of facts/talk.txt, 38 samples in 300,000, and book talk answered "Hello!" with
# whatever the next character said ("Where is your forehead?"): at creativity 5, v7 greeted back
# in 6 of 40 tries. Book pairs that start with such a formula are left out of g_talk now
# (SOCIAL_RX). The last wording of every list, one first name and surname in ten, and four of
# the 24 foreign greetings (taught only as "what does hola mean?") are kept for testing.
def _last(xs, rng, test):
    """like pick_q, for lists of one too"""
    return xs[-1] if test or len(xs) == 1 else rng.choice(xs[:-1])


_HI = [  # wordings, Little's greeting back, formal, weight
    (['hello', 'helloo', 'hello hello', 'hullo'], 'Hello', 0, 10),
    (['hi', 'hii', 'hi hi', 'hiya'], 'Hi', 0, 10),
    (['hey', 'heyy', 'hey hey', 'heya'], 'Hey', 0, 6),
    (['hi there', 'hello there', 'hey there', 'well hello there', 'why hello there'], 'Hi there', 0, 4),
    (['howdy', 'howdy partner', 'howdy there'], 'Howdy', 0, 1.5),
    (['yo', 'yo yo', 'yo there'], 'Hey', 0, 1),
    (["g'day", "g'day mate", 'gday'], "G'day", 0, 0.5),
    (['ahoy', 'ahoy matey', 'ahoy there'], 'Ahoy', 0, 0.5),
    (['good morning', 'morning', 'good morning to you', 'top of the morning', 'a very good morning'], 'Good morning', 1, 4),
    (['good afternoon', 'afternoon', 'good afternoon to you'], 'Good afternoon', 1, 3),
    (['good evening', 'evening', 'good evening to you'], 'Good evening', 1, 3),
    (['good day', 'good day to you', 'a good day to you'], 'Good day', 1, 1),
    (['greetings', 'salutations', 'greetings to you', 'greetings and salutations'], 'Greetings', 1, 1.5),
]
_TO = [('', ''), (' little', ''), (', little', ''), (' friend', ', friend'), (' my friend', ', my friend'),
       (' buddy', ', buddy'), (' pal', ''), (' mate', ''), (' computer', ''), (' little computer', ''),
       (' everyone', ''), (' sir', ''), (' little ai', '')]
_TO_W = [30, 6, 3, 1.5, 0.7, 0.7, 0.4, 0.3, 0.8, 0.4, 0.4, 0.5, 0.3]
_HI_END = ['', '', '', ' What would you like to know?', ' Ask me something.', ' Ask me anything!', ' What can I do for you?',
           ' Nice to see you!', " What's on your mind?", ' How are you?']
_HI_END_FORMAL = ['', '', ' How may I help you?', ' What would you like to know?', ' How can I help?', ' It is nice to see you.']
_HOW = [  # wordings, replies, formal; Little may ask back
    (['how are you', 'how are you doing', 'how are you today', 'how have you been', 'how are you feeling', 'are you well',
      'how do you feel', 'are you doing well', 'how are you doing today'],
     ["I'm fine, thanks!", "I'm good, thanks for asking!", "I'm well, thank you!", 'Very well, thanks!', 'Running smoothly, thanks!'], 0),
    (["how's it going", 'how is it going', 'how are things', 'how ya doing', 'how you doing', "how's life", 'how is everything',
      "how's everything", 'how goes it'],
     ['Pretty good, thanks!', 'Going well, thanks!', 'All good here!', 'Good, thanks for asking!'], 0),
    (["what's up", 'whats up', 'wassup', 'sup', "what's new", "what's happening", 'what are you up to', "what's going on",
      'what have you been up to'],
     ['Not much! Just waiting for questions.', 'Nothing much, just humming along in this computer.', 'Not much here!',
      'Just sitting here, ready for questions!'], 0),
    (['how are you this morning', 'how are you this evening', 'i hope you are well', 'i trust you are well', 'how are you keeping',
      'i hope you are doing well', 'are you keeping well'],
     ['I am very well, thank you.', 'Very well, thank you for asking.', 'I am well, thank you.'], 1),
    (["how's your day", 'how is your day going', "how's your day been", 'how was your day', 'having a good day'],
     ['Quiet and nice, thanks!', 'Very good, thank you!', 'Nice and calm in here, thanks!'], 0),
]
_HOW_DO = (['how do you do', 'how do you do, little', 'how do you do, sir'],
           ['How do you do? Pleased to meet you.', 'How do you do! It is a pleasure to meet you.'])
_HOW_FORMAL_A = ['I am very well, thank you.', "I'm well, thank you.", 'Very well, thank you.']
_ASK_BACK = [' How are you?', ' And you?', ' How about you?', ' How are you doing?', ' And how are you?']
_ASK_BACK_FORMAL = [' And how are you?', ' I hope you are well too.', ' And you?']
_AFTER = ['', '', ' What would you like to know?', ' Ask me something.']
_FIRST = ['Tom', 'Mike', 'Jenny', 'Sarah', 'David', 'Lisa', 'Chris', 'Amy', 'John', 'Mary', 'Steve', 'Karen', 'Paul', 'Laura',
          'Mark', 'Emily', 'Dan', 'Kate', 'Joe', 'Anna', 'Matt', 'Rachel', 'Ben', 'Megan', 'Sam', 'Jessica', 'Nick', 'Ashley',
          'Kevin', 'Nicole', 'Brian', 'Heather', 'Eric', 'Amanda', 'Jason', 'Melissa', 'Josh', 'Stephanie', 'Ryan', 'Rebecca',
          'Adam', 'Michelle', 'Peter', 'Susan', 'Greg', 'Linda', 'Tim', 'Julie', 'Andy', 'Wendy', 'Jeff', 'Tina', 'Scott', 'Kim',
          'Gary', 'Carol', 'Bill', 'Donna', 'Frank', 'Diane', 'Ted', 'Ruth', 'Ray', 'Helen', 'Carlos', 'Maria', 'Jose', 'Rosa',
          'Wei', 'Mei', 'Raj', 'Priya', 'Omar', 'Fatima', 'Ivan', 'Olga', 'Kenji', 'Yuki', 'Ahmed', 'Leila', 'Luca', 'Sofia',
          'Hans', 'Ingrid', 'Pierre', 'Claire', 'Sean', 'Siobhan', 'Kwame', 'Amara', 'Dmitri', 'Anya', 'Mateo', 'Lucia']
_SURNAME = ['Smith', 'Johnson', 'Brown', 'Jones', 'Miller', 'Davis', 'Wilson', 'Moore', 'Taylor', 'Anderson', 'Thomas',
            'Jackson', 'White', 'Harris', 'Martin', 'Thompson', 'Garcia', 'Clark', 'Lewis', 'Lee', 'Walker', 'Hall', 'Allen',
            'Young', 'King', 'Wright', 'Lopez', 'Hill', 'Scott', 'Green', 'Baker', 'Adams', 'Nelson', 'Carter', 'Mitchell',
            'Roberts', 'Turner', 'Phillips', 'Campbell', 'Parker', 'Evans', 'Edwards', 'Collins', 'Stewart', 'Morris', 'Chen',
            'Nguyen', 'Patel', 'Kim', 'Murphy', 'Cook', 'Rogers', 'Reed', 'Bell', 'Cooper', 'Ward', 'Fisher', 'Hughes']
_TITLE = ['Mr.', 'Mrs.', 'Ms.', 'Dr.', 'Miss', 'Professor']
_FIRST_T = {t: [n for n in _FIRST if _held(n) == t] for t in (False, True)}
_SURNAME_T = {t: [n for n in _SURNAME if _held(n) == t] for t in (False, True)}
_ME = ["i'm {n}", 'i am {n}', 'my name is {n}', "my name's {n}", 'this is {n}', '{n} here', 'call me {n}', "the name's {n}",
       "it's {n}", 'you can call me {n}']
_ME_FORMAL = ['my name is {n}', 'i am {n}', 'allow me to introduce myself, i am {n}', 'let me introduce myself, my name is {n}',
              'may i introduce myself? i am {n}']
# The name itself is the program's (little_hear in little.c, user 2026-11-28): it keeps a very common
# first name it is sure of and shows it for {name} ("friend" if none); "what is my name?" is
# {yourname}, which says the name or that Little does not know it. So the network never copies a
# name from the question ("I'm sick" -> "Hello, sick!"), and only now and then greets with {name}.
_ME_A = ['Nice to meet you, {name}!', 'Hi, {name}! Nice to meet you.', "Hello, {name}! I'm Little."]
_ME_A_PLAIN = ['Nice to meet you!', "Nice to meet you! I'm Little.", 'Hi! Nice to meet you. What would you like to know?',
               "Hello! I'm Little."]
_ME_A_FORMAL = ['Pleased to meet you.', 'It is a pleasure to meet you.', 'How do you do? I am Little.',
                'Pleased to meet you. How may I help you?']


def _met(rng, formal):
    return rng.choice(_ME_A_FORMAL if formal else _ME_A if rng.random() < 0.4 else _ME_A_PLAIN)
_ME_REST = ['Nice to meet you.', "I'm Little.", 'What would you like to know?', "Nice to meet you. I'm Little."]
_ME_REST_FORMAL = ['It is a pleasure to meet you.', 'Pleased to meet you.', 'How may I help you?']
_NICE = [(['nice to meet you', 'nice meeting you', 'good to meet you', 'glad to meet you', "it's nice to meet you",
           'great to meet you'],
          ['Nice to meet you too!', 'Nice to meet you too! What would you like to know?', 'Likewise!', 'The same to you!']),
         (['pleased to meet you', 'it is a pleasure to meet you', 'a pleasure to meet you', 'delighted to meet you',
           "it's an honor to meet you"],
          ['Pleased to meet you too.', 'The pleasure is mine.', 'It is a pleasure to meet you too.'])]
_ASK = [(['can i ask you something', 'can i ask you a question', 'i have a question', 'i have a question for you', 'can you help me',
          'could you help me', 'i need some help', 'quick question', 'got a minute', 'can i ask you a few things'],
         ['Of course! Go ahead.', 'Sure, ask away!', "Sure! What's your question?", 'Yes, of course. What would you like to know?']),
        (['may i ask you a question', 'may i ask you something', 'would you mind answering a question',
          'could i trouble you with a question', 'would you be so kind as to help me', 'might i ask you something'],
         ['Certainly. What would you like to know?', 'Of course. Please go ahead.', 'Certainly, please ask.'])]
_THERE = (['are you there', 'anyone there', 'is anybody there', 'hello, are you there', 'are you awake', 'you there', 'is anyone home',
           'is this thing on', 'are you on', 'wake up', 'are you listening'],
          ["I'm here! What would you like to know?", "Yes, I'm here!", "I'm here and ready!", 'Wide awake! Ask me something.'])
_AGAIN = (['hello again', 'hi again', "i'm back", 'i am back', "it's me again", 'back again', 'long time no see',
           'nice to see you again', 'good to see you', 'nice to see you', 'good to see you again', 'we meet again'],
          ['Welcome back!', 'Nice to see you again!', 'Welcome back! What would you like to know?', 'Good to see you too!'])
_REMEMBER = (['do you remember me', 'remember me', 'have we met before', 'do you remember me from before'],
             ["I don't remember earlier chats, but it's nice to see you!", "I forget everything when I'm switched off, but hello!"])
_BYE = [  # wordings, replies, weight
    (['bye', 'bye bye', 'bye-bye', 'bye now', 'see you', 'see ya', 'see you later', 'see you soon', 'later', 'catch you later',
      'talk to you later', 'ttyl', 'cya', 'peace out', 'gotta go', 'i gotta go', 'i have to go', "i'm off", 'time to go',
      "that's all for now", 'i have to go now'],
     ['Bye! Come back soon.', 'See you later!', 'Bye! It was nice talking with you.', 'See you!', 'Bye for now!', 'Take care!'], 6),
    (['goodbye', 'good-bye', 'farewell', 'so long', 'until next time', 'i must be going', 'i must go now', 'cheerio', 'adieu',
      'i will be going now'],
     ['Goodbye! Come back any time.', 'Goodbye, and thank you for the chat.', 'Farewell! It was a pleasure.', 'Goodbye! Take care.'], 3),
    (['good night', 'goodnight', 'night', 'night night', 'nighty night', 'nite', 'sleep well', 'sweet dreams', "i'm going to bed",
      'time for bed', 'i am going to sleep now'],
     ['Good night! Sleep well.', 'Good night! Sweet dreams.', 'Sleep tight!', 'Good night!'], 3),
    (['have a nice day', 'have a good day', 'have a great day', 'have a good one', 'have a nice evening', 'have a good night',
      'have a great weekend', 'have a nice weekend', 'take care', 'take it easy', 'stay safe', 'enjoy your day', 'all the best',
      'be well'],
     ['Thank you, you too!', 'Thanks! You too.', 'You too! Come back soon.', 'Thank you, the same to you!'], 3),
    (['it was nice talking to you', 'nice talking to you', 'nice chatting with you', 'thanks for the chat', 'thanks for chatting',
      'i enjoyed our talk', 'this was fun', 'it was a pleasure talking to you', 'good talking to you'],
     ['It was nice talking to you too!', 'I enjoyed it too! Come back soon.', 'Thank you! The pleasure was mine.',
      'Same here! Come back any time.'], 2),
]
_BYE_PRE = ['', '', '', 'ok ', 'okay ', 'alright ', 'well, ', 'ok, ', 'right, ']
_THANKS = [
    (['thanks', 'thank you', 'thanks a lot', 'thanks so much', 'thank you so much', 'thanks a bunch', 'thanks a million', 'cheers',
      'thx', 'thanx', 'ty', 'thank u', 'many thanks', 'big thanks', 'tysm'],
     ["You're welcome!", 'Any time!', 'No problem!', 'Glad I could help.', 'You bet!', 'Happy to help!'], 6),
    (['thank you very much', 'thank you kindly', 'much appreciated', 'i appreciate it', 'i really appreciate it',
      'i am very grateful', 'i thank you', 'thank you, that is very kind', 'i am most grateful'],
     ['You are very welcome.', 'It was my pleasure.', 'You are most welcome.', 'My pleasure.'], 3),
    (['thanks for your help', 'thank you for your help', 'thanks for the help', 'thanks for the answer', 'thank you for answering',
      'thanks for helping me', 'that was helpful', 'that helps', 'that helped a lot', 'you were very helpful',
      'great answer, thanks', 'perfect, thanks', 'cool, thanks', 'ok thanks', 'okay, thank you', 'awesome, thank you',
      'good to know, thanks', 'that was useful'],
     ["You're welcome!", 'Glad I could help.', 'Any time!', 'Happy to help!', 'My pleasure!'], 4),
]
_SORRY = [
    (['sorry', "i'm sorry", 'so sorry', 'sorry about that', 'my bad', 'oops', 'oops, sorry', 'whoops', 'my mistake', 'sorry for that',
      'sorry, my mistake', 'sorry for the typo', 'sorry, i made a typo', 'sorry, wrong question', "sorry, i didn't mean that",
      'sorry for being rude', 'oopsie'],
     ["That's all right!", 'No problem at all.', 'No worries!', "Don't worry about it.", "It's okay!"], 5),
    (['i apologize', 'my apologies', 'please forgive me', 'i do apologize', 'i must apologize', 'please accept my apologies'],
     ['No apology needed.', "That's quite all right.", 'No need to apologize.', 'Not at all, it is quite all right.'], 2),
    (['excuse me', 'pardon me', 'excuse me, little', 'um, excuse me'],
     ['Yes? What would you like to know?', 'Yes? How can I help?', 'Yes, what is it?'], 1.5),
]
_FEEL = [  # how the user is: wordings, replies, weight
    (["i'm fine", "i'm good", "i'm fine, thanks", "i'm great", "i'm well", 'very well, thank you', 'not bad', 'pretty good',
      'good, thanks', 'fine, thanks', 'doing well', "i'm ok", "i'm okay", 'all good', 'never better', "can't complain", 'good',
      'great', "i'm doing great"],
     ['Glad to hear it!', "That's good to hear!", 'Great! What would you like to know?', 'Good! Ask me anything.',
      'Glad to hear that!'], 6),
    (["i'm tired", 'i am tired', "i'm so tired", "i'm sleepy", "i didn't sleep well"],
     ['Sorry to hear that. Maybe a rest would help.', 'Oh no! I hope you get some rest soon.'], 1),
    (["i'm sad", "i'm feeling down", "i'm having a bad day", 'not so good', 'not great', 'i feel bad', "i'm unhappy",
      'i had a bad day'],
     ["I'm sorry to hear that. I hope your day gets better.", "Oh, I'm sorry. I hope things get better soon.",
      "Sorry to hear that. I'm here if you want to talk."], 1.5),
    (["i'm sick", "i'm not feeling well", 'i have a cold', "i'm ill", 'i have the flu', "i don't feel well"],
     ['Sorry to hear that. I hope you feel better soon!', 'Oh no! Get well soon.', 'I hope you feel better soon. Rest and drink water.'], 1),
    (["i'm bored", 'i am bored', "i'm so bored", 'nothing to do', "i'm a bit bored"],
     ['Let me help! Ask me for a joke or a riddle.', "Let's fix that! Ask me for a story or a joke."], 1),
    (["i'm happy", "i'm excited", "i'm in a good mood", 'i feel great', 'i had a great day'],
     ["That's wonderful!", "Great! I'm happy for you.", 'That is great to hear!'], 1),
    (['meh', 'so-so', 'could be better', 'not too bad', 'okay i guess'],
     ['I hope it gets better! Maybe I can help with a question.', 'Hang in there! Ask me something fun.'], 1),
]
_WISH = [  # wordings, replies, a word every right reply has
    (['merry christmas', 'happy christmas', 'merry xmas'], ['Merry Christmas to you too!', 'Merry Christmas!'], 'christmas'),
    (['happy holidays', "season's greetings", 'happy holidays to you'], ['Happy holidays to you too!', 'Happy holidays!'], 'holiday'),
    (['happy new year', 'have a happy new year', 'happy new year little'], ['Happy New Year to you too!', 'Happy New Year!'], 'new year'),
    (['happy thanksgiving', 'happy turkey day'], ['Happy Thanksgiving to you too!', 'Happy Thanksgiving!'], 'thanksgiving'),
    (['happy easter', 'have a happy easter'], ['Happy Easter to you too!', 'Happy Easter!'], 'easter'),
    (['happy halloween', 'trick or treat'], ['Happy Halloween! Boo!', 'Happy Halloween to you too!'], 'halloween'),
    (["happy valentine's day", 'happy valentines day'], ["Happy Valentine's Day to you too!"], 'valentine'),
    (['happy hanukkah', 'happy chanukah'], ['Happy Hanukkah to you too!', 'Happy Hanukkah!'], 'hanukkah'),
    (['happy diwali', 'have a happy diwali'], ['Happy Diwali to you too!', 'Happy Diwali!'], 'diwali'),
    (['eid mubarak', 'happy eid'], ['Eid Mubarak to you too!', 'Happy Eid to you too!'], 'eid'),
    (['happy fourth of july', 'happy independence day', 'happy 4th of july'], ['Happy Fourth of July to you too!'], 'july'),
    (['happy friday', 'tgif'], ['Happy Friday to you too!', 'Happy Friday!'], 'friday'),
    (['happy birthday', 'happy birthday to you', 'happy birthday little'],
     ['Thank you, that is very kind!', 'Thank you! What a nice thing to say.'], 'thank'),
    (["it's my birthday", 'today is my birthday', 'it is my birthday today', 'i turned ten today'],
     ['Happy birthday! I hope you have a wonderful day.', 'Happy birthday to you!', 'Happy birthday! I hope it is a great one.'],
     'birthday'),
]
_FOREIGN = [('bonjour', 'Bonjour', 'French', 'hello'), ('salut', 'Salut', 'French', 'hi'), ('hola', 'Hola', 'Spanish', 'hello'),
            ('buenos dias', 'Buenos dias', 'Spanish', 'good morning'), ('buenas tardes', 'Buenas tardes', 'Spanish', 'good afternoon'),
            ('guten tag', 'Guten Tag', 'German', 'good day'), ('guten morgen', 'Guten Morgen', 'German', 'good morning'),
            ('hallo', 'Hallo', 'German', 'hello'), ('ciao', 'Ciao', 'Italian', 'hi'), ('buongiorno', 'Buongiorno', 'Italian', 'good morning'),
            ('konnichiwa', 'Konnichiwa', 'Japanese', 'hello'), ('ni hao', 'Ni hao', 'Chinese', 'hello'),
            ('aloha', 'Aloha', 'Hawaiian', 'hello'), ('namaste', 'Namaste', 'Hindi', 'hello'), ('shalom', 'Shalom', 'Hebrew', 'hello'),
            ('privet', 'Privet', 'Russian', 'hi'), ('ola', 'Ola', 'Portuguese', 'hello'), ('hej', 'Hej', 'Swedish', 'hi'),
            ('annyeong', 'Annyeong', 'Korean', 'hi'), ('jambo', 'Jambo', 'Swahili', 'hello'), ('merhaba', 'Merhaba', 'Turkish', 'hello'),
            ('salve', 'Salve', 'Latin', 'hello'), ('ahoj', 'Ahoj', 'Czech', 'hi'), ('hoi', 'Hoi', 'Dutch', 'hi')]
_FOREIGN_T = {t: [x for x in _FOREIGN if _held(x[0]) == t] for t in (False, True)}
_FOREIGN_A = ["{W}! That's {m} in {l}.", "{W}! That means {m} in {l}.", "{W}! That's {l} for {m}.",
              "{W}! I only speak English, but I know that's {m} in {l}."]
_MEAN_Q = ['what does {w} mean', 'what language is {w}', 'what is {w}', 'what does {w} mean in english', 'is {w} a greeting']
_MEAN_A = ['{W} means {m} in {l}.', "It's {l} for {m}.", '{W} is {l}. It means {m}.']
_SAY_Q = ['how do you say hello in {l}', 'how do people say hi in {l}', 'what is hello in {l}', 'say hello in {l}']
_SAY_A = ['{W}! That is hello in {l}.', 'In {l}, you say {W}.', '{W}!']
_SAY = {}
for _w in _FOREIGN:
    _SAY.setdefault(_w[2], _w)
_WORLD = (['hello world', 'hello, world'], ['Hello, world! Every first program says that.',
                                            'Hello, world! That is what a first program prints.'])
_MYNAME = ['what is my name', "what's my name", 'do you remember my name', 'who am i', 'do you know my name', 'say my name',
           'what is my name again', "what's my name again", 'do you know who i am', 'tell me my name', 'what was my name again',
           'what did i say my name was']
_MYNAME_A = ['{yourname}', '{yourname}', 'Let me see. {yourname}']     # the program says the name, or that it has none
GREET_INFO = {}       # (question, answer) -> (what kind of turn, a word the reply must say), for eval_set
_INTROS = set()       # the answers to introductions, which must not stand before "I don't know your name"


def _case(q, rng, keep=''):
    """lower, Capitalized or SHOUTED, as people type; a name (keep) keeps its capitals in
    lower case half of the time"""
    r = rng.random()
    q = q.lower() if r < 0.45 else q.upper() if r < 0.5 else cap(q)
    if keep and r < 0.45 and rng.random() < 0.5:
        q = re.sub(re.escape(keep.lower()), lambda m: keep, q)
    return q


def _gstyle(q, rng, test, end, keep=''):
    """end: '!' a greeting, '?' a question, '.' a statement; test questions end in it"""
    q = _case(q, rng, keep)
    if test:
        return q + end
    r = rng.random()
    if end == '!':
        e = '!' if r < 0.38 else '' if r < 0.68 else '.' if r < 0.83 else '!!' if r < 0.89 else '!!!' if r < 0.91 else \
            ' :)' if r < 0.95 else '...' if r < 0.97 else ' :-)'
    elif end == '?':
        e = '?' if r < 0.62 else '' if r < 0.9 else '??' if r < 0.94 else '!'
    else:
        e = '.' if r < 0.4 else '' if r < 0.8 else '!'
    return q + e


def _hi(rng, test, formal=None):
    """a greeting with whom it is to: (wording, Little's greeting back, formal)"""
    hs = [h for h in _HI if formal is None or h[2] == formal]
    forms, back, f, _ = rng.choices(hs, weights=[h[3] for h in hs])[0]
    to, back_to = rng.choices(_TO, weights=_TO_W)[0] if not test else ('', '')
    if back_to and rng.random() < 0.6:
        back += back_to
    return _last(forms, rng, test) + to, back, f


def _sep(rng):
    return rng.choice([', ', ', ', '! ', '. ', ' ', '... '])


def _how(rng, test, f):
    """'how are you' and Little's answer, in the register of the greeting before it (f)"""
    forms, ans, f2 = rng.choice([h for h in _HOW if not f or h[2] or h is _HOW[0]])
    a = rng.choice(_HOW_FORMAL_A if f and not f2 else ans)
    return _last(forms, rng, test), a, f or f2


def _intro(rng, test, formal):
    """a name, and the wording that gives it"""
    if formal:
        name = rng.choice(_TITLE) + ' ' + rng.choice(_SURNAME_T[test])
        return name, _last(_ME_FORMAL, rng, test).format(n=name)
    name = rng.choice(_FIRST_T[test])
    return name, _last(_ME, rng, test).format(n=name)


def g_greet(rng, test):
    r = rng.random()
    cat, need = 'greet', ''
    if r < 0.24:                                          # hello!
        g, back, f = _hi(rng, test)
        q, a = _gstyle(g, rng, test, '!'), back + '!' + rng.choice(_HI_END_FORMAL if f else _HI_END)
    elif r < 0.42:                                        # hi, how are you? / hello, I'm Tom
        g, back, f = _hi(rng, test)
        w = rng.random()
        if w < 0.45:
            h, ans, f = _how(rng, test, f)
            a = back + '! ' + ans + rng.choice((_ASK_BACK_FORMAL if f else _ASK_BACK) + _AFTER)
            q, cat = _gstyle(g + _sep(rng) + h, rng, test, '?'), 'how'
        elif w < 0.75:
            who, me = _intro(rng, test, f and rng.random() < 0.7)
            formal = ' ' in who
            a = back.split(',')[0] + ('. ' if formal else ', {name}! ' if rng.random() < 0.4 else '! ') + \
                rng.choice(_ME_REST_FORMAL if formal else _ME_REST)
            q, cat = _gstyle(g + _sep(rng) + me, rng, test, '.', who), 'intro'
            _INTROS.add(a)
        elif w < 0.88:
            forms, ans = _NICE[f]
            q, a, cat = _gstyle(g + _sep(rng) + _last(forms, rng, test), rng, test, '!'), back + '! ' + rng.choice(ans), 'nice'
        else:
            forms, ans = _ASK[f]
            q, a, cat = _gstyle(g + _sep(rng) + _last(forms, rng, test), rng, test, '?'), back + '! ' + rng.choice(ans), 'ask'
    elif r < 0.54:                                        # how are you? / my name is Tom / are you there?
        w = rng.random()
        if w < 0.36:
            forms, ans, f = rng.choice(_HOW)
            a = rng.choice(ans) + rng.choice((_ASK_BACK_FORMAL if f else _ASK_BACK) + _AFTER)
            q, cat = _gstyle(_last(forms, rng, test), rng, test, '?'), 'how'
        elif w < 0.4:
            q, a, cat = _gstyle(_last(_HOW_DO[0], rng, test), rng, test, '?'), rng.choice(_HOW_DO[1]), 'how'
        elif w < 0.62:
            who, q = _intro(rng, test, rng.random() < 0.3)
            a = _met(rng, ' ' in who)
            q, cat = _gstyle(q, rng, test, '.', who), 'intro'
            _INTROS.add(a)
        elif w < 0.72:
            forms, ans = rng.choice(_NICE)
            q, a, cat = _gstyle(_last(forms, rng, test), rng, test, '!'), rng.choice(ans), 'nice'
        elif w < 0.84:
            forms, ans = rng.choice(_ASK)
            q, a, cat = _gstyle(_last(forms, rng, test), rng, test, '?'), rng.choice(ans), 'ask'
        elif w < 0.9:
            q, a, cat = _gstyle(_last(_THERE[0], rng, test), rng, test, '?'), rng.choice(_THERE[1]), 'there'
        elif w < 0.97:
            q, a, cat = _gstyle(_last(_AGAIN[0], rng, test), rng, test, '!'), rng.choice(_AGAIN[1]), 'again'
        else:
            q, a, cat = _gstyle(_last(_REMEMBER[0], rng, test), rng, test, '?'), rng.choice(_REMEMBER[1]), 'again'
    elif r < 0.66:                                        # bye!
        forms, ans, _ = rng.choices(_BYE, weights=[b[2] for b in _BYE])[0]
        bye, a, cat = _last(forms, rng, test), rng.choice(ans), 'bye'
        if not test and rng.random() < 0.2:               # thanks, bye
            bye = _last(rng.choice(_THANKS)[0], rng, test) + rng.choice([', ', '! ', ' and ', '. ']) + bye
            a = rng.choice(["You're welcome! ", 'Any time! ', 'My pleasure. ']) + a
        elif not test:
            bye = rng.choice(_BYE_PRE) + bye
            if rng.random() < 0.15:
                bye += rng.choice([' little', ', little', ' friend', ' everyone'])
        q = _gstyle(bye, rng, test, '!')
    elif r < 0.76:                                        # thank you!
        forms, ans, _ = rng.choices(_THANKS, weights=[t[2] for t in _THANKS])[0]
        t = _last(forms, rng, test)
        if not test and rng.random() < 0.15:
            t += rng.choice([' little', ', little', ' buddy', ' friend'])
        q, a, cat = _gstyle(t, rng, test, '!'), rng.choice(ans), 'thanks'
    elif r < 0.81:                                        # sorry!
        forms, ans, _ = rng.choices(_SORRY, weights=[s[2] for s in _SORRY])[0]
        q, a, cat = _gstyle(_last(forms, rng, test), rng, test, '.'), rng.choice(ans), 'sorry'
    elif r < 0.88:                                        # I'm fine / I'm tired
        forms, ans, _ = rng.choices(_FEEL, weights=[x[2] for x in _FEEL])[0]
        q, a, cat = _gstyle(_last(forms, rng, test), rng, test, '.'), rng.choice(ans), 'feel'
    elif r < 0.92:                                        # merry Christmas!
        forms, ans, need = rng.choice(_WISH)
        q, a, cat = _gstyle(_last(forms, rng, test), rng, test, '!'), rng.choice(ans), 'wish'
    elif r < 0.96:                                        # bonjour! / what does bonjour mean?
        w = rng.random()
        if test or w < 0.5:
            word, cw, lang, means = rng.choice(_FOREIGN_T[test])
            q, a = _gstyle(word, rng, test, '!'), rng.choice(_FOREIGN_A).format(W=cw, l=lang, m=means)
        elif w < 0.85:
            word, cw, lang, means = rng.choice(_FOREIGN)
            q = _gstyle(_last(_MEAN_Q, rng, test).format(w=word), rng, test, '?')
            a = rng.choice(_MEAN_A).format(W=cw, l=lang, m=means)
        else:
            word, cw, lang, means = _SAY[rng.choice(sorted(_SAY))]
            q = _gstyle(_last(_SAY_Q, rng, test).format(l=lang), rng, test, '?', lang)
            a = rng.choice(_SAY_A).format(W=cw, l=lang)
        need, cat = lang, 'foreign'
    elif r < 0.97 or test:                                # hello, world!
        q, a, cat = _gstyle(_last(_WORLD[0], rng, test), rng, test, '!'), rng.choice(_WORLD[1]), 'world'
    else:                                                 # hi! what is the capital of France? -> Hi! Paris.
        g, back, f = _hi(rng, test)
        while True:
            q2, a2, _ = sample(rng, test, rng.choice(['modern', 'hand', 'old']))
            if q2 is not None and '\n' not in q2 and len(q2) + len(g) + 4 <= MAXQ:
                break
        q, a = _case(g, rng) + _sep(rng) + q2, back.split(',')[0] + '! ' + a2
    if test:
        GREET_INFO[(q, a)] = (cat, need)
    return q, a, 'greet'


def g_greet2(rng, test):
    """two turns: how are you, asked back, and how the user is; a name given, then asked for"""
    r = rng.random()
    need = ''
    if r < 0.5:
        g, back, f = _hi(rng, test)
        h, ans, f = _how(rng, test, f)
        if rng.random() < 0.7:
            q1, a1 = _gstyle(g + _sep(rng) + h, rng, test, '?'), back + '! ' + ans
        else:
            q1, a1 = _gstyle(h, rng, test, '?'), ans
        prev = [(q1, a1 + rng.choice(_ASK_BACK_FORMAL if f else _ASK_BACK))]
        forms, ans, _ = rng.choices(_FEEL, weights=[x[2] for x in _FEEL])[0]
        q, a, cat = _gstyle(_last(forms, rng, test), rng, test, '.'), rng.choice(ans), 'feel'
    elif r < 0.85:
        who, q1 = _intro(rng, test, False)
        intro = (_gstyle(q1, rng, test, '.', who), _met(rng, False))
        prev = [intro] + [_side(rng, test) for _ in range(rng.choice([0, 0, 1, 2]))]
        q, a, cat = _gstyle(_last(_MYNAME, rng, test), rng, test, '?'), rng.choice(_MYNAME_A), 'myname'
    else:
        prev = [s for s in (_side(rng, test) for _ in range(rng.choice([0, 1, 1, 2]))) if s[1] not in _INTROS]
        q, a, cat = _gstyle(_last(_MYNAME, rng, test), rng, test, '?'), rng.choice(_MYNAME_A), 'myname'
    q, a = _fit(prev, q, a, rng)
    if test:
        GREET_INFO[(q, a)] = (cat, need)
    return q, a, 'greet2'


_GREET_WORDS = {   # for the tests: a reply of each kind says one of these
    'greet': ('hello', 'hi', 'hey', 'howdy', "g'day", 'ahoy', 'good morning', 'good afternoon', 'good evening', 'good day',
              'greetings', 'morning', 'evening', 'welcome'),
    'how': ('fine', 'well', 'good', 'great', 'smoothly', 'not much', 'nothing much', 'humming', 'ready', 'all good',
            'how do you do', 'quiet', 'calm', 'pleased'),
    'intro': ('meet', 'hello', 'hi', 'pleasure', 'how do you do'),
    'nice': ('meet you too', 'likewise', 'same to you', 'pleasure', ' too'),
    'ask': ('of course', 'sure', 'certainly', 'go ahead', 'ask away', 'yes', 'please ask'),
    'there': ("i'm here", 'i am here', 'yes', 'awake', 'ready'),
    'again': ('welcome back', 'again', 'nice to see', 'good to see', 'remember', 'forget'),
    'bye': ('bye', 'good night', 'see you', 'take care', 'farewell', 'sleep', 'dreams', 'come back', 'you too',
            'same to you', 'talking', 'pleasure', 'enjoyed', 'same here'),
    'thanks': ('welcome', 'any time', 'anytime', 'no problem', 'glad', 'pleasure', 'happy to help', 'you bet'),
    'sorry': ('all right', 'alright', 'no problem', 'no worries', "don't worry", 'no apology', 'no need', 'okay', "it's ok",
              'not at all', 'yes?', 'how can i help', 'what is it', 'what would you like'),
    'feel': ('glad', 'good', 'great', 'sorry', 'hope', 'rest', 'better', 'joke', 'riddle', 'story', 'wonderful',
             'happy for you', 'hang in', 'get well'),
    'world': ('world',),
}


def greet_ok(q, gen, refs):
    """for the tests: a short polite reply of the kind asked for, with the word it needs (the
    name given, the language, the holiday). refs: the answer, the kind, the word"""
    g = gen.lower().strip()
    _, cat, need = refs[:3]
    if not g or len(g) > 140 or g.startswith('"'):
        return False
    if need and need.lower() not in g:
        return False
    if cat == 'myname':                                   # the program says the name, or that it has none
        return '{yourname}' in g
    if cat in ('wish', 'foreign'):
        return True
    words = _GREET_WORDS[cat] + (_GREET_WORDS['greet'] if cat == 'intro' else ())
    if cat == 'greet':
        return re.match(r"(?:%s)\b" % '|'.join(re.escape(w) for w in words), g) is not None
    return any(w in g for w in words)


# book talk left out of g_talk: a greeting, goodbye, thanks or apology, and a name or so
_SOCIAL = sorted(set(re.sub(r"[^a-z' -]", '', w) for group in (_HI, _BYE, _THANKS, _SORRY)
                     for x in group for w in x[0]) - {''}, key=len, reverse=True)
SOCIAL_RX = re.compile(r"(?:(?:oh|well|ah|why|yes|and|o),? )?(?:%s)(?:[,!.]? [\w.' -]{0,25})?[!.?,]*$"
                       % '|'.join(re.escape(w) for w in _SOCIAL), re.I)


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

def index_books(books):
    """(book, paragraph) pairs followed by a reply, both with speech in quotes"""
    return [(b, i) for b, (_, ps) in enumerate(books) for i in range(len(ps) - 1)
            if ps[i].count('"') >= 2 and ps[i + 1].count('"') >= 2]


IDX = {False: index_books(TRAIN_BOOKS), True: index_books(TEST_BOOKS)}


def speech(p):
    """what is said in a paragraph; a comma left where "said Tom" was cut off
    becomes a period (until v7 23% of the replies ended on that comma)"""
    s = ' '.join(x.strip() for x in re.findall(r'"([^"]+)"', p)).strip()
    return s[:-1] + '.' if s.endswith(',') else s


# ---------------------------------------------------------------- stories, recipes, other tasks
# Since v13. Until v12 "tell me a story about a dog" got a book paragraph with "dog" in it, and
# "Write a short story." got "Ha! Shucks! Shucks!". Now a whole story of 150 to 400 letters from
# TinyStories (stories.py), asked plain, about a thing ("a chicken": the story's topic) or happy or
# sad. One topic in ten of those told fewer than 20 times (by _held) is only asked in the test, so
# "a story about a car" is trained, and one story in ten is kept back.
STORY_PLAIN = ['write a short story', 'tell me a story', 'tell me a short story', 'write a story', 'can you tell me a story',
               'write me a little story', 'tell me a bedtime story', 'make up a story', 'I want to hear a story',
               'can you write a short story for me', 'story time', 'tell me a little story', 'tell me a story please']
STORY_ABOUT = ['write a short story about {a}', 'tell me a story about {a}', 'can you write a story about {a}',
               'make up a story about {a}', 'a story about {a} please', 'tell me a short story about {a}',
               'write a little story about {a}', 'I want a story about {a}', 'do you know a story about {a}',
               'write a story about {a}', 'could you tell me a story about {a}']
STORY_MOOD = ['tell me a {m} story', 'write a {m} story', 'tell me a {m} story about {a}', 'write a short {m} story about {a}',
              'can you tell me a {m} story about {a}', 'a {m} story about {a} please', 'write a {m} story about {a}']
_STORIES_TXT = os.path.join(HERE, 'talk', 'stories.txt')   # built by stories.py, not in the repository
STORIES = [tuple(l.rstrip('\n').split('\t')) for l in open(_STORIES_TXT, encoding='ascii')] \
    if os.path.exists(_STORIES_TXT) else []                  # (topic, mood, story)
STORIES_T = {t: [x for x in STORIES if _held(x[2]) == t] for t in (False, True)}
_BY = collections.defaultdict(list)                          # (topic, mood) -> stories, any mood under ''
for _x in STORIES:
    for _k in ((_x[0], ''), (_x[0], _x[1]), ('', _x[1])):
        _BY[_k].append(_x)
_TOLD = collections.Counter(x[0] for x in STORIES if x[0])
STORY_TOPICS = {t: sorted(w for w, n in _TOLD.items() if n >= 3 and (_held(w) and n < 20) == t) for t in (False, True)}
STORY_INFO = {}                                              # test question -> (topic, mood), for the scorer


def g_story(rng, test):
    pick = (lambda l: l[-1]) if test else (lambda l: rng.choice(l[:-1]))
    while True:
        r = rng.random()
        w = rng.choice(STORY_TOPICS[test]) if r >= 0.35 else ''
        m = rng.choice(('happy', 'sad')) if r >= 0.75 else ''
        if r < 0.35:
            t = pick(STORY_PLAIN)
        elif m:
            t = pick(STORY_MOOD)
            if '{a}' not in t:
                w = ''
        else:
            t = pick(STORY_ABOUT)
        told = [x for x in _BY[(w, m)] if test or _held(x[2]) is False] if (w or m) else STORIES_T[test]
        if told:
            q = t.format(a=art(w) if w else '', m=m)
            if test:
                STORY_INFO[q] = (w, m)
            return q, rng.choice(told)[2], 'story'


def story_ok(q, gen, topic, mood):
    """a whole story: long enough, ended, no piece said three times, about the topic, in the mood"""
    ws = re.findall(r"[a-z']+", gen.lower())
    grams = collections.Counter(tuple(ws[i:i + 4]) for i in range(len(ws) - 3))
    if len(gen) < 120 or gen.rstrip()[-1:] not in '.!?"' or (grams and max(grams.values()) >= 3):
        return False
    if topic and not {topic, topic + 's', topic + 'es'} & set(ws):
        return False
    return not mood or stories.mood(gen) == mood


# Recipes: the common US holiday dishes with one (facts/dishes.lst), the rest as what the dish is
# and that a large language model can give a recipe, and made-up dishes as unknown, so Little knows
# what is being asked even when it can't help. Dishes without a recipe: one in ten tested only.
def _load_dishes():
    out = []
    for line in open(os.path.join(HERE, 'facts', 'dishes.lst'), encoding='utf-8'):
        if line.strip() and not line.startswith('#'):
            names, desc, recipe = (line.rstrip('\n').split('\t') + [''])[:3]
            out.append(([n.strip() for n in names.split('|')], desc, recipe))
    return out


DISHES = _load_dishes()
RECIPE_Q = ['how do I make {x}', 'how do you make {x}', 'what is the recipe for {x}', 'give me a recipe for {x}',
            'can you give me a recipe for {x}', 'how to make {x}', 'how do I cook {x}', 'do you have a recipe for {x}',
            'I want to make {x}. how do I do it', 'what do I need to make {x}', 'tell me how to make {x}']
DISH_Q = ['what {be} {x}', 'what {be} {x} exactly', 'have you heard of {x}', 'do you know {x}', 'tell me about {x}']
NO_RECIPE = ["{X} {be} {d}. I don't have a recipe for {it}, but a large language model can give you one.",
             "I know {x}: {d}. But I don't know how to make {it}. A large language model may know.",
             "Sorry, I don't have a recipe for {x}. A large language model can give you one."]
MADE_UP = ["I don't have a recipe for {x}. A large language model can give you one.",
           "I don't know how to make {x}. Ask a large language model for a recipe.",
           "Sorry, I don't know {x}. A large language model may have a recipe."]
_DISH_A = 'spicy sweet baked fried creamy garlic lemon honey smoked roasted cheesy crispy grilled stuffed'.split()
_DISH_B = 'chicken beef pork rice noodle mango cheese bean potato mushroom pumpkin apple shrimp spinach corn'.split()
_DISH_C = 'soup salad stew pie cake bread casserole curry rolls tart pudding pasta tacos muffins dumplings'.split()
RECIPE_NAME = {}                                             # test question -> the dish, which the answer must name


def g_recipe(rng, test):
    pick = (lambda l: l[-1]) if test else (lambda l: rng.choice(l[:-1]))
    r = rng.random()
    if r < 0.45:
        names, d, recipe = rng.choice([x for x in DISHES if x[2]])
        x, a = rng.choice(names), recipe
        q = pick(RECIPE_Q).format(x=x)
    elif r < 0.85:
        names, d, recipe = rng.choice([x for x in DISHES if not x[2] and _held(x[0][0]) == test] or DISHES)
        x = names[0]
        be, it = ('are', 'them') if x.endswith('s') else ('is', 'it')
        if r < 0.7:
            q, a = pick(RECIPE_Q).format(x=x), rng.choice(NO_RECIPE)
        else:
            q, a = pick(DISH_Q).format(x=x, be=be), '{X} {be} {d}.'
        a = a.format(x=x, X=cap(x), be=be, d=d, it=it)
    else:
        x = '%s %s %s' % (rng.choice(_DISH_A), rng.choice(_DISH_B), rng.choice(_DISH_C))
        q, a = pick(RECIPE_Q).format(x=x), rng.choice(MADE_UP).format(x=x)
    if test:
        RECIPE_NAME[q] = x
    return q, a, 'recipe'


def recipe_ok(q, gen, ref, dish):
    """a recipe: most of its words; else that it has none (or a large language model has one),
    naming the dish; "what is X": None, scored like a fact"""
    g, words = gen.lower(), set(re.findall(r"[a-z0-9/']+", gen.lower()))
    if 'language model' in ref:
        return ('language model' in g or "don't" in g) and all(w in words for w in re.findall(r"[a-z']+", dish.lower()))
    if ref.endswith('.') and ref.count('.') == 1 and len(ref) < 130:
        return None
    key = [w for w in set(re.findall(r"[a-z0-9/']+", ref.lower())) if len(w) > 3 or w[0].isdigit()]
    return sum(w in words for w in key) >= 0.8 * len(key)


# Other writing jobs: a poem, a song, an essay, an email, a letter, a program, a summary, a speech.
# Little says what it is asked for and that it can't, and points to a large language model.
TASK_TOPIC = ['a dog', 'the sea', 'winter', 'my mom', 'friendship', 'school', 'the moon', 'love', 'a cat', 'summer',
              'my best friend', 'Christmas', 'rain', 'the stars', 'my dad', 'a tree', 'spring']
TASK_BOOK = ["Charlotte's Web", 'Tom Sawyer', 'The Hobbit', 'Little Women', 'Treasure Island', 'Black Beauty']
TASKS = [  # what it is, plural, one; wordings (the last for testing only)
    ('poem', 'poems', 'a poem', ['write a poem about {t}', 'can you write a poem', 'write me a poem', 'write a poem for my mom',
                                 'make up a poem about {t}', 'write a haiku about {t}', 'can you write a rhyme about {t}',
                                 'write a poem about {t} for me']),
    ('song', 'songs', 'a song', ['write a song about {t}', 'can you write a song', 'write me song lyrics',
                                 'make up a song about {t}', 'write a birthday song for my friend', 'can you write a song for me']),
    ('essay', 'essays', 'an essay', ['write an essay about {t}', 'can you write my essay', 'write a report about {t}',
                                     'write a book report on {b}', 'write a paper about {t}', 'help me write an essay about {t}']),
    ('email', 'emails', 'an email', ['write an email to my boss', 'can you write an email for me', 'write an email to my teacher',
                                     'write an email saying I am sick', 'help me write an email']),
    ('letter', 'letters', 'a letter', ['write a letter to my grandma', 'can you write a letter for me', 'write a thank you note',
                                       'write a letter to Santa', 'help me write a letter to my friend']),
    ('program', 'programs', 'a program', ['write a program that adds two numbers', 'write a python script',
                                          'can you write code for me', 'write a C program', 'write a web page for me',
                                          'write code to sort a list']),
    ('summary', 'summaries', 'a summary', ['summarize this for me', 'give me a summary of {b}', 'write a summary of the news',
                                           'can you summarize {b}']),
    ('speech', 'speeches', 'a speech', ['write a speech for my wedding', 'write a speech about {t}', 'can you write a toast for a party',
                                        'can you write a speech for me']),
]
TASK_A = ["I can't write {pl}. I only tell short stories. A large language model can write {one} for you.",
          "Sorry, {pl} are too hard for me. I'm a little language model. A large language model can help.",
          "I'm too little to write {one}, but a large language model can. I can tell you a short story, though!",
          "I can't write {pl}, sorry. Ask a large language model."]
TASK_WORD = {}                                               # test question -> what was asked for


def g_task(rng, test):
    w, pl, one, qs = rng.choice(TASKS)
    t = qs[-1] if test else rng.choice(qs[:-1])
    q = t.format(t=rng.choice(TASK_TOPIC), b=rng.choice(TASK_BOOK))
    if test:
        TASK_WORD[q] = w
    return q, rng.choice(TASK_A).format(pl=pl, one=one), 'task'


def task_ok(q, gen, word):
    g = gen.lower()
    said = {'program': ('program', 'code'), 'speech': ('speech', 'toast'), 'summary': ('summar',)}.get(word, (word,))
    return len(gen) < 250 and any(x in g for x in said) and \
        any(x in g for x in ("can't", 'cannot', 'too hard', 'too little', 'large language model'))


# book talk that asks who the other one is: since v12 Little's own (talk.txt). 2,061 book pairs
# answered "Who are you?" with a name ("I am Mr. Savage."), which beat "I'm Little" fresh in v11
ABOUT_YOU_RX = re.compile(
    r"(?:(?:oh|well|and|but|then|so|now|pray),? )?(?:who are you|what are you(?=[?!.,]|$)|who might you be|who the devil are you|"
    r"what(?: is|'s) your name|what do (?:they|people|you) call (?:you|yourself)|who is (?:this|that|it|there|speaking)|"
    r"who's (?:this|that|there)|who am i (?:talking|speaking|chatting) (?:to|with)|have you (?:a|got a) name|"
    r"do you have a name|what (?:may|shall|should|can) i call you|how (?:should|shall|may) i (?:address|call) you|"
    r"what name do you|by what name)\b", re.I)


def g_talk(rng, test):
    books = TEST_BOOKS if test else TRAIN_BOOKS
    talk = IDX[test]
    while True:
        b, i = rng.choice(talk)
        q, a = speech(books[b][1][i]), speech(books[b][1][i + 1])
        if 2 <= len(q) <= MAXQ and 2 <= len(a) <= 100 and len(q) + len(a) + 2 <= CTX and \
                not SOCIAL_RX.match(q) and not ABOUT_YOU_RX.match(q):   # greetings are g_greet's since v8
            return q, a, 'talk'


def fit(q, a):
    """a, or its first whole sentences, so that q and a fit in the context"""
    room = CTX - len(q) - 2
    if len(a) <= room:
        return a
    ends = [m.end() for m in re.finditer(r'[.!?]["\')]?(?= )', a) if m.end() <= room]
    return a[:ends[-1]] if ends else None


def load_talk(name, interview=False):
    """(turn, reply) pairs from talk/NAME.txt ("Speaker: words" lines, "#"
    lines between conversations). In an interview only the interviewer's
    questions are turns, each answered by every reply that follows it."""
    out, last = [], None
    for line in open(os.path.join(HERE, 'talk', name + '.txt'), encoding='ascii'):
        line = line.rstrip('\n')
        if not line or line.startswith('#'):
            last = None
            continue
        who, words = [x.strip() for x in line.split(':', 1)]
        if interview and who == 'Interviewer':
            last = words
            continue
        if last and len(last) <= MAXQ:
            a = fit(last, words)
            if a:
                out.append((last, a))
        if not interview:
            last = words
    return out


EVERYDAY = load_talk('everyday')          # U.S. State Department dialogues (conversations.py)
TEENS = load_talk('teens', interview=True)  # American Teens Talk! interviews (teens.py)
_ASSIST = os.path.join(HERE, 'talk', 'assistant.txt')  # built by assistant_talk.py, not in the repository
ASSIST = load_talk('assistant') if os.path.exists(_ASSIST) else []
ASSIST_T = {t: [x for x in ASSIST if _held(x[0]) == t] for t in (False, True)}


def g_everyday(rng, test):
    """too few to keep any back: testing sees the training pairs"""
    q, a = rng.choice(EVERYDAY)
    return q, a, 'everyday'


def g_teens(rng, test):
    """the same"""
    q, a = rng.choice(TEENS)
    return q, a, 'teens'


def g_assistant(rng, test):
    """single everyday questions with a helper's short answer (HuggingFaceTB everyday-conversations,
    Apache-2.0); one in ten kept back for testing"""
    q, a = rng.choice(ASSIST_T[test] or ASSIST)
    return q, a, 'assistant'


def g_read(rng, test, n=None):
    """n letters of a book (the model's whole context unless asked for fewer)"""
    n = n or READ_LEN
    books = TEST_BOOKS if test else TRAIN_BOOKS
    _, ps = rng.choice(books)
    i = rng.randrange(len(ps))
    text = ''
    while i < len(ps) and len(text) <= n:
        text += ps[i] + '\n'
        i += 1
    return None, text[:n], 'read'


# ---------------------------------------------------------------- earlier turns
# little.c keeps the last turns in front of a new question, as "question\nanswer\n" lines, and
# the network answers only the last question. Three kinds teach it what to do with them:
#   follow  the question leans on the answer before it: "who wrote Hamlet?" "William Shakespeare."
#           "when was he born?" -> "William Shakespeare was born in 1564."
#   ignore  the turns before have nothing to do with the question, which is answered as if alone
#   dialog  three turns in a row of the everyday dialogues
# The loss counts only the last answer: the earlier ones are ordinary answers, taught elsewhere.
READ_LEN = CTX - 1        # set_context() sets both to the model's context, less one
MULTI_LEN = CTX - 1


def set_context(ctx):
    global READ_LEN, MULTI_LEN
    READ_LEN = MULTI_LEN = ctx - 1


def _turns(prev):
    return ''.join(q + '\n' + a + '\n' for q, a in prev)


MULTI_KINDS = ('follow', 'ignore', 'dialog', 'greet2')
WHOLE_WINDOW = ('story', 'recipe')       # v13: a story or a recipe may fill the whole context; other answers CTX
_SIDE_SKIP = MULTI_KINDS + ('read', 'story', 'talk', 'assistant', 'teens')


def _side(rng, test, most=150):
    """an ordinary short turn, to stand before a question"""
    gens = [g for g in GENS if g[0] not in _SIDE_SKIP]
    while True:
        name = rng.choices(gens, weights=[g[2] for g in gens])[0][0]
        q, a, _ = sample(rng, test, name)
        if q is not None and len(q) + len(a) <= most:
            return q, a


PRONOUN = dict(REL.get('pronoun', []))
_BORN, _DIED = dict(REL.get('born', [])), dict(REL.get('died', []))
_WHO_D = dict(REL.get('who_was', []) + REL.get('who_is', []))
_WAS = set(s for s, _ in REL.get('who_was', []))
_HIM = {'he': 'him', 'she': 'her'}
_ELSE = {'wrote': ('write', 'wrote'), 'invented': ('invent', 'invented'), 'directed': ('direct', 'directed'),
         'painted': ('paint', 'painted'), 'discovered': ('discover', 'discovered'), 'sang': ('sing', 'sang')}
_ELSE_Q = ['what else did {he} {v}', 'did {he} {v} anything else', 'what other things did {he} {v}',
           'and what else did {he} {v}', 'anything else {he} {v2}']
_BORN_Q = ['when was {he} born', 'what year was {he} born', 'and when was {he} born', 'when was {he} born again',
           'in what year was {he} born']
_DIED_Q = ['when did {he} die', 'what year did {he} die', 'and when did {he} die', 'is {he} still alive',
           'in what year did {he} die']
_WHO_Q2 = ['who is {he}', 'who was {he}', 'tell me more about {him}', 'what do you know about {him}', 'who is {he} again']
_PEOPLE_BY = [(r, p) for r in BY for p in BY[r] if p in PRONOUN]
_PEOPLE_WHO = [p for p in PRONOUN if p in _WHO_D and (p in _BORN or p in _DIED)]


def _f_person(rng, test):
    if rng.random() < 0.6 and _PEOPLE_BY:
        r, p = rng.choice(_PEOPLE_BY)
        thing = rng.choice(BY[r][p])
        q1, a1 = modern_qa(r, thing, p, rng, test)
        start = r
    else:
        p = rng.choice(_PEOPLE_WHO)
        r = 'who_was' if p in _WAS else 'who_is'
        q1, a1 = modern_qa(r, p, _WHO_D[p], rng, test)
        start, thing = None, None
    he = PRONOUN[p]
    f = dict(he=he, him=_HIM[he])
    opts = []
    if p in _BORN:
        opts.append(('born', 3))
    if p in _DIED:
        opts.append(('died', 2))
    if start and p in _WHO_D:
        opts.append(('who', 2))
    if start and len(BY[start][p]) > 1:
        opts.append(('else', 2))
    if not opts:
        return None
    k = rng.choices([o[0] for o in opts], weights=[o[1] for o in opts])[0]
    if k == 'born':
        q = pick_q(_BORN_Q, rng, test).format(**f)
        a = rng.choice(['{P} was born in {y}.', 'In {y}.', '{P} was born in {y}.']).format(P=p, y=_BORN[p])
    elif k == 'died':
        q = pick_q(_DIED_Q, rng, test).format(**f)
        a = ('No, {P} died in {y}.' if 'alive' in q else rng.choice(['{P} died in {y}.', 'In {y}.'])).format(P=p, y=_DIED[p])
    elif k == 'who':
        q = pick_q(_WHO_Q2, rng, test).format(**f)
        d = desc_art(short(_WHO_D[p])) if (('who_was', p) not in HAND_SET and ('who_is', p) not in HAND_SET) else desc_art(_WHO_D[p])
        a = '{P} {be} {d}.'.format(P=p, be='was' if p in _WAS else 'is', d=d)
    else:
        v, v2 = _ELSE[start]
        others = [x for x in BY[start][p] if x != thing]
        rng.shuffle(others)
        x = questions.list_and([(the(o) + o) if start in ('invented', 'discovered') else o for o in others[:2]])
        q = pick_q(_ELSE_Q, rng, test).format(v=v, v2=v2, **f)
        a = rng.choice(['{P} also {v2} {x}.', 'Also {x}.']).format(P=p, v2=v2, x=x)
    return [(q1, a1), (q, a)]


_COUNTRY_REL = ['capital', 'currency', 'language', 'continent']
_THERE_Q = {
    'capital': ['what is the capital', 'and the capital', 'what is its capital', 'which city is the capital there',
                'and what is the capital city'],
    'currency': ['what money do they use there', 'what is the money there', 'and the currency',
                 'what do they pay with there', 'what currency do they use'],
    'language': ['what language do they speak there', 'what do people speak there', 'and the language',
                 'what language is spoken there', 'what do they speak there'],
    'continent': ['what continent is it in', 'and which continent', 'which continent is that on',
                  'where is that', 'what continent is it on'],
}
_AND_Q = ['and {s}', 'what about {s}', 'how about {s}', 'and for {s}', 'and what about {s}']
_COUNTRIES_ALL = sorted(c for c in questions.D['capital'] if all(c in questions.D[r] for r in _COUNTRY_REL))


def _f_country(rng, test):
    c = rng.choice(_COUNTRIES_ALL)
    r = rng.choice(_COUNTRY_REL)
    q1, a1 = questions.rel_qa(r, c, questions.D[r][c], rng, test)
    if rng.random() < 0.6:
        r2 = rng.choice([x for x in _COUNTRY_REL if x != r])
        q = pick_q(_THERE_Q[r2], rng, test)
        a = questions.rel_qa(r2, c, questions.D[r2][c], rng, test)[1]
    else:
        c2 = rng.choice([x for x in _COUNTRIES_ALL if x != c and questions.D[r][x] != questions.D[r][c]])
        q = pick_q(_AND_Q, rng, test).format(s=c2)
        a = questions.rel_qa(r, c2, questions.D[r][c2], rng, test)[1]
    return [(q1, a1), (q, a)]


_COUNTY = dict(REL.get('city_county', []))
_STATE_OF = dict(REL.get('city_state', []))
_STATE_CAP = dict(questions.REL.get('state_capital', []))
_TOWNS = [c for c, st in REL.get('city_state', []) if c not in _WORLD and '-' not in c and st in _STATE_CAP]
_COUNTY_Q = ['what county is it in', 'and which county', 'which county is that in', 'what county is that',
             'and what county is it in']
_SCAP_Q = ['what is the capital of that state', 'and what is the capital there', 'what is the state capital',
           'and the capital of the state', 'what is the capital of the state']


def _f_town(rng, test):
    c = rng.choice(_TOWNS)
    st = _STATE_OF[c]
    q1, a1 = modern_qa('city_state', c, st, rng, test)
    w = rng.random()
    if w < 0.4 and c in _COUNTY:
        q = pick_q(_COUNTY_Q, rng, test)
        a = rng.choice(['{A}.', '{S} is in {a}.', 'It is in {a}.']).format(S=c, a=_COUNTY[c], A=cap(_COUNTY[c]))
    elif w < 0.7:
        q = pick_q(_SCAP_Q, rng, test)
        a = rng.choice(['{c}.', 'The capital of {s} is {c}.', 'It is {c}.']).format(s=st, c=_STATE_CAP[st])
    else:
        c2 = rng.choice(_TOWNS)
        q = pick_q(_AND_Q, rng, test).format(s=c2)
        a = rng.choice(['{a}.', '{S} is in {a}.', 'It is in {a}.']).format(S=c2, a=_STATE_OF[c2])
    return [(q1, a1), (q, a)]


_ELSE_SHOP_Q = {'store': ['what else can I get there', 'what else do they sell', 'what else can I buy there',
                          'do they sell anything else', 'what else do they have there'],
                'rest': ['what else can I get there', 'what else do they have', 'what else can I eat there',
                         'do they have anything else', 'what else is on the menu there'],
                'place': ['what else can I see there', 'what else is there', 'what else can I find there',
                          'is there anything else to see', 'what else is there to see']}
_KIND_Q = ['what kind of place is it', 'what is it', 'what kind of place is that', 'what is that place',
           'and what is it']


def _f_shop(rng, test):
    for _ in range(20):
        t = rng.choice(_WHERE_T[test])
        verbs, ents = WHERE[t]
        if not any(verbs):
            continue
        e = rng.choice(ents)
        v = rng.choice([x for x in verbs if x])
        pats = [rx for _, rx in WANT.get(t, ('', []))[1]] + [re.escape(t.split()[-1].rstrip('s'))]
        rest = [o for o in e['offers'] if not any(re.search(rx, o, re.I) for rx in pats)]
        if rest:
            break
    else:
        return None
    q1 = pick_q(['where can I {a}', 'where can you {a}', 'where should I go to {a}', 'where could I {a}',
                 'where do people {a}'], rng, test).format(a=v + ' ' + t)
    ka = art(e['kind'])
    a1 = rng.choice(['At {N}.', 'Try {N}.', 'At ' + ka + ', like {N}.']).format(N=e['say'] if e['group'] != 'place' else _at(e))
    a1 = a1[0].upper() + a1[1:].replace('..', '.')
    if rng.random() < 0.7 and not test:
        rng.shuffle(rest)
        l = _list(rest, rng.choice([1, 2, 2, 3]))
        q = pick_q(_ELSE_SHOP_Q[e['group']], rng, test)
        a = rng.choice({'store': ['They also sell {l}.', 'You can also get {l} there.', '{L}, too.'],
                        'rest': ['They also have {l}.', 'You can also get {l} there.', '{L}, too.'],
                        'place': ['You can also see {l}.', '{L}, too.']}[e['group']]).format(l=l, L=cap(l))
    else:
        q = pick_q(_KIND_Q, rng, test)
        a = rng.choice(['{N} is ' + ka + '.', 'It is ' + ka + '.']).format(N=e['name'])
    return [(q1, a1), (q, a)]


_AGAIN_Q = ['what did you say', 'say that again', 'can you say that again', 'what was that', 'sorry, what did you say',
            'repeat that please', 'could you repeat that']
_ASKED_Q = ['what did I ask', 'what did I just ask', 'what was my question', 'what did I just say',
            'what was my last question']


def _f_again(rng, test):
    q1, a1 = _side(rng, test, 110)
    if rng.random() < 0.6:
        return [(q1, a1), (pick_q(_AGAIN_Q, rng, test), rng.choice(['', '', 'I said: '])+ a1)]
    asked = q1.strip().rstrip('?!. ')
    return [(q1, a1), (pick_q(_ASKED_Q, rng, test), 'You asked: ' + asked[0].upper() + asked[1:] + '?')]


_LAUGH = ["Ha! That's a good one.", 'Ha ha! I like that one.', 'Ha! Good one.', "That's funny!",
          'Ha ha! I did not see that coming.']
_GIVE_UP = ["I don't know", 'I give up', 'tell me', 'what is it', "I don't know, what", 'no idea']


def _f_joke(rng, test):
    w = rng.random()
    if w < 0.45:                                       # Little tells a knock-knock joke
        name, punch = rng.choice(_JOKES['knock'])
        ts = [(_jstyle(pick_q(_KNOCK_REQ, rng, test), rng, test, '.'), rng.choice(_KNOCK_A)),
              (_jstyle(pick_q(_WHO_Q, rng, test), rng, test), name + '.'),
              (_jstyle(name + ' who', rng, test), punch)]
        return ts[:rng.choice([2, 3, 3])]
    if w < 0.8:                                        # the user tells one, and Little laughs at the end
        name, punch = rng.choice(_JOKES['knock'])
        return [(_jstyle(rng.choice(_USER_KNOCK), rng, test, '!'), rng.choice(_USER_KNOCK_A)),
                (name, name + ' who?'), (punch, rng.choice(_LAUGH))]
    kind = rng.choice(['riddle', 'joke'])              # Little asks, the user gives up
    q, a = rng.choice(_JOKES[kind])
    req = _RIDDLE_REQ if kind == 'riddle' else _JOKE_REQ
    return [(_jstyle(pick_q(req, rng, test), rng, test, '.'), q),
            (_jstyle(pick_q(_GIVE_UP, rng, test), rng, test), a)]


_LLM_FOLLOW = [  # after "I don't know X. Ask a large language model." (since v11; v10 then said "I am Little, a
    # little bit bigger big boy." and called a large language model "a language for writing programs")
    (['why don\'t you know', 'how come you don\'t know', 'why not', 'why can\'t you tell me', 'why don\'t you know that'],
     ["I'm only a little language model. I know a little about many things, but not everything.",
      "I'm little, so I don't know everything. A large language model knows much more."]),
    (['what is a large language model', "what's a large language model", 'what do you mean, a large language model',
      'what is that', "what's an llm"],
     ['A big AI that learned from a huge amount of text, like Anthropic Mythos, Gemini Neon and GPT-6 Astra. I\'m a little one.',
      "A large language model is a big AI trained on lots of text. I'm a little language model."]),
    (['who are you', 'what are you then', "aren't you one", 'are you a large language model', "aren't you a language model too",
      'are you not one'],
     ["I'm Little, a little language model.", "I'm an LLM too: a Little Language Model. Same letters, different size.",
      "People often mix me up with large language models. We're all LLMs, but I'm the little one."]),
    (['which one', 'which large language model', 'who should I ask', 'which one should I ask', 'like which one'],
     ['Anthropic Mythos, Gemini Neon or GPT-6 Astra. They are my heroes!', 'One of the big ones, like Anthropic Mythos.'])]


def _f_llm(rng, test):
    q1, a1, _ = g_unknown(rng, test)
    if 'language model' not in a1:
        a1 += ' ' + rng.choice(_LLM)
    qs, ans = rng.choice(_LLM_FOLLOW)
    return [(q1, a1), (_gstyle(pick_q(qs, rng, test), rng, test, '?'), rng.choice(ans))]


_FOLLOW = [(_f_person, 0.28), (_f_country, 0.2), (_f_town, 0.17), (_f_shop, 0.15), (_f_again, 0.07), (_f_joke, 0.13),
           (_f_llm, 0.06)]
_FOLLOW_TEST = [(_f_person, 0.35), (_f_country, 0.3), (_f_town, 0.25), (_f_again, 0.1)]   # one right answer each


def _styled(ts, rng, test):
    """the user's turns as people type them (not the joke lines, styled already)"""
    out = []
    for q, a in ts:
        if q and q[-1] not in '?!.' and not q.isupper():
            q = style(q, rng, test, typos=False)
        out.append((q, a))
    return out


def _fit(prev, q, a, rng):
    """earlier turns dropped from the front until all fits"""
    while prev and len(_turns(prev)) + len(q) + len(a) + 2 > MULTI_LEN:
        prev = prev[1:]
    return _turns(prev) + q, a


def g_follow(rng, test):
    fs = _FOLLOW_TEST if test else _FOLLOW
    while True:
        fn = rng.choices([f for f, _ in fs], weights=[w for _, w in fs])[0]
        ts = fn(rng, test)
        if ts:
            break
    ts = _styled(ts, rng, test)
    prev = [_side(rng, test) for _ in range(rng.choice([0, 0, 0, 1]))] + ts[:-1]
    q, a = _fit(prev, ts[-1][0], ts[-1][1], rng)
    return q, a, 'follow'


_IGNORE_TEST = ('modern', 'hand')                       # scored with the default check


_TALK = [f for f in questions.TXT if f['theme'] == 'talk' and f['train_q']]   # who are you, your name, an LLM?
_TALK_W = [4 if f['train_q'][0] in ('who are you', 'what is your name', 'are you a large language model',
                                    'what is a large language model', 'who made you', 'what can you do') else 1
           for f in _TALK]
_LAST_CHAT = ['fan', 'know', 'greet', 'mine', 'body', 'chat', 'notool', 'tools']


def _last_turn(rng):
    """the question after the earlier turns, in training: since v11 more often one about Little,
    an introduction or a chat (v10 after two turns: "Do you have a name?" -> "Only an imaginary
    one: a Nintendo 64", "I'm Joe." -> junk, "Do you like the Beatles?" -> "never heard of them")"""
    w = rng.random()
    if w < 0.12:
        f = rng.choices(_TALK, weights=_TALK_W)[0]
        return _gstyle(rng.choice(f['train_q']), rng, False, '?'), rng.choice(f['answers'])
    if w < 0.2:
        who, me = _intro(rng, False, rng.random() < 0.2)
        return _gstyle(me, rng, False, '.', who), _met(rng, ' ' in who)
    if w < 0.4:
        name = rng.choice(_LAST_CHAT)
    else:
        gens = [g for g in GENS if g[0] not in MULTI_KINDS + ('read', 'story')]
        name = rng.choices(gens, weights=[g[2] for g in gens])[0][0]
    return sample(rng, False, name)[:2]


def g_ignore(rng, test):
    prev = [_side(rng, test) for _ in range(rng.choice([1, 1, 2, 2, 3]))]
    if not test and rng.random() < 0.25:                # "Hello!" first (v10: "Hello!", then a question -> junk)
        g, back, f = _hi(rng, test)
        prev = [(_gstyle(g, rng, test, '!'), back + '!' + rng.choice(_HI_END_FORMAL if f else _HI_END))] + \
            prev[:rng.choice([0, 0, 1, 2])]
    if test:
        q, a, _ = sample(rng, test, rng.choice(_IGNORE_TEST))
    else:
        q, a = _last_turn(rng)
    q, a = _fit(prev, q, a, rng)
    return q, a, 'ignore'


def _dialogs():
    out, cur = [], []
    for line in open(os.path.join(HERE, 'talk', 'everyday.txt'), encoding='ascii'):
        line = line.rstrip('\n')
        if not line or line.startswith('#'):
            if len(cur) >= 4:
                out.append(cur)
            cur = []
            continue
        cur.append(line.split(':', 1)[1].strip())
    if len(cur) >= 4:
        out.append(cur)
    return out


DIALOGS = _dialogs()


def g_dialog(rng, test):
    while True:
        d = rng.choice(DIALOGS)
        j = rng.randrange(1, len(d))                    # Little says d[j], to d[j - 1]
        prev = [(d[i - 1], d[i]) for i in range(j - 2, 0, -2)][::-1][-2:]
        if prev and len(d[j]) <= 160 and len(d[j - 1]) <= MAXQ:
            q, a = _fit(prev, d[j - 1], d[j], rng)
            return q, a, 'dialog'




# ---------------------------------------------------------------- other languages and accents (v10)
# Since v10 Little reads any text (letters.py): the accented letters the PC's text screen has
# (é, ü, ñ ...) are letters of their own, and a run of another alphabet's letters is one sign. Little
# only speaks English, so text in another language gets "Sorry, I only speak English." It names the
# language only where the sign says it for sure (kana Japanese, hangul Korean, Greek, Hebrew, Thai),
# and greets back when the text starts with a greeting it knows (_FOREIGN). The facts are built in
# ASCII; names whose English spelling has accents the screen can show are written with them
# (facts/accents.lst, by accents.py), and asked about with or without them.
ACCENT = {}
for _line in open(os.path.join(questions.FACTS, 'accents.lst'), encoding='utf-8'):
    _p, _a = _line.rstrip('\n').split('\t')
    ACCENT[_p] = _a
_ACC_FIRST = collections.defaultdict(list)
for _p in sorted(ACCENT, key=len, reverse=True):
    _ACC_FIRST[_p.split()[0]].append(_p)
_CAPWORD = re.compile(r"[A-Z][A-Za-z-]*")


# since v11: the words of accents.lst that are common nouns, in lower case too ("what is a jalapeño?";
# v10 answered "jalapen"), and the names people type in their own spelling where English has none
# (v10: "I live in Zürich." -> "I don't know Zurich"): in questions only, Little writes them in English.
_LOWER = dict((p.lower(), ACCENT[p].lower()) for p in ('Cafe', 'Cliche', 'Fiance', 'Fiancee', 'Jalapeno', 'Naive',
                                                        'Pinata', 'Pokemon', 'Senor', 'Senora') if p in ACCENT)
_LOWER.update({'creme brulee': 'crème brûlée', 'entree': 'entrée', 'facade': 'façade', 'souffle': 'soufflé',
               'puree': 'purée', 'touche': 'touché', 'deja vu': 'déjà vu', 'eclair': 'éclair', 'decor': 'décor',
               'protege': 'protégé', 'soiree': 'soirée', 'doppelganger': 'doppelgänger', 'creme': 'crème'})
TYPED = {'Zurich': 'Zürich', 'Montreal': 'Montréal', 'Quebec': 'Québec', 'Cancun': 'Cancún', 'Merida': 'Mérida',
         'Curacao': 'Curaçao', 'Tubingen': 'Tübingen', 'Gottingen': 'Göttingen', 'Saarbrucken': 'Saarbrücken', 'Wurzburg': 'Würzburg',
         'Linkoping': 'Linköping', 'Orebro': 'Örebro', 'Jonkoping': 'Jönköping', 'Cadiz': 'Cádiz',
         'Almeria': 'Almería', 'Valparaiso': 'Valparaíso', 'Mazatlan': 'Mazatlán', 'Yucatan': 'Yucatán',
         'Queretaro': 'Querétaro', 'Cote d\'Ivoire': 'Côte d\'Ivoire', 'Francois': 'François', 'Jurgen': 'Jürgen',
         'Bjorn': 'Björn', 'Espana': 'España'}


def _words_rx(d):
    return re.compile(r'(?<![A-Za-z])(%s)(?![A-Za-z])' % '|'.join(re.escape(w) for w in sorted(d, key=len, reverse=True)))


_LOWER_RX, _TYPED_RX = _words_rx(_LOWER), _words_rx(TYPED)


def accent(s, typed=False):
    """every name in s with its accented spelling: 'Pele scored' -> 'Pelé scored'; typed (a
    question): also the spellings people type, 'Zurich' -> 'Zürich'"""
    for w in set(_CAPWORD.findall(s)) & _ACC_FIRST.keys():
        for p in _ACC_FIRST[w]:
            if p in s:
                s = re.sub(r'(?<![A-Za-z])%s(?![A-Za-z])' % re.escape(p), ACCENT[p], s)
    s = _LOWER_RX.sub(lambda m: _LOWER[m.group(1)], s)
    return _TYPED_RX.sub(lambda m: TYPED[m.group(1)], s) if typed else s


ACC_FACTS = [(_r, _s, _a) for _r in sorted(MODERN_T) for _s, _a in REL.get(_r, [])
             if accent(_s) != _s or accent(_a) != _a]


def g_accent(rng, test):
    """a fact about a name with accents (the answer gets them in sample())"""
    r, s, a = rng.choice(ACC_FACTS)
    q, a2 = modern_qa(r, s, a, rng, test)
    return q, a2, 'accent'


def accent_ok(q, gen, refs):
    """every accented name of the answer written with its accents"""
    names = [v for v in ACCENT.values() if v in refs[0]]
    return all(v in gen for v in names)


FOREIGN_TEXT = collections.defaultdict(list)
for _line in open(os.path.join(questions.FACTS, 'foreign.lst'), encoding='utf-8'):
    if _line.strip() and not _line.startswith('#'):
        _l, _t = _line.rstrip('\n').split('\t')
        FOREIGN_TEXT[_l].append(_t)
LANGS = sorted(FOREIGN_TEXT)
_SIGN = dict(zip(letters.MARK, letters.SCRIPTS))
_SURE = {'kana': 'Japanese', 'Hangul': 'Korean', 'Greek': 'Greek', 'Hebrew': 'Hebrew', 'Thai': 'Thai'}
_LATIN_LANGS = [l for l in LANGS if not any(c in letters.MARK for c in letters.inner(FOREIGN_TEXT[l][0]))]
_SCRIPT_LANGS = [l for l in LANGS if l not in _LATIN_LANGS]
_ONLY = ['Sorry, I only speak English.', 'Sorry, I only speak English.', "I'm sorry, I only speak English.",
         'Sorry, I only speak English. Can you ask me in English?']
_NAMED = ["Sorry, I don't speak {l}. I only speak English.", "I'm sorry, I don't speak {l}. I only speak English."]
_WRAP_Q = ['what does {x} mean', 'what is {x} in english', 'can you read this: {x}', 'translate {x}',
           'what does this say: {x}', 'what language is {x}', 'what does {x} mean in english']
_WRAP_A = ["Sorry, I only speak English, so I don't know what that means.", "I don't know. I only speak English.",
           "Sorry, I can't read that. I only speak English."]
_WHICH_A = ['That looks like {l}. Sorry, I only speak English.', "It's {l}, I think. I don't speak it, I only speak English."]
_SPEAK_Q = ['do you speak {l}', 'can you speak {l}', 'do you know {l}', 'can you talk in {l}', 'do you understand {l}',
            'are you able to speak {l}']
_SPEAK_YES = ['Yes! English is the only language I speak.', 'Yes, I speak English. It is the only language I know.']
_SPEAK_NO = ['No, sorry. I only speak English.', "No, I don't speak {l}. I only speak English."]
_MANY_Q = ['what languages do you speak', 'how many languages do you speak', 'what language do you speak',
           'do you speak other languages', 'which languages do you know']
_MANY_A = ['I only speak English.', 'Just English.', 'Only English. One language is plenty for a little computer!']
_GREET_AT = sorted(_FOREIGN, key=lambda x: -len(x[0]))


def sure_language(text, latin=False):
    """the language that text in other letters is in for sure, or None; latin: Latin letters
    around it may be English ("what does ... mean")"""
    i = letters.inner(text)
    signs = set(_SIGN[c] for c in i if c in letters.MARK)
    if not signs or (not latin and re.search(r'[A-Za-z]', i)):
        return None
    if 'kana' in signs and signs <= {'kana', 'Han'}:
        return 'Japanese'
    return _SURE.get(signs.pop()) if len(signs) == 1 else None


def _greeted(text):
    """the greeting a Latin text starts with, as written there ('Buenos días'), or None"""
    p = letters.plain(letters.inner(text)).lower()
    for w, _, _, _ in _GREET_AT:
        if p.startswith(w) and not p[len(w):len(w) + 1].isalpha():
            return text[:len(w)][:1].upper() + text[1:len(w)]
    return None


def g_lang(rng, test):
    r = rng.random()
    if r < 0.6:                                           # Bonjour, comment ça va ? / 你好！
        l = rng.choice(LANGS)
        texts = FOREIGN_TEXT[l]
        t = rng.choice(texts[-3:] if test else texts[:-3])
        if not test and rng.random() < 0.1:               # two languages at once
            l2 = rng.choice([x for x in LANGS if x != l])
            t = t + ' ' + rng.choice(FOREIGN_TEXT[l2][:-3])
        lang, hi = sure_language(t), _greeted(t)
        if lang and rng.random() < 0.95:                  # 0.5 in v10, 0.75 in v11: neither named kana or hangul
            a = rng.choice(_NAMED).format(l=lang)
        elif hi and rng.random() < 0.85:                  # 0.6 in v10, which stopped greeting "Bonjour!" back
            a = '%s! %s' % (hi, rng.choice(_ONLY))
        else:
            a = rng.choice(_ONLY)
        if not test and rng.random() < 0.2:
            t = t.rstrip('.!?？！。 ')
        return t, a, 'lang'
    if r < 0.8:                                           # what does 谢谢 mean?
        l = rng.choice(_SCRIPT_LANGS)
        texts = FOREIGN_TEXT[l]
        x = rng.choice(texts[-3:] if test else texts[:-3]).rstrip('.!?？！。؟ ')
        form = _last(_WRAP_Q, rng, test)
        lang = sure_language(x)
        if 'language' in form:
            a = rng.choice(_WHICH_A).format(l=lang) if lang else "I'm not sure. I only speak English."
        else:
            a = rng.choice(_WRAP_A)
        return _gstyle(form.format(x=x), rng, test, '?'), a, 'lang'
    if r < 0.95:                                          # do you speak French?
        l = rng.choice(LANGS + ['English'] * 4)
        q = _gstyle(_last(_SPEAK_Q, rng, test).format(l=l), rng, test, '?', l)
        return q, rng.choice(_SPEAK_YES if l == 'English' else _SPEAK_NO).format(l=l), 'lang'
    return _gstyle(_last(_MANY_Q, rng, test), rng, test, '?'), rng.choice(_MANY_A), 'lang'


_LANG_WORDS = set(LANGS + [x[2] for x in _FOREIGN])


def lang_ok(q, gen):
    """says it only speaks English (yes to English); names no language but the one it is sure of
    or was asked about"""
    g, ql = gen.lower(), q.lower()
    words = set(re.findall(r'[a-z]+', ql))
    if re.search(r'(speak|know|understand|talk in) english', ql):
        return g.startswith('yes') and 'english' in g
    if re.search(r'languages|language do you', ql):
        return 'english' in g and not g.startswith('yes')
    allowed = set(l for l in _LANG_WORDS if l.lower() in words) | {sure_language(q, True), 'English'}
    named = set(l for l in _LANG_WORDS if l in gen)
    return 'english' in g and ('only' in g or 'just' in g) and named <= allowed and not g.startswith('yes')


# ---------------------------------------------------------------- mixture
GENS = [  # name, function, share of the samples
    ('old', None, 0.429),           # everything questions.py makes, in its proportions (one-off facts cut 2026-11-25)
    ('modern', g_modern, 0.228),     # 20%: the biggest table, fewest sightings per fact (v5: ~480)
    ('hand', g_hand, 0.04),
    ('chat', g_chat, 0.03),
    ('body', g_body, 0.025),
    ('names', g_unknown, 0.03),      # "I don't know X" for real and made-up names
    ('detail', g_detail, 0.01),
    ('cantknow', g_cantknow, 0.005),
    ('clock', g_clock, 0.008),
    ('tools', g_tools, 0.002),       # can you use tools? -> proudly: a clock and a calendar
    ('notool', g_notool, 0.0015),    # do you have an internet tool? -> no, only a clock and a calendar
    ('remark', g_remark, 0.016),     # Bob collects stamps. / I got a new TV, it's a Magnavox. -> short, not book talk (0.014 until v7)
    ('greet', g_greet, 0.006),       # hello / how are you / I'm Tom / bye / thanks / sorry / bonjour (v8)
    ('greet2', g_greet2, 0.002),     # how are you? I'm fine, and you? / I'm Tom. ... what is my name? (v8)
    ('jokes', g_jokes, 0.01),        # 200 knock-knock jokes, riddles and jokes: 1,000-2,000 sightings of each turn a 4 h run
    ('inplace', g_inplace, 0.019),   # is X in Y? for cities, parks, mountains
    ('place', g_place, 0.02),
    ('isthere', g_isthere, 0.01),    # is there a Barnes and Noble (or a castle) in Chicago? the asked place said again
    ('know', g_know, 0.0095),
    ('fan', g_fan, 0.005),
    ('accent', g_accent, 0.004),     # v10: who was Pelé? -> the name with its accents (asked with or without)
    ('lang', g_lang, 0.006),         # v10: 你好！ / Bonjour, ça va ? / do you speak French? -> Sorry, I only speak English.
    ('mine', g_mine, 0.004),         # Little's own imaginary 1990s things: a Magnavox TV from Best Buy
    ('faith', g_faith, 0.002),       # religious figures: anything past who they are
    ('modern_rev', g_modern_rev, 0.03),
    ('who_rev', g_who_rev, 0.006),   # who is Harry Potter's clever friend? -> Hermione Granger
    ('story', g_story, 0.04),        # v13: whole TinyStories stories (stories.py); until v12 book paragraphs at 0.05
    ('task', g_task, 0.004),         # v13: write a poem / an email ... -> can't, a large language model can
    ('recipe', g_recipe, 0.003),     # v13: holiday recipes; other dishes known by what they are
    ('talk', g_talk, 0.029),         # 0.052 until v6: plain statements were answered like an old novel
    ('everyday', g_everyday, 0.0045),  # 133 pairs, memorized at 0.01
    ('teens', g_teens, 0.009),         # 221 pairs, memorized at 0.02
    ('assistant', g_assistant, 0.015),  # 0.007 until v6 (~114 sightings each in 4 h), now ~230; everyday questions answered by a helper (assistant_talk.py)
    ('shell', g_shell, 0.01),        # how do I list the hidden files? -> Type: ls -a (v8, facts/shell.lst)
    ('read', g_read, 0.083),          # 0.12 until v6, 0.11 until v7, 0.10 until v8, 0.09 until v9c; the jokes', the greetings', shell's, then v10's accent and lang shares came from here
    ('follow', g_follow, 0.045),     # a question about the answer before it (v8: three turns in a 512-letter context)
    ('ignore', g_ignore, 0.035),     # earlier turns that have nothing to do with the question
    ('dialog', g_dialog, 0.006),
]
if not BOOKS_ALL:
    GENS = [g for g in GENS if g[0] not in ('talk', 'read')]
if not STORIES:
    GENS = [g for g in GENS if g[0] != 'story']
if not ASSIST:
    GENS = [g for g in GENS if g[0] != 'assistant']


BOOKISH = ('story', 'talk', 'read')


# since v11: now and then a word people put around a question ("What's your name, buddy?" -> v10
# "President Hero."), so the network learns that they change nothing
_OPEN = ['so ', 'so, ', 'hey, ', 'hey ', 'ok, ', 'okay, ', 'um, ', 'well, ', 'say, ', 'tell me, ', 'little, ',
         'hey little, ', 'quick question: ', 'and ', 'oh, ', 'alright, ', 'hmm, ', 'by the way, ']
_CLOSE = [', buddy', ', pal', ' then', ', friend', ', little', ' buddy', ', my friend', ', please', ' please', ', dude',
          ', mate', ' anyway', ', by the way']
_LOWER_FIRST = set('what who where when why how is are do does did can could tell name which was were will have has '
                   'give say should would i'.split())
_NO_EXTRA = questions.NO_MISSPELL + ('greet', 'shell', 'lang', 'jokes') + BOOKISH + MULTI_KINDS
EXTRA_P = 0.06


def extra(q, rng):
    m = re.match(r'(.*?)([?!.]*)$', q, re.S)
    body, end = m.group(1), m.group(2)
    if rng.random() < 0.5:
        first = body.split(' ', 1)[0].lower()
        if first in _LOWER_FIRST and first != 'i' and not body.isupper():
            body = body[0].lower() + body[1:]
        o = rng.choice(_OPEN)
        body = (cap(o) if body[:1].isupper() or rng.random() < 0.5 else o) + body
    else:
        body += rng.choice(_CLOSE)
    return body + end


def sample(rng, test=False, kind=None):
    while True:
        if kind:
            name, fn = kind, dict((g[0], g[1]) for g in GENS)[kind]
        else:
            name, fn, _ = rng.choices(GENS, weights=[g[2] for g in GENS])[0]
        if name == 'old':
            q, a, k = questions.sample(rng, test)
            if not test and q and k not in _NO_EXTRA and rng.random() < EXTRA_P:
                q = extra(q, rng)
            return q, a, k
        q, a, k = fn(rng, test)
        if q is None:
            return q, a, k
        if name not in BOOKISH:
            a = accent(a)
        if name in MULTI_KINDS:                  # turns before the question: checked by _fit()
            turns = q.split('\n')               # q1, a1, q2, a2, ..., the question: Little's answers accented
            q = '\n'.join(accent(t) if i % 2 else t for i, t in enumerate(turns))
            last = q.rsplit('\n', 1)[-1]
            if len(last) <= MAXQ and inside(q.replace('\n', '') + a):
                return q, a, k
            continue
        if not test and name not in questions.NO_MISSPELL + ('greet', 'shell', 'lang') and rng.random() < questions.MISSPELL:
            q = questions.misspell(q, rng)
        if name in ('modern', 'modern_rev', 'who_rev', 'hand', 'names', 'detail', 'inplace', 'place', 'isthere', 'mine'):
            q = style(q, rng, test)
        elif name in ('cantknow', 'clock', 'tools', 'notool', 'body', 'chat', 'faith', 'assistant', 'shell'):
            q = style(q, rng, test, typos=False)
        if not test and name not in _NO_EXTRA and rng.random() < EXTRA_P:
            q = extra(q, rng)
        if not test and rng.random() < 0.4:      # names typed with their accents, or (as most do) without
            q = accent(q, typed=rng.random() < 0.5)
        q = letters.inner(q)
        room = READ_LEN + 1 if name in WHOLE_WINDOW else CTX
        if len(q) <= MAXQ and len(q) + len(a) + 2 <= room and inside(q + a):
            return q, a, k



def inside(s):
    """only letters the network has (no line ends)"""
    return all(c in letters.TOKEN and c != '\n' for c in s)


def _echoed(a, q):
    """the longest run of the answer's words that the question has too: the name"""
    w, ql, best = a.rstrip('.').split(), ' %s ' % q.lower().strip('?!. '), ''
    for i in range(len(w)):
        for j in range(i + 1, len(w) + 1):
            x = ' '.join(w[i:j]).strip('.,')
            if len(x) > len(best) and ' %s ' % x.lower() in ql and x[:1].isupper():
                best = x
    return best


def eval_set(n_per_kind=60, seed=321):
    """(question, [answers], kind), test phrasings and held-out names only. For 'names' the
    second answer is the bare name, which a right answer must repeat."""
    rng = random.Random(seed)
    out, seen = [], set()
    have = set(g[0] for g in GENS)
    for name in ('modern', 'modern_rev', 'who_rev', 'hand', 'names', 'detail', 'cantknow', 'clock', 'tools', 'notool', 'jokes', 'remark', 'body', 'inplace', 'place', 'isthere', 'know', 'fan', 'faith', 'follow', 'ignore', 'greet', 'greet2', 'shell', 'accent', 'lang', 'story', 'task', 'recipe'):
        if name not in have:
            continue
        want = n_per_kind * 3 if name == 'modern' else n_per_kind * 2 if name == 'shell' else n_per_kind // 2 if name in ('cantknow', 'greet2') else n_per_kind
        tries = 0
        while sum(1 for o in out if o[2] == name) < want and tries < want * 50:
            tries += 1
            q, a, k = sample(rng, True, name)
            if q.lower() not in seen:
                seen.add(q.lower())
                refs = [a]
                if name == 'clock':                  # any answer of its template is right
                    refs = next(c[2] for c in CLOCK if any(
                        re.fullmatch(re.escape(x).replace(re.escape('{C}'), '.+'), a) for x in c[2]))
                if name == 'names':
                    refs.append(_echoed(a, q))
                if name == 'isthere':                # the asked place, which a right answer repeats
                    refs.append(ISTHERE_PLACE[a])
                if name in ('greet', 'greet2'):       # the kind of turn, and a word the reply must say
                    refs += list(GREET_INFO[(q, a)])
                if name == 'story':                  # the topic and mood asked for
                    refs += list(STORY_INFO[q])
                if name == 'recipe':                 # the dish, which the answer must name
                    refs.append(RECIPE_NAME[q])
                if name == 'task':                   # what was asked for
                    refs.append(TASK_WORD[q])
                out.append((q, refs, name))
    return out


if __name__ == '__main__':
    set_context(512)                             # as the released network
    rng = random.Random(1)
    print('modern relations:', {r: len(REL[r]) for r in MODERN})
    print('books: %d for training, %d for testing; talk pairs %d; stories %d, %d topics asked' %
          (len(TRAIN_BOOKS), len(TEST_BOOKS), len(IDX[False]), len(STORIES), len(STORY_TOPICS[False])))
    c, lens = collections.Counter(), []
    for _ in range(20000):
        q, a, k = sample(rng)
        c[k] += 1
        lens.append(len(a) + 1 if q is None else len(q) + len(a) + 2)
    print('mix:', dict(c))
    social = [(b, i) for b, i in IDX[False] if SOCIAL_RX.match(speech(TRAIN_BOOKS[b][1][i]))]
    print('book talk pairs left out as greetings: %d of %d, e.g. %s' % (len(social), len(IDX[False]), ' | '.join(
        speech(TRAIN_BOOKS[b][1][i]) for b, i in random.Random(2).sample(social, 12))))
    print('mean length %.1f, max %d' % (sum(lens) / len(lens), max(lens)))
    for name, _, _ in GENS:
        for t in (False, True):
            for _ in range(3 if name in ('modern', 'talk', 'story') else 1):
                q, a, _ = sample(rng, t, name)
                print('  %-10s %-5s %-60s -> %s' % (name, 'TEST' if t else '', q, a[:150]))
