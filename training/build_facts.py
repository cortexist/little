"""Build the fact tables that come from public data, only from sources in
the public domain or under CC0:

  Wikidata (CC0)                  languages, money, people's names, internet
                                  domains, element symbols and numbers, and
                                  the modern-knowledge tables in modern.tsv
  Natural Earth (public domain)   land borders and world regions

  python3 build_facts.py fetch     download into sources/ (cached; delete a
                                   file there to fetch it again)
  python3 build_facts.py build     write facts/geo2.tsv, geo3.tsv,
                                   elements.tsv and modern.tsv

Which countries are landlocked, and the kind and state of each element,
are written out below by hand."""
import collections
import io
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import dbf

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'sources')
WD = os.path.join(SRC, 'wikidata')
NE = os.path.join(SRC, 'naturalearth')
FACTS = os.path.join(HERE, 'facts')
AGENT = 'little-facts/1.0 (small training-data builder)'
# QLever (University of Freiburg) answers Wikidata queries that scan every
# item far faster than query.wikidata.org, whose 60 s limit they exceed.
ENDPOINT = 'https://qlever.dev/api/wikidata'
PREFIXES = ''.join('PREFIX %s: <%s>\n' % kv for kv in [
    ('wd', 'http://www.wikidata.org/entity/'), ('wdt', 'http://www.wikidata.org/prop/direct/'),
    ('p', 'http://www.wikidata.org/prop/'), ('ps', 'http://www.wikidata.org/prop/statement/'),
    ('psv', 'http://www.wikidata.org/prop/statement/value/'), ('pq', 'http://www.wikidata.org/prop/qualifier/'),
    ('wikibase', 'http://wikiba.se/ontology#'), ('rdfs', 'http://www.w3.org/2000/01/rdf-schema#'),
    ('schema', 'http://schema.org/')])


def L(v):
    """the English label of ?v, as ?vLabel"""
    return '?%s rdfs:label ?%sLabel . FILTER(lang(?%sLabel) = "en")' % (v, v, v)


def DESC(v):
    return 'OPTIONAL { ?%s schema:description ?%sDescription . FILTER(lang(?%sDescription) = "en") }' % (v, v, v)


STATE = '?c wdt:P31 wd:Q3624078 . FILTER NOT EXISTS { ?c wdt:P576 ?gone }'

# ---------------------------------------------------------------- queries
QUERIES = {
    'countries': 'SELECT ?c ?cLabel ?iso3 WHERE { %s OPTIONAL { ?c wdt:P298 ?iso3 } %s }' % (STATE, L('c')),
    'languages': 'SELECT ?c ?xLabel WHERE { %s ?c wdt:P37 ?x . %s }' % (STATE, L('x')),
    'currencies': 'SELECT ?c ?xLabel WHERE { %s ?c p:P38 ?st . ?st ps:P38 ?x . '
                  'FILTER NOT EXISTS { ?st pq:P582 ?end } %s }' % (STATE, L('x')),
    'demonyms': 'SELECT ?c ?d WHERE { %s ?c wdt:P1549 ?d . FILTER(lang(?d) = "en") }' % STATE,
    'domains': 'SELECT ?c ?xLabel WHERE { %s ?c wdt:P78 ?x . %s }' % (STATE, L('x')),
    'elements': 'SELECT ?e ?eLabel ?sym ?num WHERE { ?e wdt:P31 wd:Q11344 ; wdt:P246 ?sym ; wdt:P1086 ?num . %s }'
                % L('e'),
    'people': 'SELECT ?p ?pLabel ?pDescription ?born ?died ?n WHERE { ?p wdt:P31 wd:Q5 ; wikibase:sitelinks ?n . '
              'FILTER(?n >= 100) %s %s OPTIONAL { ?p wdt:P569 ?born } OPTIONAL { ?p wdt:P570 ?died } }'
              % (L('p'), DESC('p')),
    'things': 'SELECT ?x ?xLabel ?xDescription ?n WHERE { ?x wikibase:sitelinks ?n . FILTER(?n >= 180) '
              'FILTER NOT EXISTS { ?x wdt:P31 wd:Q5 } %s %s }' % (L('x'), DESC('x')),
    'inventions': 'SELECT ?x ?xLabel ?wLabel ?n ?kind WHERE { ?x wdt:P61 ?w ; wikibase:sitelinks ?n . '
                  'FILTER(?n >= 40) OPTIONAL { { ?x wdt:P31 ?kind } UNION { ?x wdt:P279 ?kind } } %s %s }'
                  % (L('x'), L('w')),
    # chemistry, particles, theories, diseases, living things: these are discovered, not invented
    'science_kinds': 'SELECT DISTINCT ?k WHERE { VALUES ?root { wd:Q11173 wd:Q79529 wd:Q43116 wd:Q17737 '
                     'wd:Q65943 wd:Q12136 wd:Q16521 wd:Q7187 wd:Q8054 wd:Q2996394 wd:Q11344 } '
                     '?k wdt:P279* ?root }',
    'companies': 'SELECT ?x ?xLabel ?fLabel ?start ?n WHERE { ?x wdt:P31/wdt:P279* wd:Q4830453 ; '
                 'wikibase:sitelinks ?n . FILTER(?n >= 70) %s OPTIONAL { ?x wdt:P112 ?f . %s } '
                 'OPTIONAL { ?x wdt:P571 ?start } }' % (L('x'), L('f')),
    'books': 'SELECT ?x ?xLabel ?aLabel ?n WHERE { ?x wdt:P50 ?a ; wikibase:sitelinks ?n . FILTER(?n >= 50) %s %s }'
             % (L('x'), L('a')),
    'films': 'SELECT ?x ?xLabel ?dLabel ?date ?n WHERE { ?x wdt:P31 wd:Q11424 ; wikibase:sitelinks ?n . '
             'FILTER(?n >= 70) %s OPTIONAL { ?x wdt:P57 ?d . %s } OPTIONAL { ?x wdt:P577 ?date } }'
             % (L('x'), L('d')),
    'paintings': 'SELECT ?x ?xLabel ?aLabel ?n WHERE { ?x wdt:P31 wd:Q3305213 ; wdt:P170 ?a ; '
                 'wikibase:sitelinks ?n . FILTER(?n >= 35) %s %s }' % (L('x'), L('a')),
    'cities': 'SELECT ?x ?xLabel ?c ?pop ?n WHERE { ?x wdt:P31/wdt:P279* wd:Q515 ; wdt:P17 ?c ; '
              'wdt:P1082 ?pop ; wikibase:sitelinks ?n . FILTER(?n >= 60 && ?pop >= 300000) %s }' % L('x'),
    'mountains': 'SELECT ?x ?xLabel ?h ?c ?n WHERE { ?x wdt:P31 wd:Q8502 ; wikibase:sitelinks ?n . '
                 'FILTER(?n >= 45) ?x p:P2044 ?st . ?st psv:P2044 ?v . ?v wikibase:quantityAmount ?h ; '
                 'wikibase:quantityUnit wd:Q11573 . OPTIONAL { ?x wdt:P17 ?c } %s }' % L('x'),
    'rivers': 'SELECT ?x ?xLabel ?km ?mLabel ?n WHERE { ?x wdt:P31 wd:Q4022 ; wikibase:sitelinks ?n . '
              'FILTER(?n >= 55) %s OPTIONAL { ?x p:P2043 ?st . ?st psv:P2043 ?v . ?v wikibase:quantityAmount ?km ; '
              'wikibase:quantityUnit wd:Q828224 } OPTIONAL { ?x wdt:P403 ?m . %s } }' % (L('x'), L('m')),
    'moons': 'SELECT ?x ?xLabel ?pLabel ?n WHERE { ?x wdt:P31/wdt:P279* wd:Q2537 ; wdt:P397 ?p ; '
             'wikibase:sitelinks ?n . '
             'FILTER(?n >= 25) %s %s }' % (L('x'), L('p')),
    'worldcups': 'SELECT ?x ?xLabel ?wLabel ?date WHERE { { ?x wdt:P3450 wd:Q19317 } UNION '
                 '{ ?x wdt:P3450 wd:Q176883 } ?x wdt:P1346 ?w . OPTIONAL { ?x wdt:P585 ?date } %s %s }'
                 % (L('x'), L('w')),
    'olympics': 'SELECT ?x ?xLabel ?cityLabel ?c WHERE { { ?x wdt:P3450 wd:Q159821 } UNION '
                '{ ?x wdt:P3450 wd:Q82414 } ?x wdt:P276 ?city . ?city wdt:P17 ?c . %s %s }' % (L('x'), L('city')),
    'sky_kinds': 'SELECT DISTINCT ?k WHERE { ?k wdt:P279* wd:Q6999 }',
}
NE_FILES = ['ne_10m_admin_0_countries', 'ne_10m_admin_0_boundary_lines_land']


def fetch():
    os.makedirs(WD, exist_ok=True)
    os.makedirs(NE, exist_ok=True)
    for name, q in QUERIES.items():
        path = os.path.join(WD, name + '.json')
        if os.path.exists(path):
            continue
        print('wikidata', name, flush=True)
        url = ENDPOINT + '?' + urllib.parse.urlencode({'query': PREFIXES + q})
        req = urllib.request.Request(url, headers={'Accept': 'application/sparql-results+json', 'User-Agent': AGENT})
        for attempt in range(6):
            try:
                data = urllib.request.urlopen(req, timeout=600).read()
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                    raise
                print('  %d, waiting' % e.code, flush=True)
                time.sleep(30 * (attempt + 1))
        json.loads(data)
        open(path, 'wb').write(data)
        time.sleep(5)
    for name in NE_FILES:
        if os.path.exists(os.path.join(NE, name + '.dbf')):
            continue
        print('natural earth', name, flush=True)
        url = 'https://naciscdn.org/naturalearth/10m/cultural/%s.zip' % name
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(
            urllib.request.Request(url, headers={'User-Agent': AGENT}), timeout=600).read()))
        open(os.path.join(NE, name + '.dbf'), 'wb').write(z.read(name + '.dbf'))


# ---------------------------------------------------------------- helpers
ASCII = {'ß': 'ss', 'æ': 'ae', 'Æ': 'Ae', 'ø': 'o', 'Ø': 'O', 'ł': 'l', 'Ł': 'L', 'đ': 'd', 'Đ': 'D', 'ð': 'd',
         'þ': 'th', 'œ': 'oe', 'Œ': 'Oe', 'ı': 'i', '‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-',
         '‐': '-', '−': '-', '…': '...', '×': 'x', '·': '-', ' ': ' '}


def ascii(s):
    s = ''.join(ASCII.get(ch, ch) for ch in s)
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r'\s+', ' ', s).strip()
    return s if all(32 <= ord(ch) <= 126 for ch in s) else None


def rows(name):
    out = []
    for b in json.load(open(os.path.join(WD, name + '.json')))['results']['bindings']:
        out.append({k: v['value'].replace('http://www.wikidata.org/entity/', '') for k, v in b.items()})
    return out


def is_qid(s):
    return re.fullmatch(r'Q\d+', s or '') is not None


def year(date):
    m = re.match(r'(-?)(\d+)-', date or '')
    if not m or m.group(1):
        return None
    return int(m.group(2))


def list_and(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def thousands(n):
    return '{:,}'.format(int(round(n)))


# Names as in facts/geo.tsv where Wikidata's labels differ
RENAME = {"People's Republic of China": 'China', 'Republic of the Congo': 'Congo', 'Czech Republic': 'Czechia',
          'Democratic Republic of the Congo': 'DR Congo', 'Kingdom of Denmark': 'Denmark', 'The Bahamas': 'Bahamas',
          'The Gambia': 'Gambia', 'Federated States of Micronesia': 'Micronesia',
          'Kingdom of the Netherlands': 'Netherlands', 'São Tomé and Príncipe': 'Sao Tome and Principe'}

# Landlocked countries (written for this project)
LANDLOCKED = set('''Afghanistan Andorra Armenia Austria Azerbaijan Belarus Bhutan Bolivia Botswana
Burkina_Faso Burundi Central_African_Republic Chad Czechia Eswatini Ethiopia Hungary Kazakhstan Kosovo
Kyrgyzstan Laos Lesotho Liechtenstein Luxembourg Malawi Mali Moldova Mongolia Nepal Niger North_Macedonia
Paraguay Rwanda San_Marino Serbia Slovakia South_Sudan Switzerland Tajikistan Turkmenistan Uganda Uzbekistan
Vatican_City Zambia Zimbabwe'''.replace('_', ' ').split())

# Element kinds and states at room temperature (written for this project)
NOBLE = {2, 10, 18, 36, 54, 86}
NONMETAL = {1, 6, 7, 8, 9, 15, 16, 17, 34, 35, 53}
METALLOID = {5, 14, 32, 33, 51, 52, 85}
GAS = {1, 2, 7, 8, 9, 10, 17, 18, 36, 54, 86}
LIQUID = {35, 80}


def countries():
    """qid -> canonical name, for the countries in facts/geo.tsv"""
    names = set(l.split('\t')[1] for l in open(os.path.join(FACTS, 'geo.tsv')))
    out, iso3 = {}, {}
    for r in rows('countries'):
        n = RENAME.get(r['cLabel'], r['cLabel'])
        if n in names:
            out[r['c']] = n
            if r.get('iso3'):
                iso3[r['iso3']] = n
    missing = names - set(out.values())
    if missing:
        print('countries not found in Wikidata:', sorted(missing))
    return out, iso3


# ---------------------------------------------------------------- build
def build_geo(cq, iso3, out):
    by = collections.defaultdict(lambda: collections.defaultdict(set))
    for rel, name, key in (('language', 'languages', 'xLabel'), ('currency', 'currencies', 'xLabel'),
                           ('people', 'demonyms', 'd'), ('domain', 'domains', 'xLabel')):
        for r in rows(name):
            if r['c'] in cq:
                v = ascii(r[key])
                if v and not is_qid(v):
                    by[rel][cq[r['c']]].add(v)
    geo2, geo3 = [], []
    for c in sorted(set(cq.values())):
        langs = sorted(by['language'][c], key=lambda x: (len(x), x))[:4]
        if langs:
            geo2.append(('language', c, list_and(sorted(langs))))
        curs = sorted(by['currency'][c])
        if curs:
            geo2.append(('currency', c, ' and '.join(curs[:2])))
        dem = sorted(by['people'][c], key=lambda x: (len(x), x))
        if dem:
            geo2.append(('people', c, dem[0]))
        geo2.append(('landlocked', c, 'yes' if c in LANDLOCKED else 'no'))
        doms = sorted(d for d in by['domain'][c] if re.fullmatch(r'\.[a-z]{2}', d))
        if doms:
            geo3.append(('domain', c, doms[0]))

    ne = dbf.read(os.path.join(NE, 'ne_10m_admin_0_countries.dbf'))
    names = set(cq.values())
    a3 = {}
    for r in ne:
        n = iso3.get(r['ISO_A3_EH']) or iso3.get(r['ADM0_A3']) or \
            next((x for x in (r['ADMIN'], r['NAME'], r['NAME_LONG']) if x in names), None)
        if n:
            a3[r['ADM0_A3']] = n
    region = {}
    for r in ne:
        n = a3.get(r['ADM0_A3'])
        if n and r['TYPE'] in ('Sovereign country', 'Country', 'Sovereignty', 'Disputed') and n not in region:
            region[n] = r['SUBREGION']
    borders = collections.defaultdict(set)
    for r in dbf.read(os.path.join(NE, 'ne_10m_admin_0_boundary_lines_land.dbf')):
        a, b = a3.get(r['ADM0_A3_L']), a3.get(r['ADM0_A3_R'])
        if a and b and a != b:
            borders[a].add(b)
            borders[b].add(a)
    for c in sorted(set(cq.values())):
        if c in region:
            geo3.append(('subregion', c, region[c]))
        geo3.append(('borders', c, '|'.join(sorted(borders[c])) or '-'))
    missing = sorted(set(cq.values()) - set(region))
    if missing:
        print('no Natural Earth region for:', missing)
    out['geo2.tsv'], out['geo3.tsv'] = geo2, geo3


def build_elements(out):
    el = []
    for r in sorted(rows('elements'), key=lambda r: float(r['num'])):
        z, name = int(float(r['num'])), ascii(r['eLabel']).capitalize()
        if z > 118:
            continue
        kind = ('a noble gas' if z in NOBLE else 'a nonmetal' if z in NONMETAL else
                'a metalloid' if z in METALLOID else 'a metal')
        phase = 'gas' if z in GAS else 'liquid' if z in LIQUID else 'solid'
        el += [('symbol', name, r['sym']), ('atomic', name, str(z)), ('kind', name, kind)]
        if z <= 100:
            el.append(('phase', name, phase))
    out['elements.tsv'] = el


PLACE = re.compile(r'\b(town|village|commune|municipality|settlement|voivodeship|county|district|'
                   r'prefecture|province of|gmina|comune|raion|oblast)\b', re.I)
RELIGIOUS = re.compile(r'^(Book of|Gospel|Epistle|First Book|Second Book|.* Sutra$)')


def team(s):
    return re.sub(r"( men's| women's)? national( association)? football team$", '', s)


def clean_desc(d):
    d = ascii(re.sub(r'\s*\([^)]*\)', '', d or ''))
    if not d or len(d) > 90 or 'Wikimedia' in d or 'disambiguation' in d:
        return None
    return d.rstrip('.,; ')


def build_modern(cq, out):
    m = []
    seen = set()

    def add(rel, s, a):
        s, a = ascii(s or ''), ascii(a or '')
        if not s or not a or is_qid(s) or is_qid(a) or len(s) > 60 or len(a) > 100 or (rel, s) in seen:
            return
        seen.add((rel, s))
        m.append((rel, s, a))

    # people: a short description, born, died
    best = {}
    for r in rows('people'):
        if r['p'] not in best or int(r['n']) > int(best[r['p']]['n']):
            best[r['p']] = r
    for r in sorted(best.values(), key=lambda r: -int(r['n'])):
        d = clean_desc(r.get('pDescription'))
        b, dd = year(r.get('born')), year(r.get('died'))
        if d:
            add('who_was' if dd else 'who_is', r['pLabel'], d)
        if b and b > 0:
            add('born', r['pLabel'], str(b))
        if dd and dd > 0:
            add('died', r['pLabel'], str(dd))

    # famous things: what is X
    for r in sorted(rows('things'), key=lambda r: -int(r['n'])):
        d = clean_desc(r.get('xDescription'))
        lab = r.get('xLabel', '')
        if d and not re.match(r'^\d', lab) and ':' not in lab and not PLACE.search(d) and 'year' not in d and 'calendar' not in d:
            add('what_is', lab, d)

    # inventions and discoveries; of things in the sky only the famous ones
    sky = set(r['k'] for r in rows('sky_kinds'))
    science = set(r['k'] for r in rows('science_kinds'))
    found, kinds, links = collections.defaultdict(set), collections.defaultdict(set), {}
    for r in rows('inventions'):
        found[r['xLabel']].add(r['wLabel'])
        kinds[r['xLabel']].add(r.get('kind'))
        links[r['xLabel']] = int(r['n'])
    for thing, who in sorted(found.items(), key=lambda kv: -links[kv[0]]):
        who = [w for w in who if not is_qid(w)]
        in_sky = bool(kinds[thing] & sky)
        if not who or len(who) > 3 or 'Q5' in kinds[thing] or re.match(r'^\d|^(NGC|IC|Messier|HD|Gliese) ', thing):
            continue
        if in_sky and links[thing] < 80:
            continue
        add('discovered' if in_sky or kinds[thing] & science else 'invented', thing, list_and(sorted(who)))

    # companies
    comp = collections.defaultdict(lambda: [set(), None])
    for r in rows('companies'):
        c = comp[r['xLabel']]
        if r.get('fLabel'):
            c[0].add(r['fLabel'])
        y = year(r.get('start'))
        if y and (c[1] is None or y < c[1]):
            c[1] = y
    for name, (fs, y) in comp.items():
        fs = [f for f in fs if not is_qid(f)]
        if fs and len(fs) <= 3:
            add('founded_by', name, list_and(sorted(fs)))
        if y:
            add('founded_in', name, str(y))

    for rel, name, key in (('wrote', 'books', 'aLabel'), ('painted', 'paintings', 'aLabel')):
        who = collections.defaultdict(set)
        for r in rows(name):
            who[r['xLabel']].add(r[key])
        for x, ws in who.items():
            ws = [w for w in ws if not is_qid(w)]
            if RELIGIOUS.match(x):
                continue
            if ws and len(ws) <= 2:
                add(rel, x, list_and(sorted(ws)))

    films = collections.defaultdict(lambda: [set(), None])
    for r in rows('films'):
        f = films[r['xLabel']]
        if r.get('dLabel'):
            f[0].add(r['dLabel'])
        y = year(r.get('date'))
        if y and (f[1] is None or y < f[1]):
            f[1] = y
    for name, (ds, y) in films.items():
        ds = [d for d in ds if not is_qid(d)]
        if ds and len(ds) <= 2:
            add('directed', name, list_and(sorted(ds)))
        if y:
            add('film_year', name, str(y))

    for r in sorted(rows('cities'), key=lambda r: -float(r['pop'])):
        if r['c'] in cq:
            add('city_country', r['xLabel'], cq[r['c']])

    for r in sorted(rows('mountains'), key=lambda r: -int(r['n'])):
        add('height', r['xLabel'], thousands(float(r['h'])) + ' metres')
        if r.get('c') in cq:
            add('mountain_country', r['xLabel'], cq[r['c']])

    for r in sorted(rows('rivers'), key=lambda r: -int(r['n'])):
        if r.get('km'):
            add('length', r['xLabel'], 'about ' + thousands(float(r['km'])) + ' kilometres')
        if r.get('mLabel'):
            add('flows_into', r['xLabel'], r['mLabel'])

    for r in rows('moons'):
        if not re.search(r'[\d/]', r['xLabel']):
            add('moon_of', r['xLabel'], r['pLabel'])

    for r in rows('worldcups'):
        add('world_cup', r['xLabel'], RENAME.get(team(r['wLabel']), team(r['wLabel'])))
    venue = re.compile(r'Stadium|Stadion|Arena|Park|Centre|Center|Hall|Palace')
    for r in sorted(rows('olympics'), key=lambda r: (bool(venue.search(r['cityLabel'])), len(r['cityLabel']))):
        if r['c'] in cq:
            add('olympics', r['xLabel'], r['cityLabel'] + ', ' + cq[r['c']])
    out['modern.tsv'] = m


def build():
    cq, iso3 = countries()
    out = {}
    build_geo(cq, iso3, out)
    build_elements(out)
    build_modern(cq, out)
    for name, lines in out.items():
        with open(os.path.join(FACTS, name), 'w') as f:
            for r, s, a in lines:
                assert '\t' not in s + a and '\n' not in s + a
                f.write('%s\t%s\t%s\n' % (r, s, a))
        c = collections.Counter(r for r, _, _ in lines)
        print('%-13s %5d  %s' % (name, len(lines), ' '.join('%s %d' % kv for kv in sorted(c.items()))))


if __name__ == '__main__':
    {'fetch': fetch, 'build': build}[sys.argv[1]]()
