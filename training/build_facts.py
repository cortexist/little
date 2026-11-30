"""Build the fact tables that come from public data, only from sources in
the public domain or under CC0:

  Wikidata (CC0)                  languages, money, people's names, internet
                                  domains, element symbols and numbers, and
                                  the modern-knowledge tables in modern.tsv
  Natural Earth (public domain)   land borders and world regions
  U.S. Census Bureau (public      U.S. cities and towns of 40,000 people or more
  domain)                         and their states

  python3 build_facts.py fetch     download into sources/ (cached; delete a
                                   file there to fetch it again)
  python3 build_facts.py build     write facts/geo2.tsv, geo3.tsv,
                                   elements.tsv and modern.tsv (also: cities
                                   of the U.S. states, brands and stores,
                                   parks, zoos, gardens and volcanoes)

  python3 build_facts.py unknown   write facts/unknown.lst: real names (people,
                                   towns, companies, films, books, mountains,
                                   rivers) that are in none of the tables,
                                   for the "I don't know" training

Which countries are landlocked, and the kind and state of each element,
are written out below by hand."""
import collections
import csv
import hashlib
import io
import json
import random
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dbf  # noqa: E402
import places  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'sources')
WD = os.path.join(SRC, 'wikidata')
NE = os.path.join(SRC, 'naturalearth')
CENSUS = os.path.join(SRC, 'census', 'sub-est2024.csv')
CENSUS_URL = 'https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/cities/totals/sub-est2024.csv'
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
    # he or she, for follow-up questions ("who wrote Hamlet?" ... "when was he born?")
    'people_sex': 'SELECT ?p ?sex WHERE { ?p wdt:P31 wd:Q5 ; wikibase:sitelinks ?n ; wdt:P21 ?sex . FILTER(?n >= 100) }',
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
              'wdt:P1082 ?pop ; wikibase:sitelinks ?n . FILTER(?n >= 30 && ?pop >= 200000) %s }' % L('x'),
    # census-designated places (Arlington VA, Columbia MD, Metairie): towns with no city government,
    # which the Census city file leaves out
    'us_cdps': 'SELECT ?x ?xLabel ?stLabel ?pop ?coLabel WHERE { ?x wdt:P31 wd:Q498162 ; wdt:P1082 ?pop ; wdt:P131+ ?st . '
               '?st wdt:P31 wd:Q35657 . FILTER(?pop >= 40000) %s %s OPTIONAL { ?x wdt:P131 ?co . %s } }'
               % (L('x'), L('st'), L('co')),
    # stores, restaurants and food brands: what they are
    'brands': 'SELECT ?x ?xLabel ?xDescription ?n WHERE { VALUES ?kl { "food brand"@en "supermarket chain"@en '
              '"retail chain"@en "warehouse club chain"@en "fast food restaurant chain"@en "drink brand"@en '
              '"department store chain"@en "restaurant chain"@en "convenience store chain"@en "snack brand"@en '
              '"candy brand"@en "cereal brand"@en "toy brand"@en "clothing brand"@en "beverage brand"@en } '
              '?k rdfs:label ?kl . ?x wdt:P31 ?k ; wikibase:sitelinks ?n . FILTER(?n >= 12) %s %s }' % (L('x'), DESC('x')),
    # companies that no longer exist (stores, restaurants, publishers), with the year they closed
    'gone': 'SELECT ?x ?xLabel ?xDescription ?end ?n WHERE { VALUES ?kl { "retail chain"@en "department store chain"@en '
            '"supermarket chain"@en "bookstore chain"@en "electronics retailer"@en "toy retailer"@en "restaurant chain"@en '
            '"fast food restaurant chain"@en "discount store"@en "video rental"@en "retail company"@en "bookstore"@en } '
            '?k rdfs:label ?kl . ?x wdt:P31 ?k ; wdt:P576 ?end ; wikibase:sitelinks ?n . FILTER(?n >= 8) %s %s }' % (L('x'), DESC('x')),
    # parks, zoos and gardens in the United States, with their state
    'places': 'SELECT ?x ?xLabel ?xDescription ?kLabel ?stLabel ?n WHERE { VALUES ?k { wd:Q46169 wd:Q43501 wd:Q167346 wd:Q875157 wd:Q22698 '
              'wd:Q1329623 wd:Q2281788 wd:Q33506 wd:Q570116 } ?x wdt:P31 ?k ; wdt:P131+ ?st ; wikibase:sitelinks ?n . '
              '?st wdt:P31 wd:Q35657 . FILTER(?n >= 5) %s %s %s %s }' % (L('x'), DESC('x'), L('st'), L('k')),
    'volcanoes': 'SELECT ?x ?xLabel ?c ?n WHERE { ?x wdt:P31/wdt:P279* wd:Q8072 ; wdt:P17 ?c ; '
                 'wikibase:sitelinks ?n . FILTER(?n >= 25) %s }' % L('x'),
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
    # fictional and legendary characters known in 20 languages or more (facts/everyday.tsv has
    # the most famous ones by hand, with shorter descriptions)
    'characters': 'SELECT ?x ?xLabel ?xDescription ?n WHERE { ?x wdt:P31/wdt:P279* wd:Q95074 ; wikibase:sitelinks ?n . '
                  'FILTER(?n >= 20) %s %s }' % (L('x'), DESC('x')),
    'sky_kinds': 'SELECT DISTINCT ?k WHERE { ?k wdt:P279* wd:Q6999 }',
    # real names that stay out of the facts: the network is taught to say "I don't know" for them
    # (mix.py g_unknown). They are less famous than the ones above: fewer Wikipedia languages, fewer people.
    'unknown_people': 'SELECT ?x ?xLabel WHERE { ?x wdt:P31 wd:Q5 ; wikibase:sitelinks ?n . '
                      'FILTER(?n >= 18 && ?n < 100) %s }' % L('x'),
    'unknown_cities': 'SELECT ?x ?xLabel WHERE { ?x wdt:P31/wdt:P279* wd:Q515 ; wdt:P1082 ?pop ; '
                      'wikibase:sitelinks ?n . FILTER(?n >= 5 && ?pop < 200000 && ?pop >= 5000) %s }' % L('x'),
    'unknown_us': 'SELECT ?x ?xLabel WHERE { ?x wdt:P31 wd:Q1093829 ; wdt:P1082 ?pop . '
                  'FILTER(?pop < 50000 && ?pop >= 2000) %s }' % L('x'),
    'unknown_companies': 'SELECT ?x ?xLabel WHERE { ?x wdt:P31/wdt:P279* wd:Q4830453 ; wikibase:sitelinks ?n . '
                         'FILTER(?n >= 6 && ?n < 70) %s }' % L('x'),
    'unknown_films': 'SELECT ?x ?xLabel WHERE { ?x wdt:P31 wd:Q11424 ; wikibase:sitelinks ?n . '
                     'FILTER(?n >= 12 && ?n < 70) %s }' % L('x'),
    'unknown_books': 'SELECT ?x ?xLabel WHERE { ?x wdt:P50 ?a ; wikibase:sitelinks ?n . '
                     'FILTER(?n >= 8 && ?n < 50) %s }' % L('x'),
    'unknown_mountains': 'SELECT ?x ?xLabel WHERE { ?x wdt:P31 wd:Q8502 ; wikibase:sitelinks ?n . '
                         'FILTER(?n >= 6 && ?n < 45) %s }' % L('x'),
    'unknown_rivers': 'SELECT ?x ?xLabel WHERE { ?x wdt:P31 wd:Q4022 ; wikibase:sitelinks ?n . '
                      'FILTER(?n >= 6 && ?n < 55) %s }' % L('x'),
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
    if not os.path.exists(CENSUS):
        print('census cities', flush=True)
        os.makedirs(os.path.dirname(CENSUS), exist_ok=True)
        data = urllib.request.urlopen(urllib.request.Request(CENSUS_URL, headers={'User-Agent': AGENT}), timeout=600).read()
        if not data.startswith(b'SUMLEV,'):
            sys.exit('census: not the city population file')
        open(CENSUS, 'wb').write(data)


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


# Little's weights hold only so many facts, and each one needs hundreds of sightings in training
# to stick, so the less known subjects are left out (sitelinks: how many Wikipedias have the
# article). People and cities left out become "I don't know" names in unknown.lst.
MIN_LINKS = {'people': 0, 'things': 0, 'characters': 0, 'cities': 70, 'places': 10, 'inventions': 60}


def popular(source, r):
    return int(float(r.get('n') or 0)) >= MIN_LINKS.get(source, 0)


def dropped():
    """(kind, name) of the people and cities below MIN_LINKS, for unknown.lst"""
    out = set()
    for source, kind, key in (('people', 'person', 'pLabel'), ('cities', 'city', 'xLabel')):
        best = {}
        for r in rows(source):
            best[r[key]] = max(best.get(r[key], 0), int(float(r.get('n') or 0)))
        out.update((kind, ascii(k)) for k, v in best.items() if k and v < MIN_LINKS[source] and ascii(k))
    return sorted(out)


# Census names: "Phoenix city", "Greenwich town", "Edison township", "Indianapolis city (balance)"
TOWN_KIND = re.compile(r' (city and borough|charter township|township|city|town|village|borough|municipality|'
                       r'urban county|(unified|consolidated|metro|metropolitan) government|CDP|plantation)( \(balance\))?$')
TOWN_NAME = {'San Buenaventura (Ventura)': 'Ventura', 'Athens-Clarke County': 'Athens', 'Augusta-Richmond County':
             'Augusta', 'Macon-Bibb County': 'Macon', 'Lexington-Fayette': 'Lexington', 'Louisville/Jefferson County':
             'Louisville', 'Nashville-Davidson': 'Nashville', 'Urban Honolulu': 'Honolulu', 'Boise City': 'Boise',
             'New York': 'New York City', 'Butte-Silver Bow': 'Butte'}
# states whose towns and townships are governments people name like cities (Greenwich, Edison, Hempstead)
TOWNSHIP_STATES = {'Connecticut', 'Maine', 'Massachusetts', 'New Hampshire', 'Rhode Island', 'Vermont',
                   'New Jersey', 'Pennsylvania', 'New York', 'Michigan'}
US_MIN, US_CAP = 30000, 50       # 40,000 until v10
# two towns said as one name, either way round; the first state where they straddle two
TWIN_CITIES = [('Champaign-Urbana', 'Illinois'), ('Bloomington-Normal', 'Illinois'), ('Minneapolis-Saint Paul', 'Minnesota'),
               ('Dallas-Fort Worth', 'Texas'), ('Raleigh-Durham', 'North Carolina'), ('Tampa-St. Petersburg', 'Florida'),
               ('Miami-Fort Lauderdale', 'Florida'), ('Scranton-Wilkes-Barre', 'Pennsylvania'),
               ('Allentown-Bethlehem', 'Pennsylvania'), ('Fargo-Moorhead', 'North Dakota'),
               ('Albany-Schenectady', 'New York'), ('Davenport-Moline', 'Iowa'), ('Kalamazoo-Battle Creek', 'Michigan'),
               ('Bryan-College Station', 'Texas'), ('McAllen-Edinburg', 'Texas'), ('Provo-Orem', 'Utah'),
               ('Spokane-Coeur d\'Alene', 'Washington'), ('Norfolk-Virginia Beach', 'Virginia'),
               ('San Francisco-Oakland', 'California'), ('Los Angeles-Long Beach', 'California'),
               ('Seattle-Tacoma', 'Washington'), ('Hartford-Springfield', 'Connecticut'), ('Lafayette-West Lafayette', 'Indiana')]


# Connecticut's file gives the planning regions of 2022; people still say the eight old counties
CT_COUNTY = {'Hartford': ['Hartford', 'West Hartford', 'East Hartford', 'New Britain', 'Bristol', 'Manchester', 'Enfield',
                          'Southington', 'Glastonbury', 'Newington', 'Windsor', 'Wethersfield', 'Farmington', 'Simsbury'],
             'Fairfield': ['Bridgeport', 'Stamford', 'Norwalk', 'Danbury', 'Fairfield', 'Greenwich', 'Stratford', 'Shelton',
                           'Trumbull', 'Westport', 'Newtown', 'Ridgefield'],
             'New Haven': ['New Haven', 'Waterbury', 'Hamden', 'Meriden', 'West Haven', 'Milford', 'Wallingford',
                           'Naugatuck', 'Cheshire', 'East Haven', 'Branford'],
             'Middlesex': ['Middletown'], 'New London': ['Norwich', 'Groton', 'New London'], 'Litchfield': ['Torrington'],
             'Tolland': ['Vernon', 'Mansfield']}
CT_COUNTY = {t: c + ' County' for c, ts in CT_COUNTY.items() for t in ts}


def county_words(parts):
    """the county of a town from [(county, people)]: the one, or every one with a tenth of the
    people ("Jackson, Clay and Platte counties"); None for an independent city ("Richmond city")"""
    tot = sum(n for _, n in parts) or 1
    parts = sorted(parts, key=lambda p: -p[1])
    if parts[0][1] >= 0.9 * tot:
        parts = parts[:1]
    else:
        parts = [p for p in parts if p[1] >= 0.1 * tot]
    names = [c for c, _ in parts]
    if any(re.search(r' city$|^Carson City$', c) for c in names):
        return None
    if len(names) == 1:
        return names[0]
    kind = set(c.split()[-1] for c in names)
    if len(kind) == 1 and kind <= {'County', 'Parish', 'Borough'}:
        return questions_and([c.rsplit(' ', 1)[0] for c in names]) + ' ' + {'County': 'counties', 'Parish': 'parishes',
                                                                             'Borough': 'boroughs'}[kind.pop()]
    return questions_and(names)


def questions_and(xs):
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def us_cities(world):
    """(state -> [(name, people)], (name, state) -> county): the towns of US_MIN people or more,
    biggest first, at most US_CAP, a name in world (a big city abroad, a country, a capital) after
    the others; the county of every town ("" for an independent city that is in none)"""
    if not os.path.exists(CENSUS):
        sys.exit('no %s: run fetch' % CENSUS)
    data = list(csv.DictReader(io.open(CENSUS, encoding='latin-1')))
    cname = {(r['STATE'], r['COUNTY']): r['NAME'] for r in data if r['SUMLEV'] == '050'}
    parts = collections.defaultdict(list)                 # place -> [(county, people)]
    for r in data:
        if r['SUMLEV'] == '157':
            parts[r['STATE'], r['PLACE']].append((cname[r['STATE'], r['COUNTY']], int(r['POPESTIMATE2024'])))
    pop, county = collections.defaultdict(int), {}
    for r in data:
        if r['SUMLEV'] == '162' or (r['SUMLEV'] == '061' and r['STNAME'] in TOWNSHIP_STATES and r['FUNCSTAT'] == 'A'):
            name = re.sub(r' Town$', '', TOWN_KIND.sub('', r['NAME']))   # "Barnstable Town city"
            name = ascii(TOWN_NAME.get(name, name))
            n, st = int(r['POPESTIMATE2024']), r['STNAME']
            if not name or st == 'District of Columbia' or n <= pop[name, st]:
                continue
            pop[name, st] = n
            if st == 'Connecticut':
                county[name, st] = CT_COUNTY.get(name)
            elif name == 'New York City':
                county[name, st] = 'five counties, one for each borough'
            else:
                c = county_words(parts[r['STATE'], r['PLACE']] if r['SUMLEV'] == '162' else
                                 [(cname[r['STATE'], r['COUNTY']], n)])
                county[name, st] = '' if c is None else c
    mine = set(places.towns())                          # the user's towns, whatever their size
    for (name, st) in list(pop):
        if pop[name, st] < US_MIN and (name, st) not in mine:
            del pop[name, st]
    missing = [t for t in mine if t not in pop]
    if missing:
        sys.exit('%s: not in the census: %s' % (places.PATH, missing))
    states = set(st for _, st in pop)
    cdp_county = collections.defaultdict(set)
    for r in rows('us_cdps'):
        name, st = ascii(re.sub(r',.*', '', r['xLabel'] or '')), ascii(r['stLabel'] or '')
        if name and st in states and not is_qid(name) and float(r['pop']) >= US_MIN and (name, st) not in pop:
            c = ascii(r.get('coLabel') or '')
            if c and re.search(r' (County|Parish|Borough)$', c):
                cdp_county[name, st].add(c)
    for r in rows('us_cdps'):
        name, st = ascii(re.sub(r',.*', '', r['xLabel'] or '')), ascii(r['stLabel'] or '')
        if name and st in states and not is_qid(name) and float(r['pop']) >= US_MIN and pop[name, st] <= 0:
            pop[name, st] = min(pop[name, st], -int(float(r['pop'])))   # negative: Wikidata's figure, no census one
            cs = sorted(cdp_county[name, st])
            county[name, st] = cs[0] if len(cs) == 1 else None
    by = collections.defaultdict(list)
    for (name, st), n in pop.items():
        if name not in states:                          # not "Washington" (a New Jersey township)
            by[st].append((name, abs(n)))
    ranked = {st: sorted(ts, key=lambda t: (t[0].lower() in world, -t[1]))[:US_CAP] for st, ts in by.items()}
    for st, ts in by.items():
        ranked[st] += [t for t in ts if (t[0], st) in mine and t not in ranked[st]]
    return ranked, county


def build_modern(cq, out):
    m = []
    seen = set()

    def add(rel, s, a):
        s, a = ascii(s or ''), ascii(a or '')
        if not s or not a or is_qid(s) or is_qid(a) or len(s) > 60 or len(a) > 100 or (rel, s) in seen:
            return
        if '2026 FIFA World Cup' in s + ' ' + a:      # recent news, against the timeless rule (user 2026-11-26)
            return
        if (rel == 'died' and a == '2026') or s.startswith('2026 '):   # Little was trained in 2026 and has no news of it (user 2026-11-27)
            return
        m26 = re.match(r'(.*) from (\d{4}) to 2026$', a)
        if m26:                                        # a term that ended in 2026, as Little knew it before
            rel, a = 'who_is', '%s since %s' % m26.groups()
        seen.add((rel, s))
        m.append((rel, s, a))

    # people: a short description, born, died
    best = {}
    for r in rows('people'):
        if r['p'] not in best or int(r['n']) > int(best[r['p']]['n']):
            best[r['p']] = r
    for r in sorted(best.values(), key=lambda r: -int(r['n'])):
        if not popular('people', r):
            continue
        d = clean_desc(r.get('pDescription'))
        b, dd = year(r.get('born')), year(r.get('died'))
        if d:
            add('who_was' if dd and dd != 2026 else 'who_is', r['pLabel'], d)   # no 2026 deaths (see add)
        if b and b > 0:
            add('born', r['pLabel'], str(b))
        if dd and dd > 0:
            add('died', r['pLabel'], str(dd))

    # famous things: what is X
    for r in sorted(rows('things'), key=lambda r: -int(r['n'])):
        if not popular('things', r):
            continue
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
        if in_sky and links[thing] < 80 or links[thing] < MIN_LINKS['inventions']:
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

    state_caps = set(l.rstrip('\n').split('\t')[2] for l in open(os.path.join(FACTS, 'words2.tsv'))
                     if l.startswith('state_capital\t'))
    sex = {r['p']: r['sex'] for r in rows('people_sex')}
    for r in rows('people'):                             # he or she, for "when was he born?"
        say = {'Q6581097': 'he', 'Q6581072': 'she'}.get(sex.get(r['p']))
        if say and (('who_was', ascii(r['pLabel'] or '')) in seen or ('who_is', ascii(r['pLabel'] or '')) in seen):
            add('pronoun', r['pLabel'], say)
    for r in sorted(rows('cities'), key=lambda r: -float(r['pop'])):
        if r['c'] in cq and popular('cities', r) and not (ascii(r['xLabel'] or '') in state_caps and cq[r['c']] != 'United States'):
            add('city_country', r['xLabel'], cq[r['c']])      # not Santa Fe, Argentina: it is New Mexico's capital

    # cities of the U.S. states: 30,000 people or more, at most 50 a state, and the user's towns (us_cities() ranks them);
    # one state per name, the biggest town's; city_also lists the other states that have a town of
    # that name (Springfield: Missouri, then Illinois, Massachusetts ...), so a yes/no question
    # about one of them is not answered "no". A name that is also a big city abroad or a country
    # (Birmingham, Athens, Vancouver) is city_world: "where is Athens" stays Greece, and only
    # questions that say "state" are about the town in the U.S.
    world = set(n.lower() for r, n, a in m if r == 'city_country' and a != 'United States')
    world |= set(l.split('\t')[i].strip().lower() for l in open(os.path.join(FACTS, 'geo.tsv'))
                 if l.startswith('capital\t') for i in (1, 2))
    towns = collections.defaultdict(list)
    capitals = [l.rstrip('\n').split('\t')[1:] for l in open(os.path.join(FACTS, 'words2.tsv'))
                if l.startswith('state_capital\t')]
    world -= set(cap.lower() for _, cap in capitals)     # Santa Fe is New Mexico's before Argentina's
    ranked, county = us_cities(world)
    for st, ts in ranked.items():
        for name, pop in ts:
            towns[name].append((pop, st))
    for st, cap in capitals:
        if st not in [x for _, x in towns[cap]]:
            towns[cap].append((0, st))
    for name in sorted(towns, key=lambda n: -max(p for p, _ in towns[n])):
        sts = [st for _, st in sorted(towns[name], key=lambda x: -x[0])]
        add('city_state', name, sts[0])
        if len(sts) > 1:
            add('city_also', name, '|'.join(sts[1:]))
        if name.lower() in world:
            add('city_world', name, sts[0])
        c = county.get((name, sts[0]), county.get((name.replace('Saint ', 'St. '), sts[0])))  # Bozeman: Gallatin County
        if c:
            add('city_county', name, c)
        elif c == '':
            add('city_nocounty', name, sts[0])           # Richmond, Virginia: an independent city
    for pair, st in TWIN_CITIES:                         # "Champaign-Urbana" is neither town alone
        one, two = pair.split('-', 1)
        both = set([county.get((one, st)), county.get((two, st))])
        for name in (pair, two + '-' + one):
            add('city_state', name, st)
            if len(both) == 1 and None not in both and '' not in both:
                add('city_county', name, county[one, st])
    # characters: only what is described as one (not a thought experiment or a theology term)
    for r in sorted(rows('characters'), key=lambda r: -int(r['n'])):
        if not popular('characters', r):
            continue
        d = clean_desc(r.get('xDescription'))
        if d and d.lower() not in ('fictional character', 'character', 'fictional human', 'ai-generated character') and re.search(r'character|hero|heroine|protagonist|antagonist|villain|mascot|Pokemon|creature|'
                           r'mytholog|folklore|legend|god|goddess|fairy|monster|detective|wizard|witch|princess|'
                           r'knight|pirate|robot|alien', d, re.I) and not re.search(r'thought experiment|theology', d):
            small = {'of', 'the', 'and', 'de', 'von', 'van', 'da', 'le', 'la', 'in', 'du', 'der', 'al', 'y', 'el', 'no'}
            if all(w[:1].isupper() or not w[:1].isalpha() or w in small for w in r['xLabel'].split()):
                add('character', r['xLabel'], d)      # "Goku is mexican" is vandalism, not a name
    for name in ('brands',):
        for r in sorted(rows(name), key=lambda r: -int(r['n'])):
            d = clean_desc(r.get('xDescription'))
            lab = r['xLabel']
            if d and not re.match(r'^\d', lab) and ':' not in lab and 'disambiguation' not in d:
                add('what_is', lab, d)
    # parks, zoos and gardens: what each is, its state, and the best known ones of each state
    kinds = {'zoo': 'zoo_in', 'botanical garden': 'garden_in', 'national park': 'national_park_in',
             'public aquarium': 'aquarium_in', 'park': 'park_in'}
    best, seen_place = collections.defaultdict(list), set()
    for r in sorted(rows('places'), key=lambda r: -int(r['n'])):
        k = r['kLabel']
        lab = r['xLabel']
        if k not in kinds and k != 'museum' or is_qid(lab):
            continue
        d = clean_desc(r.get('xDescription'))
        if d and 'disambiguation' not in d and popular('places', r):   # small places: only in their state's list
            add('what_is', lab, d)
        if k in kinds:
            if popular('places', r):
                add('place_state', lab, r['stLabel'])
            if (k, r['stLabel'], lab) not in seen_place:
                seen_place.add((k, r['stLabel'], lab))
                best[(kinds[k], r['stLabel'])].append(lab)
    for (rel, st), labs in sorted(best.items()):
        add(rel, st, list_and(labs[:3]))

    for r in sorted(rows('volcanoes'), key=lambda r: -int(r['n'])):
        if r['c'] in cq:
            add('volcano_country', r['xLabel'], cq[r['c']])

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


# ---------------------------------------------------------------- unknown names
# facts/unknown.lst: real names that are in none of the fact tables, "kind<TAB>name" lines.
# mix.py teaches the network to say "I don't know" for them. A name is left out when it is a
# fact subject or answer, an ordinary word (so "what is Love", a film, stays a question about
# love), or awkward to type.
UNKNOWN = [('person', 'unknown_people', 60000), ('city', 'unknown_cities', 9000), ('town', 'unknown_us', 4000),
           ('company', 'unknown_companies', 15000), ('film', 'unknown_films', 10000), ('book', 'unknown_books', 6000),
           ('mountain', 'unknown_mountains', 8000), ('river', 'unknown_rivers', 8000)]
BOOKS = os.path.join(SRC, 'books.txt')


def common_words(limit=80 << 20, least=30):
    """lowercase words of the children's books (the first 80 MB are plenty)"""
    if not os.path.exists(BOOKS):
        print('no sources/books.txt: ordinary words are not filtered out of the unknown names')
        return set()
    c = collections.Counter()
    with open(BOOKS, encoding='utf-8', errors='replace') as f:
        done = 0
        for line in f:
            c.update(re.findall(r'(?<![A-Za-z])[a-z]+(?![A-Za-z])', line))
            done += len(line)
            if done > limit:
                break
    return set(w for w, n in c.items() if n >= least)


def known_names():
    """every subject and answer of the fact tables, lowercase"""
    known = set()
    for fn in os.listdir(FACTS):
        if fn.endswith('.tsv'):
            for line in open(os.path.join(FACTS, fn)):
                for cell in line.rstrip('\n').split('\t')[1:]:
                    known.add(cell.lower())
                    known.update(x.strip().lower() for x in re.split(r'[|,]| and ', cell))
    return known


def build_unknown():
    known, words = known_names(), common_words()
    seen, n = set(), collections.Counter()
    with open(os.path.join(FACTS, 'unknown.lst'), 'w') as f:
        for kind, source, most in UNKNOWN:
            names = set()
            for b in json.load(open(os.path.join(WD, source + '.json')))['results']['bindings']:
                name = ascii(b['xLabel']['value'])
                if not name or not 3 <= len(name) <= 30 or is_qid(name) or not re.match(r"^[A-Z][A-Za-z0-9 .'&-]*[A-Za-z0-9.]$", name):
                    continue
                low = name.lower()
                ws = low.split()
                if low in known or low in seen or all(w in words for w in ws):
                    continue
                if (kind == 'person' and len(ws) < 2) or (len(ws) == 1 and (len(low) < 5 or name.isupper())):
                    continue
                names.add(name)
            names = sorted(names)
            if len(names) > most:                    # by a hash of the name, so that a few new facts
                names = sorted(sorted(names, key=lambda x: hashlib.md5(x.encode()).hexdigest())[:most])  # change only themselves
            for k, name in dropped():                # left out of modern.tsv as less known: now unknown
                low = name.lower()
                if k == kind and low not in known and low not in seen and 3 <= len(name) <= 30 and \
                        re.match(r"^[A-Z][A-Za-z0-9 .'&-]*[A-Za-z0-9.]$", name) and name not in names:
                    names.append(name)
            for name in names:
                seen.add(name.lower())
                f.write('%s\t%s\n' % (kind, name))
            n[kind] = len(names)
    print('unknown.lst    %5d  %s' % (sum(n.values()), ' '.join('%s %d' % kv for kv in n.items())))


TITLES = {'Mr.', 'Mrs.', 'Ms.', 'Dr.', 'Captain', 'King', 'Queen', 'Princess', 'Prince', 'Professor', 'Lord', 'Lady', 'Sir',
          'Miss', 'Little', 'The', 'Big', 'Mister', 'General', 'Doctor', 'Saint', 'St.', 'Uncle', 'Aunt', 'Count', 'Baron',
          'Old', 'Mother', 'Father', 'Agent', 'Mad', 'Pope', 'Baby', 'Young', 'Master', 'Commander', 'Detective', 'Officer',
          # not first names: the Loch Ness Monster, the Tasmanian Devil, Yosemite Sam, family names first
          'Loch', 'Martian', 'Mega', 'Marlboro', 'Tasmanian', 'Groundskeeper', 'Majin', 'Zwarte', 'Grampa', 'Yosemite',
          'Santa', 'Teke', 'Hatsune', 'Kagamine', 'Kasane', 'Witch-king', 'Sideshow', 'Shere', 'Cheshire', 'Humpty'}


def build_aliases(out):
    """character_alias: a character's first name, when people would say it alone ("who is Hermione")
    and it can mean nobody else: the only character with that first name, at most two real people
    with it, no subject of any fact table (Homer is also the poet), not an ordinary word (Snow White,
    Sleeping Beauty), no title."""
    words, known = common_words(least=5), set()
    rows = [l.rstrip('\n').split('\t') for fn in os.listdir(FACTS) if fn.endswith('.tsv') and fn != 'modern.tsv'
            for l in open(os.path.join(FACTS, fn))] + [list(x) for x in out['modern.tsv']]
    for r in rows:
        if len(r) == 3:
            known.add(r[1].lower())
    chars = sorted(set(r[1] for r in rows if len(r) == 3 and r[0] == 'character'))
    first = collections.Counter(c.split()[0] for c in chars if len(c.split()) > 1)
    people = collections.Counter(r[1].split()[0] for r in rows if len(r) == 3 and r[0] in ('who_was', 'who_is'))
    lst = os.path.join(FACTS, 'unknown.lst')      # 60,000 real people's names: Eric, Kate, Jacob are common
    if os.path.exists(lst):
        people.update(l.split('\t')[1].split()[0] for l in open(lst) if l.startswith('person\t'))
    for c in chars:
        f = c.split()[0]
        if (len(c.split()) > 1 and first[f] == 1 and people[f] <= 2 and f not in TITLES and len(f) >= 4
                and f.lower() not in words and f.lower() not in known and re.match(r"^[A-Z][a-z]+(?:-[A-Z][a-z]+)?$", f)):
            out['modern.tsv'].append(('character_alias', f, c))


def build():
    cq, iso3 = countries()
    out = {}
    build_geo(cq, iso3, out)
    build_elements(out)
    build_modern(cq, out)
    build_aliases(out)
    for name, lines in out.items():
        with open(os.path.join(FACTS, name), 'w') as f:
            for r, s, a in lines:
                assert '\t' not in s + a and '\n' not in s + a
                f.write('%s\t%s\t%s\n' % (r, s, a))
        c = collections.Counter(r for r, _, _ in lines)
        print('%-13s %5d  %s' % (name, len(lines), ' '.join('%s %d' % kv for kv in sorted(c.items()))))


if __name__ == '__main__':
    {'fetch': fetch, 'build': build, 'unknown': build_unknown}[sys.argv[1]]()
