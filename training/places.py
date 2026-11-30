"""Places the user wants Little to know (since v11): sources/past-places.txt, one a line,
"Brookfield Zoo, Brookfield, IL" (a place, its town, the state) or "Carol Stream, IL" (a town).
build_facts.py makes every town a town fact (its state and county) whatever its size; mix.py
teaches where each place is ("Where is Brookfield Zoo?" -> "In Brookfield, Illinois.") and, in
reverse, what is in each town. What a place is comes from everyday.tsv, by hand, where known.
The list is optional: without it, nothing changes."""
import os

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sources', 'past-places.txt')
STATES = dict(zip(
    'AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND '
    'OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split(),
    ['Alabama', 'Alaska', 'Arizona', 'Arkansas', 'California', 'Colorado', 'Connecticut', 'Delaware', 'Florida',
     'Georgia', 'Hawaii', 'Idaho', 'Illinois', 'Indiana', 'Iowa', 'Kansas', 'Kentucky', 'Louisiana', 'Maine',
     'Maryland', 'Massachusetts', 'Michigan', 'Minnesota', 'Mississippi', 'Missouri', 'Montana', 'Nebraska',
     'Nevada', 'New Hampshire', 'New Jersey', 'New Mexico', 'New York', 'North Carolina', 'North Dakota', 'Ohio',
     'Oklahoma', 'Oregon', 'Pennsylvania', 'Rhode Island', 'South Carolina', 'South Dakota', 'Tennessee', 'Texas',
     'Utah', 'Vermont', 'Virginia', 'Washington', 'West Virginia', 'Wisconsin', 'Wyoming']))
# a line's place that is a kind of store or a chain, not one place: "is there one" questions
CHAINS = {'Premium Outlets': 'outlet mall', 'Travel Center': 'travel center', "Woodman's Market": "Woodman's Market",
          'Garden Fresh Market': 'Garden Fresh Market'}
# a place whose name on the line leaves out its town
NAMES = {'Naval Air Station': 'Naval Air Station Glenview'}
# a company with an office in the town: no "where is" (facts/places.txt says it), only in "what is in"
COMPANIES = {'Motorola': 'a Motorola office'}
# shorter names people use for a place
ALIASES = {'Adeline Jay Geo-Karis Illinois Beach State Park': ['Illinois Beach State Park']}


def read(path=PATH):
    """[(place or None, town, state)]"""
    out = []
    if not os.path.exists(path):
        return out
    for n, line in enumerate(open(path, encoding='utf-8'), 1):
        parts = [p.strip() for p in line.split(',')]
        if not line.strip():
            continue
        if len(parts) not in (2, 3) or parts[-1] not in STATES or not all(parts):
            raise SystemExit('%s:%d: want "place, town, ST" or "town, ST": %r' % (path, n, line.strip()))
        place = parts[0] if len(parts) == 3 else None
        out.append((NAMES.get(place, place), parts[-2], STATES[parts[-1]]))
    return out


def towns(path=PATH):
    return sorted(set((t, st) for _, t, st in read(path)))
