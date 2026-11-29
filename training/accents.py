"""Writes facts/accents.lst: the plain spelling of a fact name and the accented one Little writes
(since v10), "Pele<TAB>Pelé". The facts are built in ASCII (build_facts.ascii); this puts the
accents back where Wikidata's English label has them and the PC's text screen can show every one
of its letters (letters.EXTRA). A name is left plain when its plain spelling is also a label of
its own somewhere ("Moore", "Napoleon"), or has two accented spellings.
Usage: python3 accents.py"""
import collections
import glob
import json
import os
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_facts  # noqa: E402
import letters  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FACTS = os.path.join(HERE, 'facts')
# by hand: everyday names and words whose English spelling keeps the accent
BY_HAND = ['Beyoncé', 'Pokémon', 'Mötley Crüe', 'Motörhead', 'Häagen-Dazs', 'Björk', 'Pelé', 'Zoë', 'Chloé',
           'Renée', 'André', 'José', 'Jalapeño', 'Piñata', 'Crème brûlée', 'Café', 'Résumé', 'Fiancé', 'Fiancée',
           'Cliché', 'Naïve', 'Déjà vu', 'Señor', 'Señora', 'Jürgen Klinsmann', 'Gérard Depardieu',
           'Ángel', 'Dvořák']


def main():
    names = set()
    for f in ('modern.tsv', 'everyday.tsv', 'geo.tsv', 'geo2.tsv', 'geo3.tsv'):
        for line in open(os.path.join(FACTS, f)):
            names.update(line.rstrip('\n').split('\t')[1:3])
    spell, plain_labels = collections.defaultdict(collections.Counter), set()
    for fn in sorted(glob.glob(os.path.join(build_facts.WD, '*.json'))):
        try:
            rows = json.load(open(fn))['results']['bindings']
        except (ValueError, KeyError):
            continue
        for b in rows:
            for k, v in b.items():
                if not k.endswith('Label'):
                    continue
                lab = unicodedata.normalize('NFC', v['value'])
                if all(ord(c) < 128 for c in lab):
                    plain_labels.add(lab)
                    continue
                a = build_facts.ascii(lab)
                if a and a in names and all(ord(c) < 128 or c in letters.EXTRA for c in lab):
                    spell[a][lab] += 1
    out = {a: next(iter(c)) for a, c in spell.items() if a not in plain_labels and len(c) == 1}
    for w in BY_HAND:
        if all(ord(c) < 128 or c in letters.EXTRA for c in w):
            out[build_facts.ascii(w)] = w
    with open(os.path.join(FACTS, 'accents.lst'), 'w') as f:
        for a in sorted(out):
            f.write('%s\t%s\n' % (a, out[a]))
    print(len(out), 'names')


if __name__ == '__main__':
    main()
