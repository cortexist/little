# Data licences

The code in this repository is under the MIT licence (see `LICENSE`).

## Fact tables

| File | Source | Licence |
|------|--------|---------|
| `training/facts/geo2.tsv` (languages, money, people's names, landlocked) | [Wikidata](https://www.wikidata.org) | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `training/facts/geo3.tsv` (internet domains; world regions and land borders) | Wikidata; [Natural Earth](https://www.naturalearthdata.com) | CC0; public domain |
| `training/facts/elements.tsv` (symbols, atomic numbers) | Wikidata | CC0 |
| `training/facts/modern.tsv` (people, inventions, books, films, places, sport) | Wikidata | CC0 |

`training/build_facts.py` downloads the sources into `training/sources/`
and rebuilds these four files. Which countries are landlocked, and each
element's kind and state, are written in that script for this project.

All other fact files (`training/facts/*.txt`, the other `.tsv` files and
`training/raw/`) were written by hand, most of them first for TINY 2.1,
and are under the MIT licence.

## Books

`training/books.py` downloads the children's and young adult books listed
in `training/books.tsv` from Project Gutenberg. They are in the public
domain in the United States. The program removes the Project Gutenberg
header, licence and name, as the Project Gutenberg licence asks when the
texts are used without them. The books themselves are not in this
repository.

## The network

`little.bin` was trained only on the data above: the MIT fact files, the
CC0 and public domain tables, and the books.
