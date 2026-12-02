# Data licences

The code in this repository is under the MIT licence (see `LICENSE`).

## Fact tables

| File | Source | Licence |
|------|--------|---------|
| `training/facts/geo2.tsv` (languages, money, people's names, landlocked) | [Wikidata](https://www.wikidata.org) | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `training/facts/geo3.tsv` (internet domains; world regions and land borders) | Wikidata; [Natural Earth](https://www.naturalearthdata.com) | CC0; public domain |
| `training/facts/elements.tsv` (symbols, atomic numbers) | Wikidata | CC0 |
| `training/facts/modern.tsv` (people, fictional characters, inventions, books, films, places, sport) | Wikidata | CC0 |
| `training/facts/modern.tsv`, U.S. cities and their states | [U.S. Census Bureau](https://www.census.gov/programs-surveys/popest.html) city and town population estimates; Wikidata for towns with no city government | public domain (U.S. government work); CC0 |
| `training/facts/unknown.lst` (names only: less famous people, towns, companies, films, books, mountains, rivers) | Wikidata | CC0 |

`training/build_facts.py` downloads the sources into `training/sources/`
and rebuilds these four files. Which countries are landlocked, and each
element's kind and state, are written in that script for this project.

All other fact files (`training/facts/*.txt`, the other `.tsv` files and
`training/raw/`) were written by hand, most of them first for TINY 2.1,
and are under the MIT licence.

## Everyday questions with a helper's answers

`training/assistant_talk.py` downloads
[HuggingFaceTB/everyday-conversations-llama3.1-2k](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k)
(Apache-2.0, by Hugging Face) into `training/sources/assistant/` and cuts its
conversations into single questions and answers in `training/talk/assistant.txt`:
greetings, thanks, questions that lean on an earlier turn and talk about the
present are left out, answers are shortened, and "I'm just a language model,
I don't have personal preferences" becomes "I'm a little language model, so I
don't have a favorite". Neither the dataset nor the changed copy is in this
repository; the script is under the MIT licence.

## Short stories

`training/stories.py` downloads `TinyStoriesV2-GPT4-train.txt` from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Ronen
Eldan and Yuanzhi Li, 2023; stories written by GPT-4 in the words a small
child knows; [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/)) into
`training/sources/tinystories/` and keeps the stories of 150 to 400 letters,
unchanged, in `training/talk/stories.txt`, with a topic and a mood for each
that the script works out. Neither the dataset nor the selection is in this
repository; the script is under the MIT licence. CDLA-Sharing-1.0 puts no
conditions on the results of training on the data, such as the network.

## Books

`training/books.py` downloads the children's and young adult books listed
in `training/books.tsv` from Project Gutenberg. They are in the public
domain in the United States. The program removes the Project Gutenberg
header, licence and name, as the Project Gutenberg licence asks when the
texts are used without them. The books themselves are not in this
repository.

## Everyday facts

`training/facts/everyday.tsv`, `stores.lst`, `restaurants.lst` and `dishes.lst` were written by hand for Little (MIT, like
the other hand-written facts): short descriptions of stores, brands,
computers, games, shows, rocks and dishes, and the recipes of a few holiday
dishes. Brand names appear only to say what
they are; no logos, text or descriptions were copied from the companies.
The city, park, zoo, garden and volcano tables in `facts/modern.tsv` come
from Wikidata (CC0).

## Everyday dialogues

`training/talk/everyday.txt` holds the 30 dialogues of *Everyday
Conversations: Learning American English* (U.S. Department of State), a
work of the United States government and so in the public domain in the
United States. The text is taken from the book's original PDF, as kept
by the Internet Archive (`EverydayConversationsInEnglish`), by
`training/conversations.py`; the language notes are left out. The book's photos
are licensed from photo agencies and are not used.

## Teen interviews

`training/talk/teens.txt` holds the 30 interviews of *American Teens
Talk!* by Nancy Ackles, published by the U.S. Department of State, Office
of English Language Programs, Bureau of Educational and Cultural Affairs
(2016), americanenglish.state.gov. The publication says: "Unless noted,
this United States Department of State publication may be reproduced with
proper attribution." The text is taken from the book's PDF by
`training/teens.py`; its glossary notes, discussion questions and photos
are not used.

## The network

`little.bin` was trained on the MIT fact files, the CC0 and public domain
tables, the books, the everyday dialogues, the teen interviews and the
everyday questions above, and since v13 on the short stories.
