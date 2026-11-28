# How much text for how many weights

Little is trained on a small, hand-built set of text that it reads many times.
This page compares the amount of that text with the size of the network, and
with published figures for well-known language models.

## What Little reads

`training/mix.py` writes the training examples on the fly from these sources;
no rendered dataset is stored.

| Source | Size |
|---|---|
| Children's and young adult books from Project Gutenberg (`training/sources/books.txt`, about 1,300 books) | 326 MB |
| Hand-written facts and the fact tables built from Wikidata and Natural Earth (`training/facts/`) | 3.3 MB |
| Everyday talk (`training/talk/`) | 1.1 MB |
| **Unique text** | **about 330 MB** |

The Wikidata downloads (about 280 MB) are not read directly. `build_facts.py`
reduces them to the fact tables in `training/facts/`.

An average example is about 92 letters: a question and its answer, or a
passage of a book. A 4-hour run reads about 63 million examples, about
5.8 billion letters. The books go past about 17 times, and each hand-written
fact thousands of times.

## Little's ratio

| Run | Weights | Weight file | Unique text : weight file | Text read : weight file | Letters read per weight |
|---|---|---|---|---|---|
| v6 (4 hours) | 11.0 million | 5.7 MB | ~58:1 | ~1,000:1 | ~530 |
| v7, planned (16 million weights, 4 to 6 hours) | 16.1 million | 8.3 MB | ~40:1 | ~700:1 to ~1,000:1 | ~360 to ~540 |

## Compared with well-known models

Published figures, rounded. Weights are counted at 2 bytes each, as these
models are released; a token of English is about 4 letters.

| Model | Weights | Training text | Text : weights, in bytes | Tokens per weight |
|---|---|---|---|---|
| GPT-3 (2020) | 175 billion | 300 billion tokens, about 1.2 TB | ~3:1 | ~2 |
| Chinchilla (2022) | 70 billion | 1.4 trillion tokens, about 5.6 TB | ~40:1 | 20 |
| Llama 2 7B (2023) | 7 billion | 2 trillion tokens, about 8 TB | ~600:1 | ~290 |
| Llama 3 8B (2024) | 8 billion | 15 trillion tokens, about 60 TB | ~3,750:1 | ~1,900 |
| SmolLM2 135M (2024) | 135 million | about 2 trillion tokens, about 8 TB | ~30,000:1 | ~15,000 |
| **Little v6** | 11 million | 330 MB unique, 5.8 GB read | **~58:1 unique, ~1,000:1 read** | **~530 letters, about 130 tokens** |

Two things make the comparison uneven:

- **Little's tokens are letters.** A mainstream token is about four letters,
  so 530 letters per weight is roughly 130 token-equivalents per weight: past
  Chinchilla's 20, far below the 1,000 to 15,000 of today's small models.
- **Little stores 4 bits per weight, not 16.** Against a 16-bit file of the
  same network, its byte ratios would be four times smaller.

## Repetition is the real difference

Mainstream models see most of their text once to four times; their ratios are
high because the text they draw on is enormous. Little's ratio is high because
it rereads a small, curated set many times. For the facts this is on purpose:
Little is meant to know them by heart. It also means that a mistake in a fact
is learned thousands of times, where a mainstream model would read it once
among trillions of tokens. For Little, the quality of each fact matters more
than the amount of text.

The figures for Little come from `training/cost.py` (steps and letters of a
run) and from sampling `training/mix.py`; they are updated with each released
run.
