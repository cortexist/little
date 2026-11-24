# Little's training kit

| File | What it is |
|------|------------|
| `facts/*.txt` | one-off facts: `question \| question \| ... => answer \| answer`; with three or more questions, the last is kept back for testing |
| `facts/*.tsv` | table facts: `relation <TAB> subject <TAB> answer` |
| `raw/` | hand-written word lists that were turned into `facts/words2.tsv` |
| `questions.py` | turns the facts into endless questions and answers: phrasings, reverse, yes/no, two-part, numbers, letters, "I do not know", typos |
| `mix.py` | the training mix: `questions.py` plus modern facts, stories, talk and plain reading from the books |
| `train.py` | PyTorch training, evaluation and export to `../little.bin` |
| `weights.py` | the weight file format; `python3 weights.py info FILE` |
| `build_facts.py` | rebuilds `geo2.tsv`, `geo3.tsv`, `elements.tsv` and `modern.tsv` from Wikidata (CC0) and Natural Earth (public domain) |
| `books.py` | downloads and cleans the public domain children's books listed in `books.tsv` (Project Gutenberg) |
| `dbf.py` | reads Natural Earth's tables |
| `sources/`, `runs/` | downloads and trained networks (not in git) |

`python3 -I questions.py` and `python3 -I mix.py` show statistics and
samples.

The released network, on a CUDA GPU:

```
python3 build_facts.py fetch && python3 build_facts.py build
python3 books.py select && python3 books.py fetch && python3 books.py build
.venv/bin/python train.py train 180 runs/v3.pt --eval-every 30
.venv/bin/python train.py eval runs/v3.pt
.venv/bin/python train.py export runs/v3.pt ../little.bin
```

It was trained once for 180 minutes from scratch (184,000 steps of 256
examples). Score on the held-back questions: 73.4%; children's books it
never saw: 1.46 bits per letter.
