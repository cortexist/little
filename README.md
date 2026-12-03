# Little — a small transformer for old Linux PCs

![Little on the Linux console of a Pentium MMX](little.png)

A question-answering transformer written in C for the Linux console and
ANSI terminals, tuned for the Pentium MMX. This is version 0.13: its
version number follows the training run (v13). The weights and model card
are on [Hugging Face](https://huggingface.com/cortexist/little).

Little is inspired by [TINY 2.1](https://github.com/WollyMonjac/Tiny-2.1),
a tiny question-answering network for DOS in Turbo C. Little is a new
program for a different platform: Linux on PCs from the 486 up, with a
network over 40 times bigger, trained on new data. Its hand-written facts
started from TINY's.

- 16 million weights: 9 layers, 384 wide, 512 letters of context, enough
  for the last three questions and answers; reads and writes letter by
  letter
- 4-bit layer weights (one scale per row), 8.4 MB, mapped into memory
  rather than copied; uses about 11 MB of RAM in all
- MMX integer arithmetic for every matrix product and both halves of
  attention. The program checks the CPU when it starts and says "Little
  MMX" in the title when it uses MMX; other CPUs run plain C that gives
  the same answers
- 8.5 to 13.6 letters a second written, 10.6 to 18.3 read, on a Pentium
  MMX at 233 MHz
- A chat screen with streamed answers, history and scrolling, in truecolor
  with rounded boxes where the terminal supports it, and down to 16
  colours and ASCII
- Trained on about 3,700 hand-written facts, 15,000 facts from Wikidata,
  1,300 public domain children's books, 8,500 very short stories and
  everyday talk, so it can also greet you, tell a short story, give a few
  holiday recipes or chat like a character in a book. It
  knows the everyday Linux commands of its time and says what to type; it
  runs nothing. It still makes things up confidently.

Written by Fable 5.2 and trained by Opus 5.5.

## Build and run

From the source directory, download the v0.13 weights, then build and run Little.

```sh
curl -fL -o little.bin https://huggingface.co/cortexist/little/resolve/v0.13/little.bin
make
./little
```

Enter sends a question, Esc stops an answer, Up recalls earlier questions,
PgUp, PgDn and the mouse wheel scroll (hold Shift to select text with the
mouse), and `/help` lists the commands.

```
./little 0            creativity 0 to 9 (0 = always the surest answer)
./little -p           plain text, also used when input comes from a pipe
./little -b < FILE    one answer per line
./little -m FILE      another weight file (default: little.bin here, else next to little)
```

Little knows the date and time from the computer's clock. The network
answers "What time is it?" with "It is {time}.", and the program prints the
clock's value in place of the slot: `{time}` 2:05 PM, `{date}` November 24,
1998, `{day}` Tuesday, `{month}`, `{year}`, `{daypart}` (morning, afternoon,
evening or night), `{tomorrow}`, `{yesterday}` and `{season}` (by the
month, as in the northern half of the world). If the PC's clock is wrong,
so is Little.

Little's birthday is the moment its training finished, which the export
writes into the weight file. "How old are you?" gets "I am {age} old.", with
the time since by the same clock: 29 seconds, 5 minutes, 20 hours and 40
minutes, 5 days. `{birthday}` is that date, November 28, 2026.

Little keeps your name only when it is sure of it: a very common first name
right after "my name is", "I'm", "call me" or "this is", at the start of the
line or after a greeting, with nothing after it but punctuation ("Hi! I'm
Bob."). "I'm sick" or "I'm Bob and ..." leave it out. "What is my name?" gets
`{yourname}`: "Your name is Bob." or "I don't know your name yet. What is it?",
and a greeting sometimes uses `{name}`, or "friend" when there is none. /clear
forgets it.

Little reads any text you type, in UTF-8 or Latin-1, and speaks only
English. Accented letters that the PC's text screen also has (é, ü, ñ, ç, ß
and 36 more) are letters of their own, so it reads and writes Pelé, Molière
and Zürich, and knows them typed without the accents too. Other accented
letters lose the accent (ř to r, ã to a). Text in another alphabet reaches
the network as one sign per run of letters: Chinese characters, kana,
hangul, Cyrillic, Greek, Arabic, Hebrew, Thai or Devanagari. 你好，元気ですか？
is three signs and two commas. So "Bonjour, ça va ?" and 你好！ get "Sorry, I
only speak English.", or "Bonjour!" first. It says "I don't speak Japanese"
(or Korean, Greek, Hebrew or Thai) only where the letters tell it for sure.
The chat screen shows what you typed as you typed it: on a UTF-8 terminal
with such a font (fbterm, or an X terminal) Chinese and Japanese take two
columns each, and on the plain Linux console they show as `?`. Weight files
from before v10, with 97 letters, still run: they read accented letters
without the accent and other alphabets as `?`.

On 32-bit x86 `make` builds one program for any PC from the 486 up, tuned
for the Pentium MMX. It uses MMX only if the CPU has it;
`LITTLE_MMX=0 ./little` turns MMX off for comparison: the same answers,
13 to 23 times slower.

## Speed on a Pentium MMX

Measured on a Pentium MMX at 233 MHz on an Intel 430TX board with 256 MB
of RAM, Linux 2.4.33 and gcc 3.4.6, with a recorded conversation; the best
of three runs. Writing is one letter at a time, reading eight:

| Time per letter              | ms     | Letters/s |
|------------------------------|--------|-----------|
| writing, letters 0 to 24     | 73.7   | 13.6      |
| writing, letters 160 to 184  | 85.8   | 11.7      |
| writing, letters 320 to 344  | 104.8  | 9.5       |
| writing, letters 480 to 504  | 117.1  | 8.5       |
| reading, letters 0 to 64     | 54.7   | 18.3      |
| reading, letters 200 to 264  | 73.5   | 13.6      |
| reading, letters 400 to 464  | 94.1   | 10.6      |

Each new letter looks back at every letter before it, so after 500
letters of conversation a letter takes 60% longer than at the start.

The checks and benchmarks are in [tests](tests/README.md);
`make -C tests check` checks that MMX and plain C give the same results.

### What limits the speed

Every letter passes through every weight once, so the time per letter is
mostly the time it takes to read all the weights. The Pentium is an
in-order CPU with no prefetch: when a read misses the cache, everything
waits for memory. Little's first MMX loop got through weights at:

| Weights are in             | MB/s | Cycles per weight |
|----------------------------|------|-------------------|
| Level 1 cache (8 KB)       | 179  | 1.24              |
| Level 2 cache (128 KB)     | 69   | 3.2               |
| Main memory                | 67   | 3.3               |

The board's level 2 cache barely helps. Little gets past the 67 MB/s
like this:

- **Whole numbers.** The FPU is slow, and MMX multiplies four pairs of
  16-bit numbers and adds them in pairs (`pmaddwd`) in one instruction.
  Each weight row has one float scale; the input vector is rounded to
  16-bit whole numbers as large as they can be without a 32-bit sum
  overflowing; one float multiply per row gives the result. Attention
  works the same way: keys are bytes, one position per row, and values are
  kept transposed, so both halves are rows times a vector. Only normalising
  and the softmax stay in floating point.
- **4-bit weights, no unpacking.** Each group of 16 weights is stored as
  four 16-bit words, word k holding weights k, k+4, k+8 and k+12. Masking
  the low nibble of all four gives weights 0-3, ready for `pmaddwd`;
  shifting by 4, 8 and 12 gives the rest. The nibbles are weight plus 8, so
  they need no sign handling. The loop is written as the instruction pairs
  the Pentium should run: 64 weights in 39 cycles.
- **Asking memory the right way.** A 32-byte line from memory takes about
  45 cycles asked for alone, but about 30 right after the line before it.
  So before the loops run over the next rows, one number of each of their
  lines is read, 48 lines in a row (`warm()`). And a store to a line not in
  the cache goes out to memory by itself, so a buffer is read before it is
  filled. From memory the 4-bit loop takes 19.6 cycles per 16 weights,
  where its first version took 26 to 35. Later processors do both by
  themselves.
- **The hidden layer by columns.** A hidden unit below 0 counts as 0, and
  only about one in 17 is above 0. So the table after it is kept a
  second time by columns (made when the file is loaded), and only the
  columns of the units above 0 are added, two in one pass.
- **Looking back.** Each new letter is compared with every letter before
  it, in each of the 6 heads of the 9 layers. The keys of one head lie one
  after the other, so their lines can be asked for together. There is no
  `exp` (the C library's takes 243 cycles): a table of 256 powers of 2
  and the float's exponent bits do it, good to one part in a million.
  There are no divisions, the largest of many floats is found by comparing
  their bits as whole numbers, and shares that round to 0 are skipped, 32
  positions at a time.
- **Reading eight letters at a time.** The letters of a question are known
  before the network starts, so up to eight go through each layer together
  (`little_read_many`): each weight row comes from memory once and is
  multiplied by all eight while it is in the level 1 cache, with bit for
  bit the same result as one at a time. Over 144 letters,
  eight at a time take 60 ms a letter, one at a time 79 ms.
- **Smaller things.** gcc 3.4 turns every float-to-int cast into two
  changes of the FPU's rounding mode, so Little rounds by adding 1.5 × 2^23
  and reading the float's bits. Tables start on 8-byte boundaries. `emms`
  runs after the MMX loops of a table, because the FPU and MMX share
  registers.

Where the time of a written letter goes (cycles counted around each part):

| Part                                   | Letters 0 to 24 | Letters 480 to 504 |
|----------------------------------------|-----------------|--------------------|
| 4-bit tables times a vector            | 62.3 ms         | 63.3 ms            |
| looking back: keys                     | 1.1 ms          | 17.9 ms            |
| looking back: scores and shares        | 0.4 ms          | 13.8 ms            |
| looking back: mix of values            | 2.7 ms          | 11.7 ms            |
| hidden layer: units above 0            | 5.5 ms          | 5.6 ms             |
| looking back: shares as whole numbers  | 0.1 ms          | 4.0 ms             |
| scaling row sums                       | 2.4 ms          | 2.5 ms             |
| storing keys and values                | 1.8 ms          | 1.8 ms             |
| rounding vectors to whole numbers      | 1.6 ms          | 1.8 ms             |
| normalising                            | 1.0 ms          | 1.0 ms             |
| letters table (8-bit)                  | 0.5 ms          | 0.5 ms             |
| all of these                           | 79.5 ms         | 123.9 ms           |

The 4-bit tables read in full for every letter written are 5.3 MB, in
62 ms: 86 MB/s.
While answering, each letter depends on the one before, so only fewer bytes
per weight, a smaller network or faster memory can make that part faster.

The MMX loops were first written on TINY's 367,000-weight network, where
100 test questions took 115 s in floating point (as TINY did on DOS) and
35 s with MMX, with the same score.

**Same results everywhere.** Other CPUs run plain C that computes the same
whole numbers, and on one CPU MMX and plain C give the same answers. Between
the Pentium's FPU and a 64-bit CPU the floating point parts can differ in the
last bits; where two letters nearly tie, the answer then goes on
differently: 4 to 7 of 400 test answers differ between a 32-bit and a
64-bit build.

**Ideas not tried.** Faster memory timings in the BIOS; and a board whose
level 2 cache works, where a layer's tables that fit in it should come
much faster.

## Train it yourself

The `training` folder is the complete training kit: the facts, the
generators that turn them into questions and answers in many wordings
(`questions.py`, `mix.py`), and the PyTorch training script (`train.py`).
Add your own facts to `training/facts/` (format in `training/README.md`).
The weight file format is described in `training/weights.py`.

`train.py` trains the layer weights at 4 bits from the start, rounding
them in every step exactly as the export stores them. Besides the
hand-written facts the network learns from:

- **Modern knowledge** from [Wikidata](https://www.wikidata.org) (CC0):
  famous people, inventions and discoveries, companies, books, films,
  characters, cities, mountains, rivers, moons, World Cups and Olympic
  Games. Land borders and world regions come from
  [Natural Earth](https://www.naturalearthdata.com) (public domain).
- **About 1,300 children's and young adult books** from Project Gutenberg,
  public domain in the United States, read as they are and as stories and
  dialogue. Paragraphs with racial slurs or caricatured dialect are left
  out, and so are books with many of them.
- **Short stories** from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  (CDLA-Sharing-1.0), written by GPT-4 in the words a small child knows:
  the 8,525 of 150 to 400 letters, so a story fits in Little's window.
- **Everyday talk**: the 30 dialogues of *Everyday Conversations: Learning
  American English* (U.S. State Department, public domain), the 30
  interviews of *American Teens Talk!* by Nancy Ackles (reproduced with
  attribution), and short helper answers to everyday questions from
  HuggingFaceTB's *everyday-conversations-llama3.1-2k* (Apache-2.0).

It wants a CUDA GPU. The downloads take about an hour:

```
cd training
python3 -m venv .venv && .venv/bin/pip install torch numpy   # a CUDA build of torch
python3 build_facts.py fetch && python3 build_facts.py build  # facts/*.tsv from Wikidata
python3 books.py select && python3 books.py fetch && python3 books.py build
python3 stories.py fetch && python3 stories.py build             # 2.2 GB
.venv/bin/python train.py train 300 runs/v7.pt --shape 384,9,6,1536 --eval-every 30
.venv/bin/python train.py train 600 runs/v13.pt --resume runs/v7.pt --context 512 --lr 5e-4 --eval-every 120
.venv/bin/python train.py export runs/v13.pt ../little.bin
```

The released network, v0.13, was trained like that: 5 hours with 256 letters of
context, then 10 hours grown to 512, 15 hours on an RTX PRO 4500 in all.
On the 2,625 questions held back for testing:

| Questions held back for testing   | Right |
|-----------------------------------|-------|
| everything below together         | 74.0% |
| modern facts, new phrasings        | 93%   |
| "what did X write / invent"        | 55%   |
| tables (capitals, animals, words)  | 85%   |
| numbers, letters, "I don't know"   | 71 to 100% |
| one-off hand-written facts         | 49%   |
| date and time, its tools           | 93 to 100% |
| greetings                          | 70 to 86% |
| Linux commands                     | 62%   |
| accented names, typed either way   | 61%   |
| other languages ("I only speak English") | 83% |
| a short story, about what was asked | 61%   |
| holiday recipes, other dishes      | 98%   |
| a poem, an email: "I can't"        | 93%   |

Apart from those, 18 questions as people typed them, some after other
turns (`training/asked.txt`): 15 right.

It reads children's books it never saw at 1.45 bits per letter. It still
mixes up names it half knows and knows nothing after its data.

### What the training would have taken in 1998

Little runs on a 1998 PC, but it could not have been trained on one. Its
two runs did 1.6×10¹⁸ operations (15.8 billion letters, counting the
padding in each batch), so the GPU sustained about 30 TFLOPS, about a
seventh of its tensor peak. The same work on the computers of 1998, and on
GPT-1's:

| Machine | Speed (peak) | At peak | Realistic |
|---|---|---|---|
| Pentium MMX 233 (x87), the PC Little runs on | 0.23 GFLOPS | ~217 years | ~432 years |
| Pentium II 450 (x87, no SSE yet) | 0.45 GFLOPS | ~112 years | ~225 years |
| DEC Alpha 21264, 600 MHz | 1.20 GFLOPS | ~42 years | ~84 years |
| ASCI Red, fastest supercomputer of 1998 | 1.83 TFLOPS | ~10 days | ~14 days |
| GPT-1's machine, 2018: 8 GPUs of 12 TFLOPS | 96 TFLOPS | ~5 hours | ~14 hours |

The realistic column assumes half the peak for the desktop CPUs, about what
tuned matrix code reached on them, and the LINPACK rate (1.34 TFLOPS) for
ASCI Red, which a model this small could not have kept busy, so its time is
a lower bound. Memory was not the obstacle: the weights and the optimizer
state take about 260 MB, which a 1998 workstation could hold.

The last row is the machine OpenAI trained its first GPT on, twenty years
later: "a single 8 GPU machine" for a month, which OpenAI's June 2018 post
counts as 8 GPUs × 30 days × 12 TFLOPS × 0.33 utilization = 0.96
petaflop/s-days. The post calls the GPUs "P600"; 12 TFLOPS (32-bit) fits a
Quadro P6000. It does not say the machine was the DGX-1 (8 Tesla P100s, 170
TFLOPS at 16 bits, no tensor cores) that NVIDIA handed to OpenAI in 2016.
The realistic column uses OpenAI's own 33%. GPT-1's training was about
52 times Little's. One RTX PRO 4500 (about 200 TFLOPS dense at 16 bits)
would do it in about two weeks at OpenAI's 33%, or in about a month at
the rate Little's small model kept it busy.

The figures come from `training/cost.py runs/v7.log runs/v13.log`. How the amount of training text compares with the size of
the network, and with well-known language models, is in
[DATA_SCALE.md](DATA_SCALE.md).

## Licence

Code and hand-written facts: MIT (`LICENSE`). The fact tables built from
Wikidata are CC0; Natural Earth and the books are public domain. See
`DATA_LICENSES.md`.
