# Little — a small transformer for old Linux PCs

![Little on the Linux console of a Pentium MMX](little.png)

A question-answering transformer written in C for the Linux console and
ANSI terminals, tuned for the Pentium MMX.

Little is inspired by [TINY 2.1](https://github.com/WollyMonjac/Tiny-2.1),
a tiny question-answering network for DOS in Turbo C. Little is a new
program for a different platform: Linux on PCs from the 486 up, with a
network 30 times bigger, trained on new data. Its hand-written facts
started from TINY's.

- 11 million weights: 8 layers, 336 wide, 256 letters of context, reads
  and writes letter by letter
- 4-bit layer weights (one scale per row), 5.7 MB, mapped into memory
  rather than copied; uses about 7 MB of RAM in all
- MMX integer arithmetic for every matrix product and both halves of
  attention. The program checks the CPU when it starts and says "Little
  MMX" in the title when it uses MMX; other CPUs run plain C that gives
  the same answers
- Questions are read eight letters at a time, sharing each weight read
  from memory, with exactly the same results as one at a time
- A chat screen with streamed answers, history and scrolling, in truecolor
  with rounded boxes where the terminal supports it, and down to 16
  colours and ASCII
- Trained on about 3,500 hand-written facts, 8,400 facts from Wikidata
  and 1,300 public domain children's books, so it can also tell a short
  story or chat like a character in a book. It still makes things up
  confidently.

Written by Fable 5.2 and trained by Opus 5.5.

## Build and run

```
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

On 32-bit x86 `make` builds one program for any PC from the 486 up, tuned
for the Pentium MMX. It uses MMX only if the CPU has it;
`LITTLE_MMX=0 ./little` turns MMX off for comparison. Without MMX the
network is about 15 times slower on the same Pentium (20 test questions:
1,153 s instead of 76 s), with the same answers.

## Speed on a Pentium MMX

All numbers below were measured on one machine: a Pentium MMX at 233 MHz
on an Intel 430TX board with 256 MB of RAM, Linux 2.4.33 and gcc 3.4.6
(`-O2 -march=pentium-mmx -fomit-frame-pointer`; the current build,
`-march=i486 -mmmx -mtune=pentium-mmx`, runs at the same speed).

### What limits the speed

The network reads one letter at a time, and every letter passes through
every weight once. So the time per letter is mostly the time it takes to
read all the weights and multiply them. The Pentium is an in-order CPU with
no prefetch: when a read misses the cache, everything waits for memory.
How fast Little's MMX loop gets through weights, by where they are:

| Weights are in             | 16-byte MMX loop | Cycles per weight |
|----------------------------|------------------|-------------------|
| Level 1 cache (8 KB)       | 179 MB/s         | 1.24              |
| Level 2 cache (128 KB)     | 69 MB/s          | 3.2               |
| Main memory (8 MB)         | 67 MB/s          | 3.3               |

The board's level 2 cache barely helps. Once a network is bigger than
the 16 KB level 1 cache, about 67 MB/s of weights is the ceiling, however
the arithmetic is arranged. That is why the big network stores its layer
weights in 4 bits: it halves the bytes read per letter.

### Whole numbers instead of floating point

The Pentium's FPU is slow, and MMX can multiply four pairs of 16-bit
numbers and add them in pairs (`pmaddwd`) in one instruction. So Little does
every matrix product in whole numbers:

- Each weight row is stored as signed bytes (or 4-bit values) with one
  float scale per row.
- Before a product, the input vector is rounded to 16-bit whole numbers
  with one scale for the whole vector. They are made as large as possible
  without any 32-bit sum overflowing: at most 16383, and less for long
  rows (2^31 / (row length x 128)).
- MMX sums each row into a 32-bit whole number. One float multiply per row,
  by the two scales, gives the result.
- `emms` runs after each MMX block, because the FPU and MMX share registers.

Both parts of attention use the same loop. Keys are kept as bytes, a
position per row, so "how well does each earlier letter fit" is rows times
the question vector. Values are kept transposed, one row per number with
the positions across, so "the mix of earlier values" is also rows times a
vector: the attention weights, rounded to whole numbers, padded to a
multiple of 8 positions. Only normalising and the softmax stay in floating
point.

### The 8-bit loop

MMX has no instruction to widen signed bytes into words. The obvious way,
unpacking a byte into the top of a word and shifting it down
(`punpcklbw` + `psraw`), needs four shift-unit instructions per 8 bytes, and
the Pentium has only one shift unit. Little instead compares the bytes with
zero (`pcmpgtb`, which runs in the other unit) to get a byte of 0xFF for
each negative weight, and unpacks each weight next to its sign byte. That is
a correctly signed word in two shift-unit instructions. The loop also takes
16 bytes per turn with two separate sums, so one half's multiply can run
while the other half is unpacked.

| Loop variant                         | Level 1 cache | Main memory |
|--------------------------------------|---------------|-------------|
| unpack + shift, 8 bytes a turn       | 106 MB/s      | 53-66 MB/s  |
| compare for the sign, 8 bytes a turn | 126 MB/s      | 64 MB/s     |
| compare, 16 bytes a turn, two sums   | 179 MB/s      | 67 MB/s     |

All three give the same sums (checked on rows of 8 to 520 bytes).

### The 4-bit loop

Unpacking nibbles one by one would cost more than reading bytes. So the
file stores each group of 16 weights as four 16-bit words, word k holding
weights k, k+4, k+8 and k+12 in its four nibbles. Masking the low nibble of
all four words gives weights 0-3 as words, ready for `pmaddwd`; shifting the
words right by 4, 8 and 12 gives the rest. That is three shifts and three
masks per 16 weights, with no unpacking. The nibbles are stored as weight
plus 8 (0 to 15), so they need no sign handling; the program subtracts 8
times the sum of the inputs, once per vector.

### Smaller things

- **Rounding.** gcc 3.4 turns every float-to-int cast into two changes of
  the FPU's rounding mode, which stalls the Pentium. Little rounds by adding
  1.5 x 2^23 and reading the float's bits instead (`nearest()` in `little.c`).
- **Shared inputs.** The key, value and query tables of a layer read the
  same vector, so it is rounded to whole numbers once.
- **No copying.** The weight file is mapped into memory and used in place.
  Every table starts on an 8-byte boundary, so MMX reads are aligned.
  The file is read through once at start-up so the first answer is not
  slow.
- **Same results everywhere.** Other CPUs run a plain C version of the
  loops that computes exactly the same whole numbers. Only the floating
  point parts can differ in the last bit between the Pentium's FPU and a
  modern CPU, which once changed a letter in a nonsense answer out of 100.

### Results

The MMX loops were first written and tuned on TINY's 367,000-weight network
(8-bit), 100 test questions:

| Version                                   | Time  | Letters/s in the chat |
|-------------------------------------------|-------|-----------------------|
| floating point (as TINY did on DOS)       | 115 s | about 35              |
| MMX, first version                        | 43 s  |                       |
| MMX, tuned loops and rounding             | 35 s  | 90 to 120             |

The score on the 780 held-back test questions stayed the same: 61.5% in
floating point, 61.3% with MMX, and 768 of 780 answers are identical.

The 11-million-weight network (width 336, 8 layers, 6 heads, middle 1344,
256 letters of context), measured with random weights so that every answer
runs to the full 256 letters. Times are averages over all 256 positions;
letters late in a long answer cost a little more, because attention looks
back at more letters.

| Layer weights | File   | Time per letter | Letters/s | Memory used |
|---------------|--------|-----------------|-----------|-------------|
| 8-bit         | 11.1 MB | 171 ms         | 5.8       | not measured |
| 4-bit         | 5.7 MB  | 119 ms         | 8.4       | 7.2 MB      |

Where the 4-bit network's time goes (gprof, one full-length answer):

| Part                                       | Share |
|--------------------------------------------|-------|
| 4-bit matrix products (`row_sums4`)        | 69%   |
| attention and the 8-bit output table (`row_sums`) | 10% |
| softmax, residuals and other floating point (`little_read`) | 6% |
| scaling row sums (`apply`)                 | 6%    |
| rounding vectors to whole numbers (`to_ints`, `nearest`) | 7% |
| normalising, storing keys and values       | 2%    |

The 4-bit products read 5.4 MB per letter in about 82 ms: 66 MB/s, the
memory ceiling measured above. While answering, each letter depends on the
one before, so faster instructions cannot help there; only fewer bytes per
weight, a smaller network or faster memory can.

The plain C build gives exactly the same answers as the MMX build on the
Pentium, for 8-bit and 4-bit files. A test feeds both loops packed rows
whose sums NumPy computed independently.

### Reading the question several letters at a time

The letters of a question are all known before the network starts, so up
to eight of them go through each layer together (`little_read_many`). Each
weight row comes from memory once and is then multiplied by all eight
letters' vectors while it is in the level 1 cache. The answer letters
still go one at a time.

- **Two letters per unpack.** A 4-bit loop (`dot4x2`) unpacks each 16
  weights once and multiplies them by two letters' vectors.
- **Schedule for the multiplier.** The Pentium needs three cycles for a
  `pmaddwd` result, and its pipelines run in order, so an add that uses the
  result straight away stalls. The first version of `dot4x2` did that and
  took 39 cycles per 16 weights for two letters, slower than running the
  one-letter loop twice (31). Reordered so each result is added a few
  instructions later, it takes 24.
- **Column slices.** The letters' parts of a 512-column slice are copied
  next to each other, so they stay in the cache while the weight rows
  stream past. Left 2.7 KB apart, eight vectors fall on too few cache sets
  and push each other out.
- **Same numbers.** The whole-number sums are the same as one letter at a
  time, and the floating point is done in the same order, so the result is
  bit for bit the same: the scores and every stored key and value were
  compared on the Pentium for 1 to 8 letters at a time.

Reading a 144-letter question with the 11-million-weight network:

| Letters at a time | Time per question letter |
|-------------------|--------------------------|
| 1                 | 111 ms                   |
| 2                 | 92 ms                    |
| 4                 | 77 ms                    |
| 8                 | 72 to 78 ms              |

With eight letters, the products cost about 15 to 19 cycles per 16
weights per letter: about 12 for the arithmetic and the rest for waiting
on memory, which the Pentium cannot overlap with work. Attention, rounding
and normalising are still done letter by letter and are now about a
quarter of the time, so the gain stops at about a third. A four-letter
loop was also tried: it saved only 5% of the arithmetic (11.0 against 11.6
cycles per 16 weights per letter) and was not kept.

Seven ordinary questions with short answers took 35.2 s one letter at a
time and 26.8 s eight at a time, with the same answers. TINY's small
network read questions 27% faster.

### Ideas not tried

- Faster memory timings in the BIOS (SDRAM CAS latency, burst timing) may
  raise the 66 MB/s ceiling.
- The softmax uses the C library's `exp`, about 1.6 million calls per
  long answer; a table would be faster but is only part of 6%.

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
  paintings, cities, mountains, rivers, moons, World Cups and Olympic
  Games, about 8,400 facts. Land borders and world regions come from
  [Natural Earth](https://www.naturalearthdata.com) (public domain).
- **About 1,300 children's and young adult books** from Project Gutenberg,
  public domain in the United States. The network reads them, learns to
  answer "tell me a story about a fox" with a paragraph, and learns to
  answer one character's words with the next character's. Paragraphs with
  racial slurs or caricatured dialect are left out, and so are books with
  many of them.
- **Everyday talk** from two U.S. State Department books for English
  learners: the 30 short dialogues of *Everyday Conversations: Learning
  American English* (public domain; greetings, shopping, directions, the
  doctor), and the 30 interviews of *American Teens
  Talk!* by Nancy Ackles (reproduced with attribution), where teenagers
  answer questions about school, family and weekends. In
  `training/talk/`; not yet in the released network.

It wants a CUDA GPU. The downloads take about an hour:

```
cd training
python3 -m venv .venv && .venv/bin/pip install torch numpy   # a CUDA build of torch
python3 build_facts.py fetch && python3 build_facts.py build  # facts/*.tsv from Wikidata
python3 books.py select && python3 books.py fetch && python3 books.py build
.venv/bin/python train.py train 180 runs/v3.pt --eval-every 30
.venv/bin/python train.py export runs/v3.pt ../little.bin
```

`books.py select` writes `books.tsv`; the one in the repository is the
list used. The full-precision network (44 MB) is not in the repository.

Three hours on an RTX PRO 4500 (184,000 steps of 256 examples):

| Questions held back for testing | Right |
|---------------------------------|-------|
| everything below together       | 73.4% |
| modern facts, new phrasings     | 72%   |
| "what did X write / invent"     | 35%   |
| tables (capitals, animals, words) | 83% |
| numbers, letters, "I do not know" | 85 to 98% |
| one-off hand-written facts      | 38%   |

It reads children's books it never saw at 1.46 bits per letter. At
creativity 5 it answers "tell me a story about a fox" with a new sentence
or two in the style of the books, and answers "Where are you going?" as a
character might. It still mixes up names it half knows ("Alice was
written by Lewis Percis") and knows nothing after its data: it thinks
George Washington is president.

The released network was trained before the move from TINY, so it still
calls itself Tiny and thinks it runs on DOS; the facts in
`training/facts/` now describe Little on Linux. With those facts the same
network scores 72.6%.

### What the training would have taken in 1998

Little runs on a 1998 PC, but it could not have been trained on one. The
latest run (v6) took 4 hours on an RTX PRO 4500: 244,753 steps of 256
examples, about 5.9 billion letters, 11.0 million weights. That is about
4.1×10¹⁷ operations, counting the padding in each batch, so the GPU
sustained about 28 TFLOPS, roughly a seventh of its tensor peak. The same
work on the computers of 1998:

| Machine | Speed (peak) | At peak | Realistic |
|---|---|---|---|
| Pentium MMX 233 (x87), the PC Little runs on | 0.23 GFLOPS | ~55 years | ~110 years |
| Pentium II 450 (x87, no SSE yet) | 0.45 GFLOPS | ~29 years | ~57 years |
| DEC Alpha 21264, 600 MHz | 1.20 GFLOPS | ~11 years | ~22 years |
| ASCI Red, fastest supercomputer of 1998 | 1.83 TFLOPS | ~3 days | ~4 days |

The realistic column assumes half the peak for the desktop CPUs, about what
tuned matrix code reached on them, and the LINPACK rate (1.34 TFLOPS) for
ASCI Red. A model this small could not have kept ASCI Red's 9,152 CPUs busy,
so its time is a lower bound. Memory was not the obstacle: the weights and
the optimizer state take about 180 MB, which a 1998 workstation could hold.
The figures come from `training/cost.py runs/v6.log`.

How the amount of training text compares with the size of the network, and
with well-known language models, is in [DATA_SCALE.md](DATA_SCALE.md).

## Licence

Code and hand-written facts: MIT (`LICENSE`). The fact tables built from
Wikidata are CC0; Natural Earth and the books are public domain. See
`DATA_LICENSES.md`.
