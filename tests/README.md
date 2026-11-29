# Tests and benchmarks

The checks, comparisons and measurements behind "Speed on a Pentium MMX"
in the main README. They build from `../little.c` and `../tui.c`; most
tools include `little.c` whole, so they can reach its MMX loops.

```
make                    build them
make check              run the checks
make compare OLD=DIR    the answers that another version gives differently
make M32=1 ...          a 32-bit x86 build on a 64-bit PC, with the MMX code
```

`MODEL=FILE` picks the network for `check` and `compare` (default
`../little.bin`). On a 32-bit x86 PC everything is built; elsewhere the
cycle-counting tools are left out, as is the MMX code. Python 2.4 or later
makes the test copies of `little.c`; the 8-bit check and the chat screen
checks need Python 3 and are skipped without it.

## Checks

`make check` runs `check.sh`:

1. `letters`: every line of `letters.txt` (typed text: UTF-8 with every
   accented letter, sign and alphabet `little.c` knows, some Latin-1 and
   broken bytes) through `little_clean()`, against `letters.out`, which
   `make_letters.py` wrote with `training/letters.py`: the program and the
   training must turn typed text into the same letters.
2. `selftest`: every MMX loop against its plain C version on random
   numbers, 400 rounds. They must give exactly the same whole numbers.
3. The whole network with MMX and with plain C (`LITTLE_MMX=0`) on the
   first 4 questions of `conv.txt`: the scores of every letter must be the
   same to the bit. Plain C is about 19 times slower; on a Pentium MMX at
   233 MHz this takes about two minutes.
4. The network written again with 8-bit tables (`to8.py`, the same
   weights), against the 4-bit file on all of `conv.txt`: the same scores,
   though the 8-bit tables go through other loops and the hidden layer is
   not done by columns.
5. The chat screen in a pseudo-terminal (`chat_smoke.py`): three questions,
   whose answers from `little -b` must appear on the screen, and `/quit`.
6. The chat screen with Chinese, Russian and accented letters
   (`chat_wide.py`), drawn into a small terminal of the test's own where
   East Asian letters take two columns: the input line and its box,
   Backspace on wide letters, a long line wrapped in its bubble.

Scores are compared with `little-dump`, the program with two additions
(`make_dump.py`): `DUMP=FILE` writes the scores of every letter written
(one per token, 148 since v10, 97 before) to FILE, and `FRESH=1` starts every question in a conversation of its own.
`cmpdump.py A.dump B.dump` shows where two dumps part and how close the
best two letters were there.

## Comparing with another version

```
mkdir old && git -C .. archive COMMIT little.c little.h tui.c | tar -x -C old
make compare OLD=old
```

`compare.sh` builds both versions with the dump additions, answers the 400
questions of `q400.txt` (each in a conversation of its own) and prints the
answers that differ. A change in the order or the precision of the floating
point arithmetic changes a few answers where the best two letters nearly
tie: a 32-bit and a 64-bit build of the same program differ in 4 to 7 of
the 400.

## Speed

| Tool | Measures |
|------|----------|
| `speed MODEL [TEXT [RUNS]]` | letters per second on a real conversation (`talk.txt`), writing one letter at a time and reading eight at a time, at three or four places in the context; the best of three runs |
| `batch MODEL [TEXT]` | reading 144 letters 1, 2, 4 and 8 at a time |
| `parts MODEL [TEXT]` | where the time of a written letter goes: cycles counted around each part of the network (a copy of `little.c` from `make_prof.py`) |
| `kernels` | cycles of each MMX loop, with its numbers in the level 1 cache and coming from memory |
| `libm-exp` | cycles of the C library's `exp` |

`LITTLE_MMX=0` makes `speed`, `batch` and `parts` use plain C. Timings on
the Pentium vary by 10 to 20% from one run to the next, so compare two
versions in the same session, and take the best of several runs.

## Memory experiments

Small loops in inline assembly that showed how the Pentium's memory
behaves. Each reads an 8 MB block; read the second pass.

| Tool | Shows |
|------|-------|
| `mem-lines` | a cache line from memory alone, two or four at once, with work between, 384 bytes apart |
| `mem-mmx` | what a line from memory costs inside MMX loops of different shapes |
| `mem-stores` | stores to lines that are not in the cache, and to lines read first |
| `mem-cache` | read speed by block size, 8 KB to 8 MB: where it drops shows which caches work |

## Texts

- `conv.txt`: 29 questions, asked as one conversation
- `talk.txt`: questions and the answers one network gave, read as one text
  of more than 512 letters (for the speed tools)
- `q400.txt`: 400 questions drawn from the training mix, for `compare`
