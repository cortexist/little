# Checks and benchmarks of Little; README.md here says what each one does.
#   make                  build them
#   make check            run the checks
#   make compare OLD=DIR  the answers that another version gives differently
#   make M32=1 ...        a 32-bit x86 build on a 64-bit PC, with the MMX code
# MODEL=FILE picks the network for check and compare (../little.bin).

CC      = gcc
MACHINE := $(shell uname -m)
X86     := $(filter i386 i486 i586 i686,$(MACHINE))
ifdef M32
CC      = gcc -m32
X86     := i686
endif
ifneq ($(X86),)
CFLAGS  = -Wall -O2 -march=i486 -mmmx -mtune=pentium-mmx -fomit-frame-pointer
else
CFLAGS  = -Wall -O2
endif
ifdef M32
CFLAGS += -fno-pie -no-pie
endif
PYTHON  := $(shell which python3 2>/dev/null || which python)
MODEL   = ../little.bin
OLD     =
LITTLE  = ../little.c ../tui.c ../little.h ../letters.h

TOOLS   = little little-dump selftest speed batch letters
X86ONLY = parts kernels libm-exp mem-lines mem-mmx mem-stores mem-cache
ifneq ($(X86),)
TOOLS  += $(X86ONLY)
endif

all: $(TOOLS)

little: $(LITTLE)
	$(CC) $(CFLAGS) -o $@ ../little.c ../tui.c -lm

little-dump.c: ../little.c make_dump.py
	$(PYTHON) make_dump.py ../little.c $@

little-prof.c: ../little.c make_prof.py
	$(PYTHON) make_prof.py ../little.c $@

little-dump: little-dump.c ../tui.c ../little.h
	$(CC) $(CFLAGS) -I.. -o $@ little-dump.c ../tui.c -lm

parts: parts.c little-prof.c tsc.h ../tui.c ../little.h
	$(CC) $(CFLAGS) -I.. -o $@ parts.c ../tui.c -lm

selftest speed batch kernels: %: %.c tsc.h $(LITTLE)
	$(CC) $(CFLAGS) -o $@ $< ../tui.c -lm

letters: letters.c $(LITTLE)
	$(CC) $(CFLAGS) -o $@ letters.c -lm

libm-exp mem-lines mem-mmx mem-stores mem-cache: %: %.c tsc.h
	$(CC) $(CFLAGS) -o $@ $< -lm

check: little little-dump selftest letters
	sh check.sh $(MODEL)

compare: little-dump
	CC="$(CC)" CFLAGS="$(CFLAGS)" PYTHON="$(PYTHON)" sh compare.sh "$(OLD)" $(MODEL)

clean:
	rm -f little little-dump selftest speed batch letters $(X86ONLY) little-dump.c little-prof.c
	rm -rf out

.PHONY: all check compare clean
