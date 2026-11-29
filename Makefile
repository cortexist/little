# Little for Linux. On 32-bit x86 it runs on a 486 or any later PC, tuned for
# the Pentium MMX, and uses MMX for the network's arithmetic when the CPU
# has it; elsewhere, and on CPUs without MMX, plain C gives exactly the same
# results. -mmmx only lets the hand-written MMX loops be compiled; gcc does
# not use MMX by itself in 32-bit code.  make CFLAGS="..." overrides this.

CC      = gcc
MACHINE := $(shell uname -m)
ifneq ($(filter i386 i486 i586 i686,$(MACHINE)),)
CFLAGS  = -Wall -O2 -march=i486 -mmmx -mtune=pentium-mmx -fomit-frame-pointer
else
CFLAGS  = -Wall -O2
endif

little: little.c tui.c little.h letters.h
	$(CC) $(CFLAGS) -o $@ little.c tui.c -lm

clean:
	rm -f little

.PHONY: clean
