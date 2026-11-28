/* mem-lines.c - how long a cache line takes from memory: asked for alone,
   two or four at once, with work between, and 384 bytes apart. Reads an
   8 MB block twice; the second pass is the one to read.
   Usage: mem-lines */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tsc.h"
#define N (8 * 1024 * 1024)
int main(void)
{
    unsigned char *m = malloc(N + 4096), *p;
    unsigned long long t;
    int n, a, d, rep;
    m = (unsigned char *)(((unsigned long)m + 4095) & ~4095UL);
    memset(m, 1, N);
    for (rep = 0; rep < 2; rep++) {
        /* one line per turn */
        p = m; n = N / 32; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%eax\n addl $32, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "eax", "cc", "memory");
        t = tsc() - t; printf("one line a turn:                      %5.1f cycles per line\n", (double)t / (N / 32));
        /* two lines in one pair of instructions */
        p = m; n = N / 64; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%eax\n movl 32(%0), %%edx\n addl $64, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "eax", "edx", "cc", "memory");
        t = tsc() - t; printf("two lines in a pair:                  %5.1f cycles per line\n", (double)t / (N / 32));
        /* four lines in two pairs */
        p = m; n = N / 128; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%eax\n movl 32(%0), %%edx\n movl 64(%0), %%eax\n movl 96(%0), %%edx\n addl $128, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "eax", "edx", "cc", "memory");
        t = tsc() - t; printf("four lines in two pairs:              %5.1f cycles per line\n", (double)t / (N / 32));
        /* one line, then 40 cycles of work in registers */
        p = m; n = N / 32; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%eax\n movl $20, %%edx\n 2:\n decl %%edx\n jnz 2b\n addl $32, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "eax", "edx", "cc", "memory");
        t = tsc() - t; a = (int)(t / (N / 32));
        p = m; n = N / 32; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%eax\n movl $20, %%edx\n 2:\n decl %%edx\n jnz 2b\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "eax", "edx", "cc", "memory");
        t = tsc() - t; d = (int)(t / (N / 32));
        printf("one line and work between:            %5d cycles per line, of which work %d, so the line costs %d\n", a, d, a - d);
        /* lines 384 bytes apart, as keys are */
        p = m; n = N / 384; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%eax\n addl $384, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "eax", "cc", "memory");
        t = tsc() - t; printf("one line every 384 bytes:             %5.1f cycles per line\n", (double)t / (N / 384));
        p = m; n = N / 384; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%eax\n movl 32(%0), %%edx\n addl $384, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "eax", "edx", "cc", "memory");
        t = tsc() - t; printf("two lines every 384 bytes, in a pair: %5.1f cycles per line\n", (double)t / (N / 384) / 2);
        p = m; n = N / 384; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%eax\n nop\n movl 32(%0), %%edx\n nop\n addl $384, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "eax", "edx", "cc", "memory");
        t = tsc() - t; printf("two lines every 384 bytes, apart:     %5.1f cycles per line\n", (double)t / (N / 384) / 2);
    }
    return 0;
}
