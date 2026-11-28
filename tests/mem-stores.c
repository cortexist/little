/* mem-stores.c - what a store costs when its line is not in the level 1
   cache, and when the line was read first; and what one store does to a
   run of reads. The second pass is the one to read.
   Usage: mem-stores */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tsc.h"
#define N (8 * 1024 * 1024)
int main(void)
{
    unsigned char *m = malloc(N + 4096), *b = malloc(N + 4096), *small;
    unsigned long long t;
    unsigned char *p, *q;
    int n, pass;
    m = (unsigned char *)(((unsigned long)m + 4095) & ~4095UL);
    b = (unsigned char *)(((unsigned long)b + 4095) & ~4095UL);
    small = b;
    memset(m, 1, N); memset(b, 1, N);
    for (pass = 0; pass < 2; pass++) {
        p = b; n = N / 4; t = tsc();
        __asm__ __volatile__("1:\n movl %%eax, (%0)\n addl $4, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "cc", "memory");
        t = tsc() - t; printf("int writes, one after the other:          %6.1f cycles per write\n", (double)t / (N / 4));
        p = b; n = N / 32; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%edx\n movl %%eax, (%0)\n movl %%eax, 4(%0)\n movl %%eax, 8(%0)\n movl %%eax, 12(%0)\n movl %%eax, 16(%0)\n movl %%eax, 20(%0)\n movl %%eax, 24(%0)\n movl %%eax, 28(%0)\n addl $32, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "edx", "cc", "memory");
        t = tsc() - t; printf("the same, each line read first:           %6.1f cycles per write\n", (double)t / (N / 4));
        p = b; n = N / 32; t = tsc();
        __asm__ __volatile__("1:\n movl %%eax, (%0)\n movl %%eax, 4(%0)\n movl %%eax, 8(%0)\n movl %%eax, 12(%0)\n movl %%eax, 16(%0)\n movl %%eax, 20(%0)\n movl %%eax, 24(%0)\n movl %%eax, 28(%0)\n addl $32, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "edx", "cc", "memory");
        t = tsc() - t; printf("eight writes a turn, no read:             %6.1f cycles per write\n", (double)t / (N / 4));
        p = b; n = N; t = tsc();
        __asm__ __volatile__("1:\n movb %%al, (%0)\n addl $1, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "cc", "memory");
        t = tsc() - t; printf("byte writes, one after the other:         %6.1f cycles per write\n", (double)t / N);
        p = b; n = N / 512; t = tsc();
        __asm__ __volatile__("1:\n movb %%al, (%0)\n addl $512, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : : "cc", "memory");
        t = tsc() - t; printf("byte writes 512 bytes apart:              %6.1f cycles per write\n", (double)t / (N / 512));
        /* a line read from one place and one write to another, as a row of weights and its sum */
        p = m; q = b; n = N / 192; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%edx\n movl 32(%0), %%edx\n movl 64(%0), %%edx\n movl 96(%0), %%edx\n movl 128(%0), %%edx\n movl 160(%0), %%edx\n addl $192, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : "r"(q) : "edx", "cc", "memory");
        t = tsc() - t; printf("six lines read:                           %6.1f cycles per six lines\n", (double)t / (N / 192));
        p = m; q = b; n = N / 192; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%edx\n movl 32(%0), %%edx\n movl 64(%0), %%edx\n movl 96(%0), %%edx\n movl 128(%0), %%edx\n movl 160(%0), %%edx\n movl %%eax, (%2)\n addl $4, %2\n addl $192, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n), "+r"(q) : : "edx", "cc", "memory");
        t = tsc() - t; printf("six lines read, one write elsewhere:      %6.1f cycles per six lines\n", (double)t / (N / 192));
        p = m; q = small; n = N / 192; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%edx\n movl 32(%0), %%edx\n movl 64(%0), %%edx\n movl 96(%0), %%edx\n movl 128(%0), %%edx\n movl 160(%0), %%edx\n movl (%2), %%edx\n movl %%eax, (%2)\n addl $192, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n) : "r"(q) : "edx", "cc", "memory");
        t = tsc() - t; printf("six lines read, one write to a cached line:%5.1f cycles per six lines\n", (double)t / (N / 192));
        p = m; q = b; n = N / 192; t = tsc();
        __asm__ __volatile__("1:\n movl (%0), %%edx\n movl 32(%0), %%edx\n movl 64(%0), %%edx\n movl 96(%0), %%edx\n movl 128(%0), %%edx\n movl 160(%0), %%edx\n movl (%2), %%edx\n movl %%eax, (%2)\n addl $4, %2\n addl $192, %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(n), "+r"(q) : : "edx", "cc", "memory");
        t = tsc() - t; printf("six lines read, write after reading there: %5.1f cycles per six lines\n", (double)t / (N / 192));
    }
    return 0;
}
