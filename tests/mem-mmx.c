/* mem-mmx.c - what a cache line from memory costs inside MMX loops of
   different shapes, against the same loop on numbers in the cache.
   Usage: mem-mmx */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tsc.h"
#define N (8 * 1024 * 1024)
#define X87 "st", "st(1)", "st(2)", "st(3)", "st(4)", "st(5)", "st(6)", "st(7)"
static short x[64] __attribute__((aligned(32)));
#define RUN(name, body, step) \
    for (cold = 0; cold < 2; cold++) { \
        p = m; n = cold ? N / (step) : 4096 / (step); rep = cold ? 1 : 2000; t = tsc(); \
        for (r = 0; r < rep; r++) { p = m; k = n; \
            __asm__ __volatile__("1:\n" body "addl $" #step ", %0\n decl %1\n jnz 1b\n" : "+r"(p), "+r"(k) : "r"(x) : "eax", "edx", "cc", "memory", "mm0", "mm1", "mm2", "mm3", X87); } \
        __asm__ __volatile__("emms" : : : X87); \
        t = tsc() - t; c[cold] = (double)t / ((double)rep * n); } \
    printf("%-44s cache %5.1f  memory %5.1f  line costs %5.1f\n", name, c[0], c[1], (c[1] - c[0]) * 32 / (step));
int main(void)
{
    unsigned char *m = malloc(N + 4096), *p;
    unsigned long long t;
    double c[2];
    int n, k, r, rep, cold;
    m = (unsigned char *)(((unsigned long)m + 4095) & ~4095UL);
    memset(m, 1, N);
    RUN("int load, a line a turn", "movl (%0), %%eax\n", 32)
    RUN("mmx load, a line a turn", "movq (%0), %%mm0\n", 32)
    RUN("mmx load, then 8 register instr", "movq (%0), %%mm0\n paddd %%mm0, %%mm1\n paddd %%mm0, %%mm2\n paddd %%mm0, %%mm1\n paddd %%mm0, %%mm2\n paddd %%mm0, %%mm1\n paddd %%mm0, %%mm2\n paddd %%mm0, %%mm1\n paddd %%mm0, %%mm2\n", 32)
    RUN("mmx load, then pmaddwd from cache", "movq (%0), %%mm0\n pmaddwd (%2), %%mm0\n paddd %%mm0, %%mm1\n", 32)
    RUN("mmx load, 4 instr, then pmaddwd from cache", "movq (%0), %%mm0\n movq %%mm0, %%mm2\n movq %%mm0, %%mm3\n psrlw $4, %%mm2\n psrlw $8, %%mm3\n pmaddwd (%2), %%mm0\n paddd %%mm0, %%mm1\n", 32)
    RUN("4 mmx loads of a line, each then pmaddwd", "movq (%0), %%mm0\n pmaddwd (%2), %%mm0\n movq 8(%0), %%mm1\n pmaddwd 8(%2), %%mm1\n movq 16(%0), %%mm2\n pmaddwd 16(%2), %%mm2\n movq 24(%0), %%mm3\n pmaddwd 24(%2), %%mm3\n", 32)
    RUN("int touch, then the same", "movl (%0), %%eax\n movq (%0), %%mm0\n pmaddwd (%2), %%mm0\n movq 8(%0), %%mm1\n pmaddwd 8(%2), %%mm1\n movq 16(%0), %%mm2\n pmaddwd 16(%2), %%mm2\n movq 24(%0), %%mm3\n pmaddwd 24(%2), %%mm3\n", 32)
    RUN("int touch of byte 28, then the same", "movl 28(%0), %%eax\n movq (%0), %%mm0\n pmaddwd (%2), %%mm0\n movq 8(%0), %%mm1\n pmaddwd 8(%2), %%mm1\n movq 16(%0), %%mm2\n pmaddwd 16(%2), %%mm2\n movq 24(%0), %%mm3\n pmaddwd 24(%2), %%mm3\n", 32)
    RUN("the same, last quarter first", "movq 24(%0), %%mm3\n pmaddwd 24(%2), %%mm3\n movq (%0), %%mm0\n pmaddwd (%2), %%mm0\n movq 8(%0), %%mm1\n pmaddwd 8(%2), %%mm1\n movq 16(%0), %%mm2\n pmaddwd 16(%2), %%mm2\n", 32)
    return 0;
}
