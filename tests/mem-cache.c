/* mem-cache.c - how fast blocks of 8 KB to 8 MB are read, by a plain read
   loop and by the first 4-bit loop of little.c (16 weights a turn, its
   lines not asked for first). A block that fits a cache is read many
   times, so it is in the cache after the first; where the speed drops
   shows the size of the caches that work.
   Usage: mem-cache */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include "tsc.h"

#define X87 "st", "st(1)", "st(2)", "st(3)", "st(4)", "st(5)", "st(6)", "st(7)"
static const unsigned long long nibble_mask __attribute__((aligned(8))) = 0x000F000F000F000FULL;

static double now(void)
{
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec / 1e6;
}

/* one 4-bit row times x, 16 weights a turn */
static int dot4(const unsigned char *w, int cols, const short *x)
{
    int n = cols / 16, v;
    __asm__ __volatile__(
        "movq %4, %%mm7\n" "pxor %%mm0, %%mm0\n" "pxor %%mm4, %%mm4\n"
        "1:\n"
        "movq (%1), %%mm1\n" "movq %%mm1, %%mm2\n" "psrlw $4, %%mm2\n" "movq %%mm1, %%mm3\n"
        "pand %%mm7, %%mm1\n" "psrlw $8, %%mm3\n" "pand %%mm7, %%mm2\n" "movq %%mm3, %%mm5\n"
        "pmaddwd   (%2), %%mm1\n" "pand %%mm7, %%mm3\n" "pmaddwd  8(%2), %%mm2\n" "psrlw $4, %%mm5\n"
        "pmaddwd 16(%2), %%mm3\n" "paddd %%mm1, %%mm0\n" "pmaddwd 24(%2), %%mm5\n" "paddd %%mm2, %%mm4\n"
        "addl $8, %1\n" "paddd %%mm3, %%mm0\n" "addl $32, %2\n" "paddd %%mm5, %%mm4\n"
        "decl %3\n" "jnz 1b\n"
        "paddd %%mm4, %%mm0\n" "movq %%mm0, %%mm1\n" "psrlq $32, %%mm1\n" "paddd %%mm1, %%mm0\n" "movd %%mm0, %0\n"
        : "=&r"(v), "+r"(w), "+r"(x), "+r"(n) : "m"(nibble_mask)
        : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm7", X87);
    return v;
}

/* just read: one MMX add per 8 bytes */
static int sum8(const unsigned char *w, int bytes)
{
    int n = bytes / 32, v;
    __asm__ __volatile__(
        "pxor %%mm0, %%mm0\n"
        "1:\n" "paddd (%1), %%mm0\n" "paddd 8(%1), %%mm0\n" "paddd 16(%1), %%mm0\n" "paddd 24(%1), %%mm0\n"
        "addl $32, %1\n" "decl %2\n" "jnz 1b\n" "movd %%mm0, %0\n"
        : "=&r"(v), "+r"(w), "+r"(n) : : "cc", "memory", "mm0", X87);
    return v;
}

int main(void)
{
    static short x[1536] __attribute__((aligned(32)));
    int sizes[] = { 8, 64, 128, 256, 512, 1024, 4096, 8192 }, i, k, r, reps, rows, kb, s = 0;
    unsigned char *m = malloc(8192 * 1024 + 64);
    unsigned long long c;
    double t;

    m = (unsigned char *)(((unsigned long)m + 31) & ~31UL);
    memset(m, 0x35, 8192 * 1024);
    for (i = 0; i < 1536; i++)
        x[i] = (short)(i * 7 % 1000);
    for (i = 0; i < 8; i++) {
        kb = sizes[i];
        rows = kb * 1024 / 768;
        reps = 65536 / kb;
        if (reps < 4)
            reps = 4;
        t = now();
        c = tsc();
        for (r = 0; r < reps; r++)
            s += sum8(m, kb * 1024);
        __asm__ __volatile__("emms" : : : X87);
        c = tsc() - c;
        t = now() - t;
        printf("%5d KB  read: %6.1f MB/s %5.1f cycles a line", kb, kb / 1024.0 * reps / t,
               (double)c / (reps * kb * 32.0));
        t = now();
        c = tsc();
        for (r = 0; r < reps; r++)
            for (k = 0; k < rows; k++)
                s += dot4(m + k * 768, 1536, x);
        __asm__ __volatile__("emms" : : : X87);
        c = tsc() - c;
        t = now() - t;
        printf("   4-bit loop: %6.1f MB/s %5.1f cycles per 16 weights\n",
               rows * 768.0 / 1048576 * reps / t, (double)c / (reps * rows * 96.0));
    }
    return s & 1;
}
