/* kernels.c - cycles of little.c's MMX loops, with their numbers in the
   level 1 cache and with them coming from memory (an 8 MB block), three
   passes. The first pass from memory also pays for the block's first
   touch; read the later ones.
   Usage: kernels */
#define main little_main
#include "../little.c"
#undef main
#include "tsc.h"

#if LITTLE_X86
#define MB8 (8192 * 1024)

int main(void)
{
    static short x[2048] __attribute__((aligned(32)));
    static int o[4096] __attribute__((aligned(32)));
    static const char *name[7] = {
        "4-bit rows of 384 (per 16 weights)", "keys one after the other (per key)",
        "keys 384 bytes apart (per key)", "values, 512 of 512 (per 16 bytes)",
        "values, 96 of 512 (per 16 bytes)", "two columns (per 16 weights a column)",
        "keys, loop only, lines not asked first"
    };
    const unsigned char *col, *col2;
    unsigned char *m;
    unsigned long long t;
    double c[7][2];
    int i, r, rep, rows, pass, cold, k;

    if (!cpu_has_mmx()) {
        printf("this CPU has no MMX\n");
        return 0;
    }
    little_mmx = 1;
    m = get_aligned(MB8);
    for (i = 0; i < MB8; i++)
        m[i] = (unsigned char)(i * 7 + (i >> 9));
    for (i = 0; i < 2048; i++)
        x[i] = (short)(i * 37 % 16000);
    for (pass = 0; pass < 3; pass++) {
        for (cold = 0; cold < 2; cold++) {
            rows = cold ? MB8 / 192 : 16; rep = cold ? 1 : 3000;
            t = tsc();
            for (r = 0; r < rep; r++)
                for (k = 0; k < rows; k += 1536)
                    row_sums4(m + k * 192, rows - k < 1536 ? rows - k : 1536, 384, x, o);
            c[0][cold] = (double)(tsc() - t) / ((double)rep * rows * 24);

            rows = cold ? MB8 / 64 : 48; rep = cold ? 1 : 3000;
            t = tsc();
            for (r = 0; r < rep; r++)
                for (k = 0; k < rows; k += 512)
                    rows_u8(m + k * 64, rows - k < 512 ? rows - k : 512, 64, 64, x, o);
            c[1][cold] = (double)(tsc() - t) / ((double)rep * rows);

            rows = cold ? MB8 / 384 : 8; rep = cold ? 1 : 10000;
            t = tsc();
            for (r = 0; r < rep; r++)
                for (k = 0; k < rows; k += 512)
                    rows_u8(m + k * 384, rows - k < 512 ? rows - k : 512, 64, 384, x, o);
            c[2][cold] = (double)(tsc() - t) / ((double)rep * rows);

            rows = cold ? MB8 / 512 : 4; rep = cold ? 1 : 3000;
            t = tsc();
            for (r = 0; r < rep; r++)
                for (k = 0; k < rows; k += 64)
                    rows_u8(m + k * 512, rows - k < 64 ? rows - k : 64, 512, 512, x, o);
            c[3][cold] = (double)(tsc() - t) / ((double)rep * rows * 32);

            rows = cold ? MB8 / 512 : 16; rep = cold ? 1 : 3000;
            t = tsc();
            for (r = 0; r < rep; r++)
                for (k = 0; k < rows; k += 64)
                    rows_u8(m + k * 512, rows - k < 64 ? rows - k : 64, 96, 512, x, o);
            c[4][cold] = (double)(tsc() - t) / ((double)rep * rows * 6);

            rep = 20000;
            t = tsc();
            for (r = 0; r < rep; r += 2) {
                col = m + (cold ? (r * 7919 % 40000) * 192 : 0);
                col2 = m + (cold ? ((r + 1) * 7919 % 40000) * 192 : 192);
                warm(col, 192);
                warm(col2, 192);
                col_add4x2(col, col2, 384, 1234, 4321, o);
            }
            mmx_end();
            c[5][cold] = (double)(tsc() - t) / ((double)rep * 24);

            rows = cold ? MB8 / 64 : 48; rep = cold ? 1 : 3000;
            t = tsc();
            for (r = 0; r < rep; r++)
                for (k = 0; k < rows; k += 512)
                    rows64_u8_mmx(m + k * 64, rows - k < 512 ? rows - k : 512, 64, x, o);
            mmx_end();
            c[6][cold] = (double)(tsc() - t) / ((double)rep * rows);
        }
        for (k = 0; k < 7; k++)
            printf("%-40s cache %6.1f  memory %6.1f\n", name[k], c[k][0], c[k][1]);
        printf("\n");
    }
    return 0;
}
#else
int main(void)
{
    printf("no MMX code in this build\n");
    return 0;
}
#endif
