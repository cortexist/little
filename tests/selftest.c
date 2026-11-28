/* selftest.c - every MMX loop of little.c against its plain C version, on
   random numbers. The two must give exactly the same whole numbers.
   Usage: selftest */
#define main little_main
#include "../little.c"
#undef main

#if LITTLE_X86
static unsigned char w[64 * 1024] __attribute__((aligned(32)));
static short x[2048] __attribute__((aligned(32)));
static int o1[2048] __attribute__((aligned(32))), o2[2048] __attribute__((aligned(32)));

static int differ(const char *name, int n, int a, int b, int c)
{
    if (memcmp(o1, o2, n * sizeof(int)) == 0)
        return 0;
    printf("%s differs (%d %d %d)\n", name, a, b, c);
    return 1;
}

int main(void)
{
    int i, t, bad = 0, rows, cols, stride, n, v;

    if (!cpu_has_mmx()) {
        printf("selftest: this CPU has no MMX, nothing to compare\n");
        return 0;
    }
    srand(7);
    for (t = 0; t < 400; t++) {
        for (i = 0; i < (int)sizeof(w); i++)
            w[i] = (unsigned char)(rand() >> 3);
        for (i = 0; i < 2048; i++)
            x[i] = (short)(rand() % 32767 - 16383);

        cols = 16 * (1 + rand() % 40);
        rows = 1 + rand() % 40;
        row_sums4_mmx(w, rows, cols, x, o1);
        mmx_end();
        row_sums4_c(w, rows, cols, x, o2);
        bad += differ("row_sums4", rows, rows, cols, 0);

        cols = 8 * (1 + rand() % 60);
        rows = 1 + rand() % 60;
        stride = cols + 8 * (rand() % 20);
        rows_u8_mmx(w, rows, cols, stride, x, o1);
        mmx_end();
        rows_u8_c(w, rows, cols, stride, x, o2);
        bad += differ("rows_u8", rows, rows, cols, stride);

        stride = 64 + 8 * (t % 50);
        rows64_u8_mmx(w, rows, stride, x, o1);
        mmx_end();
        rows_u8_c(w, rows, 64, stride, x, o2);
        bad += differ("rows64_u8", rows, rows, 64, stride);

        stride = cols + 8 * (rand() % 20);
        row_sums_mmx((const signed char *)w, rows, cols, stride, x, o1);
        row_sums_c((const signed char *)w, rows, cols, stride, x, o2);
        bad += differ("row_sums", rows, rows, cols, stride);

        rows = 16 * (1 + rand() % 40);
        for (i = 0; i < rows; i++)
            o1[i] = o2[i] = rand();
        for (i = 0; i < 5; i++) {       /* the last with one column only, as hidden() does */
            int xa = rand() % 16384, xb = i == 4 ? 0 : rand() % 16384;
            int ca = 8 * (rand() % 2000), cb = 8 * (rand() % 2000);
            col_add4x2_mmx(w + ca, w + cb, rows, xa, xb, o1);
            col_add4x2_c(w + ca, w + cb, rows, xa, xb, o2);
        }
        mmx_end();
        bad += differ("col_add4x2", rows, rows, 0, 0);

        cols = 16 * (1 + rand() % 30);
        n = 2048 / cols < LITTLE_BATCH ? 2048 / cols : LITTLE_BATCH;
        n = 1 + rand() % n;
        row4_many_mmx(w, cols, x, n, o1);
        v = dot8_mmx((const signed char *)w, cols, x);
        mmx_end();
        for (i = 0; i < n; i++)
            row_sums4_c(w, 1, cols, x + i * cols, o2 + i);
        bad += differ("row4_many", n, cols, n, 0);
        if (v != dot8_c((const signed char *)w, cols, x)) {
            printf("dot8 differs (%d)\n", cols);
            bad++;
        }
    }
    printf("selftest: %d differences in 400 rounds\n", bad);
    return bad != 0;
}
#else
int main(void)
{
    printf("selftest: no MMX code in this build, nothing to compare\n");
    return 0;
}
#endif
