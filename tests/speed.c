/* speed.c - writing and reading speed on a real conversation, at several
   places in the context. The text (questions and answers, one per line) is
   fed to the network as one long conversation. Writing is one letter at a
   time with the best letter picked after each, as in an answer; reading is
   eight letters at a time, as a question is read. Each is timed over 24 or
   64 letters, and the best of the runs is shown.
   Usage: speed MODEL [TEXT [RUNS]]    (TEXT talk.txt, RUNS 3; LITTLE_MMX=0
   for plain C) */
#define main little_main
#include "../little.c"
#undef main

static double now(void)
{
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec / 1e6;
}

static int cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv)
{
    static int tok[LITTLE_MAXCTX];
    const char *e, *m = getenv("LITTLE_MMX");
    FILE *f;
    int c, n = 0, p, i, k, r, runs = argc > 3 ? atoi(argv[3]) : 3, top;
    int at[4] = { 0, 160, 320, 480 }, ra[3] = { 0, 200, 400 };
    double w[4][9], rd[3][9], t = 0;

    if (argc < 2) {
        fprintf(stderr, "usage: speed MODEL [TEXT [RUNS]]\n");
        return 2;
    }
    if (runs < 1 || runs > 9)
        runs = 3;
    little_mmx = cpu_has_mmx() && !(m && strcmp(m, "0") == 0);
    e = little_load(argv[1], NULL);
    if (e) {
        fprintf(stderr, "%s: %s\n", argv[1], e);
        return 1;
    }
    f = fopen(argc > 2 ? argv[2] : "talk.txt", "r");
    if (!f) {
        fprintf(stderr, "cannot open the text\n");
        return 1;
    }
    while (n < little_ctx && (c = getc(f)) != EOF)
        if (c == '\n')
            tok[n++] = LITTLE_END;
        else if (c >= 32 && c < 127)
            tok[n++] = LITTLE_TOKEN(c);
    fclose(f);
    if (n < little_ctx) {
        fprintf(stderr, "the text has %d letters; this network needs %d\n", n, little_ctx);
        return 1;
    }
    top = 504;                          /* where the last windows end */
    if (little_ctx < 512) {             /* for 256: as in the README */
        top = little_ctx - 4;
        at[1] = 80 * little_ctx / 256; at[2] = 160 * little_ctx / 256; at[3] = top - 24;
        ra[1] = (96 * little_ctx / 256) & ~7; ra[2] = (top - 64) & ~7;
    }
    printf("%ld weights, context %d, %s\n", little_weights, little_ctx, little_mmx ? "MMX" : "plain C");
    for (r = 0; r < runs; r++) {
        for (p = 0; p < top; p++) {
            for (i = 0; i < 4; i++)
                if (p == at[i])
                    t = now();
            little_read(tok[p], p);
            (void)little_next();
            for (i = 0; i < 4; i++)
                if (p == at[i] + 23)
                    w[i][r] = (now() - t) * 1000 / 24;
        }
        for (p = 0, k = 0; p + 8 <= top && k < 3; p += 8) {
            if (p == ra[k])
                t = now();
            little_read_many(tok + p, p, 8);
            if (p == ra[k] + 56)
                rd[k++][r] = (now() - t) * 1000 / 64;
        }
    }
    for (i = 0; i < 4; i++) {
        qsort(w[i], runs, sizeof(double), cmp);
        printf("writing, letters %3d-%3d: %6.1f ms per letter (%5.2f letters/s), slowest run %6.1f\n",
               at[i], at[i] + 24, w[i][0], 1000 / w[i][0], w[i][runs - 1]);
    }
    for (i = 0; i < 3; i++) {
        qsort(rd[i], runs, sizeof(double), cmp);
        printf("reading, letters %3d-%3d: %6.1f ms per letter (%5.2f letters/s), slowest run %6.1f\n",
               ra[i], ra[i] + 64, rd[i][0], 1000 / rd[i][0], rd[i][runs - 1]);
    }
    return 0;
}
