/* parts.c - where the time of a written letter goes, at four places in the
   context: cycles counted around each part of the network (see
   make_prof.py), in ms per letter. Built from little-prof.c.
   Usage: parts MODEL [TEXT]    (TEXT talk.txt) */
#define main little_main
#include "little-prof.c"
#undef main

static const char *part[11] = {
    "4-bit tables times a vector", "apply: row sums to floats", "to_ints (vectors to integers)",
    "norm", "remember (keys and values)", "looking back: keys", "looking back: scores, shares",
    "looking back: shares to integers", "looking back: mix of values",
    "8-bit tables (letters table)", "hidden layer: units above 0"
};

static double now(void)
{
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec / 1e6;
}

int main(int argc, char **argv)
{
    static int tok[LITTLE_MAXCTX];
    const char *e, *m = getenv("LITTLE_MMX");
    FILE *f;
    int c, n = 0, p, i, k, top = 504, at[4] = { 0, 160, 320, 480 };
    unsigned long long c0;
    double t, per_ms, sum;

    if (argc < 2) {
        fprintf(stderr, "usage: parts MODEL [TEXT]\n");
        return 2;
    }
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
            tok[n++] = little_token(c);
    fclose(f);
    if (n < little_ctx) {
        fprintf(stderr, "the text has %d letters; this network needs %d\n", n, little_ctx);
        return 1;
    }
    if (little_ctx < 512) {             /* as in speed.c */
        top = little_ctx - 4;
        at[1] = 80 * little_ctx / 256; at[2] = 160 * little_ctx / 256; at[3] = top - 24;
    }

    t = now();                          /* the clock: cycles per ms */
    c0 = tsc();
    while (now() - t < 0.25)
        ;
    per_ms = (double)(tsc() - c0) / ((now() - t) * 1000);

    for (p = 0; p < top; p++)           /* every place once, so it is not empty */
        little_read(tok[p], p);
    printf("%ld weights, context %d, %s, %.0f MHz\n", little_weights, little_ctx,
           little_mmx ? "MMX" : "plain C", per_ms / 1000);
    for (i = 0; i < 4; i++) {
        memset(prof, 0, sizeof(prof));
        t = now();
        for (p = at[i]; p < at[i] + 24; p++) {
            little_read(tok[p], p);
            (void)little_next();
        }
        t = (now() - t) * 1000 / 24;
        printf("letters %3d-%3d: %.1f ms per letter\n", at[i], at[i] + 24, t);
        for (k = 0, sum = 0; k < 11; k++) {
            printf("    %-34s %6.1f ms\n", part[k], prof[k] / per_ms / 24);
            sum += prof[k] / per_ms / 24;
        }
        printf("    %-34s %6.1f ms\n", "all of these", sum);
    }
    return 0;
}
