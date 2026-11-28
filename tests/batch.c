/* batch.c - reading the first 144 letters of a text 1, 2, 4 and 8 letters
   at a time (little_read_many), the best of three runs each.
   Usage: batch MODEL [TEXT]    (TEXT talk.txt; LITTLE_MMX=0 for plain C) */
#define main little_main
#include "../little.c"
#undef main

#define LETTERS 144

static double now(void)
{
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec / 1e6;
}

int main(int argc, char **argv)
{
    static int tok[LETTERS];
    const char *e, *m = getenv("LITTLE_MMX");
    FILE *f;
    int c, n = 0, p, k, r, b;
    double t, best;

    if (argc < 2) {
        fprintf(stderr, "usage: batch MODEL [TEXT]\n");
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
    while (n < LETTERS && (c = getc(f)) != EOF)
        if (c == '\n')
            tok[n++] = LITTLE_END;
        else if (c >= 32 && c < 127)
            tok[n++] = LITTLE_TOKEN(c);
    fclose(f);
    if (n < LETTERS || little_ctx < LETTERS) {
        fprintf(stderr, "the text or the context is shorter than %d letters\n", LETTERS);
        return 1;
    }
    printf("%ld weights, %s, reading %d letters\n", little_weights, little_mmx ? "MMX" : "plain C", LETTERS);
    for (b = 1; b <= LITTLE_BATCH; b *= 2) {
        best = 1e9;
        for (r = 0; r < 3; r++) {
            t = now();
            for (p = 0; p < LETTERS; p += k) {
                k = LETTERS - p < b ? LETTERS - p : b;
                little_read_many(tok + p, p, k);
            }
            t = (now() - t) * 1000 / LETTERS;
            if (t < best)
                best = t;
        }
        printf("%d at a time: %5.1f ms per letter\n", b, best);
    }
    return 0;
}
