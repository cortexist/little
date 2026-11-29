/* letters.c - each line of stdin through little_clean(), one line out per
   line in: the inside letters as bytes. check.sh compares this with
   letters.out, which training/letters.py made from the same lines. */
#define main little_main
#include "../little.c"
#undef main

int tui_main(const char *model)
{
    return model == NULL;
}

int main(void)
{
    static char line[4096], q[LITTLE_MAXQ + 1];
    int n;

    while (fgets(line, sizeof(line), stdin)) {
        n = (int)strlen(line);
        if (n > 0 && line[n - 1] == '\n')
            line[--n] = 0;
        n = little_clean(line, q, LITTLE_MAXQ);
        fwrite(q, 1, n, stdout);
        putchar('\n');
    }
    return 0;
}
