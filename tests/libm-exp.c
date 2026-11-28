/* libm-exp.c - cycles of the C library's exp on the numbers attention gave
   it before little.c had its own table (e^-d, d from 0 to 30).
   Usage: libm-exp */
#include <stdio.h>
#include <math.h>
#include "tsc.h"

int main(void)
{
    static float d[4096], e[4096];
    unsigned long long t, best = ~0ULL;
    unsigned s = 12345;
    int i, r;

    for (i = 0; i < 4096; i++) {
        s = s * 1103515245u + 12345u;
        d[i] = (float)((s >> 8) % 30000) / 1000.0f;
    }
    for (r = 0; r < 5; r++) {
        t = tsc();
        for (i = 0; i < 4096; i++)
            e[i] = (float)exp((double)-d[i]);
        t = tsc() - t;
        if (t < best)
            best = t;
    }
    printf("exp: %.0f cycles a call (e^-%.3f = %g)\n", (double)best / 4096, d[7], e[7]);
    return 0;
}
