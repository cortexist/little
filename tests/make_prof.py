"""Writes a copy of little.c that counts the cycles of each part of the
network (Python 2.4 or later). parts.c reads the counts.

  python3 make_prof.py little.c little-prof.c

prof[i] adds up the cycles of part i; the names are in parts.c:
  0 4-bit tables times a vector    1 apply: row sums to floats
  2 to_ints                        3 norm
  4 remember (keys and values)     5 looking back: keys
  6 looking back: scores, shares   7 looking back: shares to whole numbers
  8 looking back: mix of values    9 8-bit tables (the letters table)
 10 hidden layer: units above 0 and their columns
"""
import sys

s = open(sys.argv[1]).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, 'little.c has changed; make_prof.py does not find:\n' + old
    s = s.replace(old, new)


rep('/* A table of weights: one byte per number, one scale per row. */', '''#include "tsc.h"
unsigned long long prof[16];
#define P_IN { unsigned long long t0_ = tsc();
#define P_OUT(i) prof[i] += tsc() - t0_; }
/* A table of weights: one byte per number, one scale per row. */''')
rep('''    if (t->bits == 4) {
        row_sums4((const unsigned char *)t->w, t->rows, t->cols, x, acc);
        sum = 8 * xsum;                 /* the weights were stored plus 8 */
    } else {
        row_sums(t->w, t->rows, t->cols, t->cols, x, acc);
    }
    warm(y, t->rows * sizeof(float));
    for (r = 0; r < t->rows; r++)
        y[r] = (float)(acc[r] - sum) * sx * t->scale[r];
}''', '''    if (t->bits == 4) {
        P_IN row_sums4((const unsigned char *)t->w, t->rows, t->cols, x, acc); P_OUT(0)
        sum = 8 * xsum;                 /* the weights were stored plus 8 */
    } else {
        P_IN row_sums(t->w, t->rows, t->cols, t->cols, x, acc); P_OUT(9)
    }
    P_IN
    warm(y, t->rows * sizeof(float));
    for (r = 0; r < t->rows; r++)
        y[r] = (float)(acc[r] - sum) * sx * t->scale[r];
    P_OUT(1)
}''')
rep('''    float sx = to_ints(x, t->cols, xq);
    apply(t, xq, q_total, sx, y);''', '''    float sx;
    P_IN sx = to_ints(x, t->cols, xq); P_OUT(2)
    apply(t, xq, q_total, sx, y);''')
rep('''    if (f2c != NULL) {
        row_sums4((const unsigned char *)f1[l].w, HID, D, x, acc);
        alive(acc, 1, &x8);
        hidden(l, 0, sx, y);
        return;
    }''', '''    if (f2c != NULL) {
        P_IN row_sums4((const unsigned char *)f1[l].w, HID, D, x, acc); P_OUT(0)
        P_IN alive(acc, 1, &x8);
        hidden(l, 0, sx, y); P_OUT(10)
        return;
    }''')
rep('''        sx = to_ints(qv + h * HD, HD, xq2);
        off = 128 * q_total;            /* the keys were stored plus 128 */
        rows_u8(kl + (long)h * CTX * HD, n, HD, HD, xq2, acc);''', '''        P_IN
        sx = to_ints(qv + h * HD, HD, xq2);
        off = 128 * q_total;            /* the keys were stored plus 128 */
        rows_u8(kl + (long)h * CTX * HD, n, HD, HD, xq2, acc);
        P_OUT(5)
        P_IN''')
rep('''        big.i = best;
        if (big.f < 1e-30f) {
            memset(out + h * HD, 0, HD * sizeof(float));
            continue;
        }''', '''        P_OUT(6)
        big.i = best;
        if (big.f < 1e-30f) {
            memset(out + h * HD, 0, HD * sizeof(float));
            continue;
        }
        P_IN''')
rep('''        off = 128 * total;              /* the values were stored plus 128 */''', '''        off = 128 * total;              /* the values were stored plus 128 */
        P_OUT(7)
        P_IN''')
rep('''        if (first)
            memset(acc, 0, HD * sizeof(int));''', '''        if (first)
            memset(acc, 0, HD * sizeof(int));
        P_OUT(8)''')
rep('''        norm(bx, g1[l], bh);
        sx = to_ints(bh, D, xq);
        xt = q_total;
        apply(&wk[l], xq, xt, sx, bt);
        apply(&wv[l], xq, xt, sx, bq);
        remember(l, p, bt, bq);''', '''        P_IN norm(bx, g1[l], bh); P_OUT(3)
        P_IN sx = to_ints(bh, D, xq); P_OUT(2)
        xt = q_total;
        apply(&wk[l], xq, xt, sx, bt);
        apply(&wv[l], xq, xt, sx, bq);
        P_IN remember(l, p, bt, bq); P_OUT(4)''')
rep('''        norm(bx, g2[l], bh);
        sx = to_ints(bh, D, xq);
        think(l, xq, q_total, sx, bt);''', '''        P_IN norm(bx, g2[l], bh); P_OUT(3)
        P_IN sx = to_ints(bh, D, xq); P_OUT(2)
        think(l, xq, q_total, sx, bt);''')
open(sys.argv[2], 'w').write(s)
