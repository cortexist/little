/* little.c - Little, a small question answering transformer for Linux.

   The network reads and writes one letter at a time. Its weights are bytes
   with one scale per row; the weight file is mapped into memory, not
   copied. One table of each layer is kept a second time, turned on its
   side (see the hidden layer), and its part of the file is handed back, so
   a network needs little more memory than its file size.
   On a 32-bit x86 CPU with MMX the matrix products use MMX integer
   arithmetic; elsewhere plain C gives exactly the same results.
   LITTLE_MMX=0 in the environment turns MMX off (for tests).

   Usage: little [-p | -b] [-m FILE] [0-9]
     (none)  the chat screen, on a terminal
     -p      plain text, one question per line
     -b      batch: one answer per line, nothing else (for tests)
     -m      the weight file (default: little.bin here, else next to little)
     0-9     creativity, 0 = always the surest answer */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <sys/time.h>

#include "little.h"

int little_width, little_layers, little_heads, little_hidden, little_ctx, little_bits;
long little_weights;
int creativity = 5;
int little_batch = LITTLE_BATCH;
int little_mmx;

/* MMX is used on 32-bit x86 when the CPU has it; the same program runs on
   a 486 or a Pentium without MMX, using plain C. */
#if defined(__i386__) && defined(__GNUC__)
#define LITTLE_X86 1

/* The MMX registers are the x87 float registers under other names, so
   every MMX asm also tells gcc that the float registers are lost; without
   this, newer gccs keep a float there across the loop and get garbage. */
#define X87 "st", "st(1)", "st(2)", "st(3)", "st(4)", "st(5)", "st(6)", "st(7)"

static int cpu_has_mmx(void)
{
    unsigned long f1, f2, top, edx;

    /* CPUID exists if bit 21 of the flags can be changed (not on a 386 or
       most 486s) */
    __asm__ __volatile__(
        "pushfl\n"
        "popl %0\n"
        "movl %0, %1\n"
        "xorl $0x200000, %0\n"
        "pushl %0\n"
        "popfl\n"
        "pushfl\n"
        "popl %0\n"
        "pushl %1\n"
        "popfl\n"
        : "=&r"(f1), "=&r"(f2) : : "cc");
    if (((f1 ^ f2) & 0x200000) == 0)
        return 0;
    __asm__ __volatile__("pushl %%ebx\n cpuid\n popl %%ebx"
                         : "=a"(top) : "a"(0) : "ecx", "edx", "cc");
    if (top < 1)
        return 0;
    __asm__ __volatile__("pushl %%ebx\n cpuid\n popl %%ebx"
                         : "=a"(top), "=d"(edx) : "a"(1) : "ecx", "cc");
    return (edx >> 23) & 1;
}
#else
#define LITTLE_X86 0

static int cpu_has_mmx(void)
{
    return 0;
}
#endif

/* A table of weights: one byte per number, one scale per row. */
typedef struct {
    const float *scale;
    const signed char *w;
    int rows, cols, bits;
} Table;

static int D, L, H, HD, HID, CTX;
static float att_mul;                   /* 1 / sqrt(HD) */
static Table emb, pos, *wq, *wk, *wv, *wo, *f1, *f2;
static const float **g1, **g2, *gf;

/* Memory of earlier letters: for every layer and position, the key and
   value lists of D numbers, kept as bytes (plus 128) with one scale per
   list. Attention reads them a head at a time, so each head's part is kept
   together: its keys a position after the other (HD bytes each), its
   values a number per row (CTX positions across). Both parts of attention
   are then rows times a vector, read from memory in one sweep. Both start
   on a cache line. */
static unsigned char *kc, *vc, *vtmp;
static float *ks, *vs;

static float *bx, *bh, *bq, *bt, *ba, *bm, *bs, *score;
static short *xq, *xq2;                 /* vectors as integers   */
static int *acc, *acc2, *acc3;          /* integer row sums      */

/* The hidden layer (see there): f2 by columns, and the hidden units above 0
   of each letter read together: their rows, f1's sums, and for one letter
   their values, columns and numbers. */
static unsigned char **f2c;
static short *hr, *hc;
static int *hi, *hq, hn[LITTLE_BATCH];
static float *hv;

/* The same for up to LITTLE_BATCH letters read together (little_read_many) */
static float *nx, *nh, *nq, *nt, *na, *nm;
static short *xqv;                      /* letter i's vector at i * vlen */
static int *accv;                       /* row r, letter i at r * n + i  */
static float sxv[LITTLE_BATCH];
static int xtv[LITTLE_BATCH];           /* the sum of letter i's numbers */
static int vlen;

/* ---- the weight file ------------------------------------------------

   "LTL1", then eight little-endian 16-bit numbers: width, layers, heads,
   hidden, context, vocabulary, bits per layer weight (4 or 8), 0.
   Then, each block padded to 8 bytes:
     letters table (vocabulary x width), positions table (context x width),
     for every layer: gains, q, k, v, o (width x width), gains,
                      f1 (hidden x width), f2 (width x hidden),
     final gains.
   A table is its row scales (float32), then its rows. The letters and
   positions tables always have a signed byte per weight. With 4 bits, each
   group of 16 weights is four 16-bit words, word k holding weights k, k+4,
   k+8 and k+12 in its four nibbles (lowest first), each stored plus 8.
   Gains are width float32 numbers. */

static const unsigned char *file;
static long file_size, file_at, header;
static int wbits, file_mapped;
volatile unsigned char little_touched;    /* reading the file in early */

static long pad8(long n)
{
    return (n + 7) & ~7L;
}

static int take_table(Table *t, int rows, int cols, int bits)
{
    long s = pad8(rows * 4L), w = pad8((long)rows * cols * bits / 8);
    if (file_at + s + w > file_size)
        return 0;
    t->scale = (const float *)(file + file_at);
    t->w = (const signed char *)(file + file_at + s);
    t->rows = rows;
    t->cols = cols;
    t->bits = bits;
    file_at += s + w;
    return 1;
}

static const float *take_gains(void)
{
    const float *g = (const float *)(file + file_at);
    long n = pad8(D * 4L);
    if (file_at + n > file_size)
        return NULL;
    file_at += n;
    return g;
}

static int u16(int i)
{
    return file[4 + 2 * i] | (file[5 + 2 * i] << 8);
}

static void *get(long n)
{
    void *p = calloc(1, n);
    if (p == NULL) {
        fprintf(stderr, "little: not enough memory\n");
        exit(1);
    }
    return p;
}

/* n bytes of zeros that start on a 32-byte cache line */
static void *get_aligned(long n)
{
    return (void *)(((unsigned long)get(n + 64) + 31) & ~31UL);
}

static void build_columns(int l);
static void exp_table(void);

/* The hidden layer wants f2 by columns (see there): a second copy, a third
   of the layer weights, in memory of its own. The file's f2 is not read
   again after that, so its pages are handed back. Without the memory for
   it, or with 8-bit weights, the rows are used as before. */
static void columns(void)
{
    long page = 4096, size = (long)HID * (D / 2) + 64, from, to;
    int l, i;

    if (wbits != 4)
        return;
    for (l = 0; l < L; l++)
        for (i = 0; i < HID; i++)
            if (!(f1[l].scale[i] > 0.0f))   /* never, as they are written */
                return;
    f2c = get(L * sizeof(unsigned char *));
    for (l = 0; l < L; l++) {
        f2c[l] = calloc(1, size);
        if (f2c[l] == NULL) {
            f2c = NULL;                 /* what was made is left; it is small */
            return;
        }
        f2c[l] = (unsigned char *)(((unsigned long)f2c[l] + 31) & ~31UL);
    }
    for (l = 0; l < L; l++) {
        build_columns(l);
        if (file_mapped) {
            from = ((long)((const unsigned char *)f2[l].w - file) + page - 1) & ~(page - 1);
            to = ((long)((const unsigned char *)f2[l].w - file) + (long)D * (HID / 2)) & ~(page - 1);
            if (to > from)
                madvise((void *)(file + from), to - from, MADV_DONTNEED);
        }
    }
}

static const char *open_file(const char *path)
{
    struct stat st;
    void *p;
    long done;
    int fd = open(path, O_RDONLY), n;

    if (fd < 0)
        return "cannot open the weight file";
    if (fstat(fd, &st) < 0 || st.st_size < 16) {
        close(fd);
        return "the weight file is too short";
    }
    file_size = (long)st.st_size;
    p = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    file_mapped = p != MAP_FAILED;
    if (p == MAP_FAILED) {              /* then read it the ordinary way */
        p = malloc(file_size);
        if (p == NULL) {
            close(fd);
            return "not enough memory for the weights";
        }
        for (done = 0; done < file_size; done += n) {
            n = read(fd, (char *)p + done, file_size - done);
            if (n <= 0 && errno != EINTR) {
                close(fd);
                return "cannot read the weight file";
            }
            if (n < 0)
                n = 0;
        }
    }
    close(fd);
    file = (const unsigned char *)p;
    return NULL;
}

const char *little_load(const char *path, void (*progress)(int percent))
{
    const char *err = open_file(path);
    long i, step;
    int l, big;

    if (err)
        return err;
    if (file_size < 24 || memcmp(file, "LTL1", 4) != 0)
        return "this is not a Little weight file";
    header = 24;
    wbits = u16(6);
    D = u16(0); L = u16(1); H = u16(2); HID = u16(3); CTX = u16(4);
    if (u16(5) != LITTLE_VOCAB || (wbits != 4 && wbits != 8) || D < 16 || D > 4096 ||
        D % (wbits == 4 ? 16 : 8) || L < 1 || L > 64 || H < 1 || D % H || (D / H) % 8 ||
        HID < 16 || HID > 8192 || HID % (wbits == 4 ? 16 : 8) || CTX < 16 || CTX % 8 ||
        CTX > LITTLE_MAXCTX)
        return "the weight file has a network shape this program cannot run";
    HD = D / H;
    att_mul = (float)(1.0 / sqrt((double)HD));
    exp_table();

    wq = get(L * sizeof(Table)); wk = get(L * sizeof(Table));
    wv = get(L * sizeof(Table)); wo = get(L * sizeof(Table));
    f1 = get(L * sizeof(Table)); f2 = get(L * sizeof(Table));
    g1 = get(L * sizeof(float *)); g2 = get(L * sizeof(float *));

    file_at = header;
    err = "the weight file is too short";
    if (!take_table(&emb, LITTLE_VOCAB, D, 8) || !take_table(&pos, CTX, D, 8))
        return err;
    for (l = 0; l < L; l++)
        if (!(g1[l] = take_gains()) || !take_table(&wq[l], D, D, wbits) ||
            !take_table(&wk[l], D, D, wbits) || !take_table(&wv[l], D, D, wbits) ||
            !take_table(&wo[l], D, D, wbits) || !(g2[l] = take_gains()) ||
            !take_table(&f1[l], HID, D, wbits) || !take_table(&f2[l], D, HID, wbits))
            return err;
    if (!(gf = take_gains()))
        return err;
    if (file_at != file_size)
        return "the weight file has the wrong size";

    kc = get_aligned((long)L * CTX * D + 32);   /* attention reads 32 positions at a time */
    vc = get_aligned((long)L * CTX * D + 32);
    vtmp = get(D);
    ks = get((long)L * CTX * sizeof(float));
    vs = get((long)L * CTX * sizeof(float));
    big = (HID > LITTLE_VOCAB ? HID : LITTLE_VOCAB) + 32;
    if (CTX + 32 > big) big = CTX + 32;
    bx = get(D * sizeof(float)); bh = get(D * sizeof(float));
    bq = get(D * sizeof(float)); bt = get(D * sizeof(float));
    ba = get(D * sizeof(float)); bm = get(HID * sizeof(float));
    bs = get(big * sizeof(float)); score = get(LITTLE_VOCAB * sizeof(float));
    if (D > big) big = D;
    xq = get_aligned(big * sizeof(short));
    xq2 = get_aligned(big * sizeof(short));
    acc = get_aligned(big * sizeof(int));
    acc2 = get_aligned(D * sizeof(int));
    acc3 = get_aligned(D * sizeof(int));
    hr = get(LITTLE_BATCH * HID * sizeof(short)); hi = get(LITTLE_BATCH * HID * sizeof(int));
    hc = get(HID * sizeof(short)); hq = get(HID * sizeof(int)); hv = get(HID * sizeof(float));
    vlen = HID > D ? HID : D;
    nx = get(LITTLE_BATCH * D * sizeof(float)); nh = get(LITTLE_BATCH * D * sizeof(float));
    nq = get(LITTLE_BATCH * D * sizeof(float)); nt = get(LITTLE_BATCH * D * sizeof(float));
    na = get(LITTLE_BATCH * D * sizeof(float)); nm = get(LITTLE_BATCH * HID * sizeof(float));
    xqv = get_aligned(LITTLE_BATCH * vlen * sizeof(short));
    accv = get_aligned(LITTLE_BATCH * vlen * sizeof(int));

    little_width = D; little_layers = L; little_heads = H; little_hidden = HID; little_ctx = CTX;
    little_bits = wbits;
    little_weights = (long)(LITTLE_VOCAB + CTX) * D + L * (4L * D * D + 2L * D * HID) + (2L * L + 1) * D;

    /* Read the whole file once now, so the first answer is not slow. */
    step = file_size / 50 + 1;
    for (i = 0; i < file_size; i += 4096) {
        little_touched += file[i];
        if (progress && i / step != (i + 4096) / step)
            progress((int)(i * 100 / file_size));
    }
    columns();
    if (progress)
        progress(100);
    return NULL;
}

/* ---- arithmetic -------------------------------------------------- */

/* The bits of a float, read as a whole number. Without the sign bit they
   grow as the float's size grows, so the largest of many floats is found
   with integer compares, which a Pentium does several times faster than
   float compares. memcpy is the way C allows this; gcc makes one move of
   it. (A cast of the pointer is not allowed, and gcc 3.4 then reads the
   bits before the float was stored.) */
static __inline__ int float_bits(const float *p)
{
    int v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* The nearest whole number to v (|v| below 4 million). A cast would switch
   the FPU's rounding mode twice, which is slow on a Pentium. */
static int nearest(float v)
{
    union { float f; int i; } u;
    u.f = v + 12582912.0f;              /* 1.5 * 2^23: the units fall into place */
    return u.i - 0x4B400000;
}

/* On a 32-bit x86 the FPU works with more digits than a float holds, and
   how many of them survive depends on where the compiler keeps a number: in
   a register, or in memory around an MMX loop. A scale that is used after
   such a loop is stored and read back first, so that the MMX path and the
   plain C path go on with exactly the same number. */
static float as_float(float x)
{
    volatile float v = x;
    return v;
}

/* Two habits of a Pentium's memory, measured on a board without a
   second-level cache, where a table of weights that goes through the 16 KB
   level 1 cache leaves nearly nothing else in it.

   A store does not bring its cache line in. A store to a line that is not
   in the cache goes out to memory by itself, 11 cycles or more each time.
   Reading one number of the line first makes the stores that follow stay
   in the cache.

   A line that has to come from memory takes about 45 cycles when it is
   asked for by itself, and about 30 when the request follows the one for
   the line before it at once: the memory controller overlaps the two. A
   loop that reads a line, works on it for 40 cycles and reads the next
   pays the 45 every time. So the lines of the next few rows are asked for
   together, AHEAD bytes of them, and the loop then finds them in the cache.

   warm() does both: it reads one number of every line. Later processors
   do these things by themselves, and there the reads cost next to
   nothing. */
#define AHEAD 1536                      /* 48 lines, a tenth of the cache */

static __inline__ void warm(const void *p, long bytes)
{
#if LITTLE_X86
    const char *c = (const char *)p;
    long i;
    if (bytes < 4)
        return;
    for (i = 0; i < bytes - 4; i += 32)
        (void)*(const volatile int *)(c + i);
    (void)*(const volatile int *)(c + bytes - 4);
#else
    (void)p; (void)bytes;
#endif
}

static int q_total;                     /* the sum of the numbers to_ints wrote last */

/* x as whole numbers, as large as a row of n bytes times them can be without
   overflowing a 32-bit sum (at most 16383, so MMX pairs cannot overflow
   either). Returns the scale. */
static float to_ints(const float *x, int n, short *q)
{
    union { float f; int i; } big;
    float k;
    long most = 2147483647L / (n * 128L);
    int i, v, b = 0, total = 0;

    if (most > 16383)
        most = 16383;
    for (i = 0; i < n; i++) {
        v = float_bits(x + i) & 0x7FFFFFFF;
        if (v > b) b = v;
    }
    big.i = b;
    if (big.f < 1e-30f) {
        memset(q, 0, n * sizeof(short));
        q_total = 0;
        return 0.0f;
    }
    k = (float)most / big.f;
    warm(q, n * sizeof(short));
    for (i = 0; i < n; i++) {
        v = nearest(x[i] * k);
        q[i] = (short)v;
        total += v;
    }
    q_total = total;
    return as_float(big.f / (float)most);
}

/* The MMX loops below are laid out for the Pentium MMX, which runs two
   instructions a cycle when they pair: one that reads memory goes first in
   its pair, only one of a pair may shift or unpack, only one may multiply,
   and a multiply's result can be used three cycles later. Each loop is
   written as the pairs it should run as, one pair per line. */

/* out[r] = row r of the signed bytes w times x. Rows are cols long (a
   multiple of 8) and start stride bytes apart. Each byte becomes a 16-bit
   word by pairing it with a byte of its sign (from a compare); pmaddwd
   multiplies four words and adds them in pairs. */
#if LITTLE_X86
static void row_sums_mmx(const signed char *w, int rows, int cols, long stride,
                     const short *x, int *out)
{
    int r, odd = cols & 8;
    for (r = 0; r < rows; r++, w += stride) {
        const signed char *wp = w;
        const short *xp = x;
        int n = cols / 16, v;
        __asm__ __volatile__(
            "pxor %%mm0, %%mm0\n"
            "pxor %%mm4, %%mm4\n"
            "testl %3, %3\n"
            "jz 2f\n"
            "1:\n"
            "movq (%1), %%mm1\n"
            "pxor %%mm3, %%mm3\n"
            "movq 8(%1), %%mm5\n"
            "pcmpgtb %%mm1, %%mm3\n"        /* 0xFF for each negative byte */
            "movq %%mm1, %%mm2\n"
            "pxor %%mm7, %%mm7\n"
            "punpcklbw %%mm3, %%mm1\n"
            "pcmpgtb %%mm5, %%mm7\n"
            "punpckhbw %%mm3, %%mm2\n"
            "movq %%mm5, %%mm6\n"
            "pmaddwd  (%2), %%mm1\n"
            "punpcklbw %%mm7, %%mm5\n"
            "pmaddwd 8(%2), %%mm2\n"
            "punpckhbw %%mm7, %%mm6\n"
            "pmaddwd 16(%2), %%mm5\n"
            "paddd %%mm1, %%mm0\n"
            "pmaddwd 24(%2), %%mm6\n"
            "paddd %%mm2, %%mm4\n"
            "addl $16, %1\n"
            "paddd %%mm5, %%mm0\n"
            "addl $32, %2\n"
            "paddd %%mm6, %%mm4\n"
            "decl %3\n"
            "jnz 1b\n"
            "2:\n"
            "testl %4, %4\n"                /* 8 bytes left over */
            "jz 3f\n"
            "movq (%1), %%mm1\n"
            "pxor %%mm3, %%mm3\n"
            "movq %%mm1, %%mm2\n"
            "pcmpgtb %%mm1, %%mm3\n"
            "punpcklbw %%mm3, %%mm1\n"
            "punpckhbw %%mm3, %%mm2\n"
            "pmaddwd  (%2), %%mm1\n"
            "pmaddwd 8(%2), %%mm2\n"
            "paddd %%mm1, %%mm0\n"
            "paddd %%mm2, %%mm4\n"
            "3:\n"
            "paddd %%mm4, %%mm0\n"
            "movq %%mm0, %%mm1\n"
            "psrlq $32, %%mm1\n"
            "paddd %%mm1, %%mm0\n"
            "movd %%mm0, %0\n"
            : "=&r"(v), "+r"(wp), "+r"(xp), "+r"(n)
            : "r"(odd)
            : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", X87);
        out[r] = v;
    }
    __asm__ __volatile__("emms" : : : X87);   /* the FPU is needed again after this */
}
#endif

static void row_sums_c(const signed char *w, int rows, int cols, long stride,
                     const short *x, int *out)
{
    int r, c, s;
    for (r = 0; r < rows; r++, w += stride) {
        s = 0;
        for (c = 0; c < cols; c++)
            s += w[c] * x[c];
        out[r] = s;
    }
}

/* The same for rows of bytes from 0 to 255, which is how the keys and
   values of earlier letters are kept (plus 128): a byte without a sign
   becomes a word by pairing it with a zero, with no compare. Rows are
   counted inside the loop, as these rows are short (a key is 64 bytes) and
   there are many. A turn takes 32 bytes in 19 cycles. The sums of the third
   and fourth quarter are added a turn later (the multiplier takes three
   cycles), the fourth in mm5 and mm6 in turn. No emms. */
#if LITTLE_X86
#define U8_HALF(o, x0, P, Q) \
        "movq " #o "(%[w]), %%mm1\n"            "paddd %%mm3, %%mm0\n" \
        "movq " #o "+8(%[w]), %%mm3\n"          "movq %%mm1, %%mm2\n" \
        "punpcklbw %%mm7, %%mm1\n"              "movq %%mm3, %%" #P "\n" \
        "pmaddwd " #x0 "(%[x]), %%mm1\n"        "punpckhbw %%mm7, %%mm2\n" \
        "pmaddwd " #x0 "+8(%[x]), %%mm2\n"      "punpcklbw %%mm7, %%mm3\n" \
        "pmaddwd " #x0 "+16(%[x]), %%mm3\n"     "punpckhbw %%mm7, %%" #P "\n" \
        "pmaddwd " #x0 "+24(%[x]), %%" #P "\n"  "paddd %%mm1, %%mm0\n" \
        "paddd %%mm2, %%mm4\n"                  "paddd %%" #Q ", %%mm0\n"

/* the two halves of a sum in mm0 added and stored at out, whose line is
   read first (see warm) */
#define ROW_DONE \
        "movq %%mm0, %%mm1\n"                   "cmpl %%eax, (%[out])\n" \
        "psrlq $32, %%mm1\n" \
        "paddd %%mm1, %%mm0\n" \
        "movd %%mm0, (%[out])\n" \
        "addl $4, %[out]\n"                     "decl %[rows]\n"

static void rows_u8_mmx(const unsigned char *w, int rows, int cols, long stride,
                        const short *x, int *out)
{
    int n32 = cols / 32, half = cols & 16, odd = cols & 8, n;
    long skip = stride - (cols & ~15);
    const short *xp;
    __asm__ __volatile__(
        "pxor %%mm7, %%mm7\n"
        "0:\n"
        "movl %[xb], %[x]\n"
        "movl %[n32], %[n]\n"
        "pxor %%mm0, %%mm0\n"
        "pxor %%mm4, %%mm4\n"
        "pxor %%mm3, %%mm3\n"
        "pxor %%mm6, %%mm6\n"
        "testl %[n], %[n]\n"
        "jz 2f\n"
        ".p2align 4\n"
        "1:\n"
        U8_HALF(0, 0, mm5, mm6)
        U8_HALF(16, 32, mm6, mm5)
        "leal 32(%[w]), %[w]\n"         "leal 64(%[x]), %[x]\n"
        "decl %[n]\n"                   "jnz 1b\n"
        "2:\n"
        "cmpl $0, %[half]\n"            /* 16 bytes left over */
        "jz 3f\n"
        U8_HALF(0, 0, mm5, mm6)
        "pxor %%mm6, %%mm6\n"
        "paddd %%mm5, %%mm4\n"
        "leal 16(%[w]), %[w]\n"
        "leal 32(%[x]), %[x]\n"
        "3:\n"
        "paddd %%mm3, %%mm0\n"
        "paddd %%mm6, %%mm4\n"
        "cmpl $0, %[odd]\n"             /* 8 bytes left over */
        "jz 4f\n"
        "movq (%[w]), %%mm1\n"
        "movq %%mm1, %%mm2\n"
        "punpcklbw %%mm7, %%mm1\n"
        "punpckhbw %%mm7, %%mm2\n"
        "pmaddwd (%[x]), %%mm1\n"
        "pmaddwd 8(%[x]), %%mm2\n"
        "paddd %%mm1, %%mm0\n"
        "paddd %%mm2, %%mm4\n"
        "4:\n"
        "paddd %%mm4, %%mm0\n"          "addl %[skip], %[w]\n"
        ROW_DONE
        "jnz 0b\n"
        : [w] "+r"(w), [x] "=&r"(xp), [n] "=&r"(n), [out] "+r"(out), [rows] "+r"(rows)
        : [xb] "m"(x), [n32] "m"(n32), [half] "m"(half), [odd] "m"(odd), [skip] "m"(skip)
        : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", X87);
}

/* The same for rows of exactly 64 bytes, which a key is in the usual
   network: no loop inside a row, and no counting. About 42 cycles a row. */
static void rows64_u8_mmx(const unsigned char *w, int rows, long stride,
                          const short *x, int *out)
{
    __asm__ __volatile__(
        "pxor %%mm7, %%mm7\n"
        ".p2align 4\n"
        "1:\n"
        "movq (%[w]), %%mm0\n"
        "movq 8(%[w]), %%mm3\n"         "movq %%mm0, %%mm4\n"
        "punpcklbw %%mm7, %%mm0\n"      "movq %%mm3, %%mm5\n"
        "pmaddwd (%[x]), %%mm0\n"       "punpckhbw %%mm7, %%mm4\n"
        "pmaddwd 8(%[x]), %%mm4\n"      "punpcklbw %%mm7, %%mm3\n"
        "pmaddwd 16(%[x]), %%mm3\n"     "punpckhbw %%mm7, %%mm5\n"
        "pmaddwd 24(%[x]), %%mm5\n"
        U8_HALF(16, 32, mm6, mm5)
        U8_HALF(32, 64, mm5, mm6)
        U8_HALF(48, 96, mm6, mm5)
        "paddd %%mm3, %%mm0\n"          "addl %[stride], %[w]\n"
        "paddd %%mm6, %%mm4\n"
        "paddd %%mm4, %%mm0\n"
        ROW_DONE
        "jnz 1b\n"
        : [w] "+r"(w), [out] "+r"(out), [rows] "+r"(rows)
        : [x] "r"(x), [stride] "r"(stride)
        : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", X87);
}
#endif

static void rows_u8_c(const unsigned char *w, int rows, int cols, long stride,
                      const short *x, int *out)
{
    int r, c, s;
    for (r = 0; r < rows; r++, w += stride) {
        s = 0;
        for (c = 0; c < cols; c++)
            s += w[c] * x[c];
        out[r] = s;
    }
}

/* Rows of 4-bit weights (cols a multiple of 16, packed as described at the
   top, one row after the other), giving the sums of (weight + 8) times x.

   Each 8 bytes hold 16 weights in four words. Masking a word's low nibbles
   gives weights 0-3 as words, shifting by 4, 8 and 12 gives the others:
   three shifts and three masks per 16 weights, and no unpacking.

   A turn takes 64 weights in 39 cycles: four times the nine pairs of
   R4_GROUP, which adds the third and fourth product of a group during the
   next one (the fourth in mm5 and mm6 in turn). No emms. */
#if LITTLE_X86
static const unsigned long long nibble_mask __attribute__((aligned(8))) = 0x000F000F000F000FULL;

#define R4_GROUP(o, x0, P, Q) \
        "movq " #o "(%[w]), %%mm1\n"            "paddd %%mm3, %%mm0\n" \
        "movq %%mm1, %%mm2\n"                   "movq %%mm1, %%mm3\n" \
        "psrlw $4, %%mm2\n"                     "movq %%mm1, %%" #P "\n" \
        "pand %%mm7, %%mm1\n"                   "psrlw $8, %%mm3\n" \
        "pmaddwd " #x0 "(%[x]), %%mm1\n"        "pand %%mm7, %%mm2\n" \
        "pmaddwd " #x0 "+8(%[x]), %%mm2\n"      "pand %%mm7, %%mm3\n" \
        "pmaddwd " #x0 "+16(%[x]), %%mm3\n"     "psrlw $12, %%" #P "\n" \
        "pmaddwd " #x0 "+24(%[x]), %%" #P "\n"  "paddd %%mm1, %%mm0\n" \
        "paddd %%mm2, %%mm4\n"                  "paddd %%" #Q ", %%mm0\n"

/* the loop of row_sums4_mmx and row4_many_mmx; START begins a row */
#define R4_ROWS(START) \
        "movq %[mask], %%mm7\n" \
        "0:\n" \
        START \
        "movl %[n4], %[n]\n" \
        "pxor %%mm0, %%mm0\n" \
        "pxor %%mm4, %%mm4\n" \
        "pxor %%mm3, %%mm3\n" \
        "pxor %%mm6, %%mm6\n" \
        "testl %[n], %[n]\n" \
        "jz 2f\n" \
        ".p2align 4\n" \
        "1:\n" \
        R4_GROUP(0, 0, mm5, mm6) \
        R4_GROUP(8, 32, mm6, mm5) \
        R4_GROUP(16, 64, mm5, mm6) \
        R4_GROUP(24, 96, mm6, mm5) \
        "addl $32, %[w]\n"              "addl $128, %[x]\n" \
        "decl %[n]\n"                   "jnz 1b\n" \
        "2:\n" \
        "paddd %%mm3, %%mm0\n"          "movl %[rest], %[n]\n" \
        "paddd %%mm6, %%mm4\n"          "testl %[n], %[n]\n" \
        "jz 4f\n" \
        "3:\n"                          /* 16 weights at a time for what is left */ \
        "movq (%[w]), %%mm1\n"          "addl $8, %[w]\n" \
        "movq %%mm1, %%mm2\n"           "movq %%mm1, %%mm3\n" \
        "psrlw $4, %%mm2\n"             "movq %%mm1, %%mm5\n" \
        "pand %%mm7, %%mm1\n"           "psrlw $8, %%mm3\n" \
        "pmaddwd (%[x]), %%mm1\n"       "pand %%mm7, %%mm2\n" \
        "pmaddwd 8(%[x]), %%mm2\n"      "pand %%mm7, %%mm3\n" \
        "pmaddwd 16(%[x]), %%mm3\n"     "psrlw $12, %%mm5\n" \
        "pmaddwd 24(%[x]), %%mm5\n"     "paddd %%mm1, %%mm0\n" \
        "paddd %%mm2, %%mm4\n"          "addl $32, %[x]\n" \
        "paddd %%mm3, %%mm0\n"          "decl %[n]\n" \
        "paddd %%mm5, %%mm4\n"          "jnz 3b\n" \
        "4:\n" \
        "paddd %%mm4, %%mm0\n" \
        ROW_DONE \
        "jnz 0b\n"

static void row_sums4_mmx(const unsigned char *w, int rows, int cols, const short *x, int *out)
{
    int n4 = cols / 64, rest = cols / 16 - 4 * n4, n;
    const short *xp;
    __asm__ __volatile__(
        R4_ROWS("movl %[xb], %[x]\n")
        : [w] "+r"(w), [x] "=&r"(xp), [n] "=&r"(n), [out] "+r"(out), [rows] "+r"(rows)
        : [xb] "m"(x), [n4] "m"(n4), [rest] "m"(rest), [mask] "m"(nibble_mask)
        : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", X87);
}

/* One row times several vectors, which lie one after the other at x: the
   sums go to out[0], out[1], ... The row stays in the level 1 cache
   meanwhile. No emms. */
static void row4_many_mmx(const unsigned char *w, int cols, const short *x, int rows, int *out)
{
    int n4 = cols / 64, rest = cols / 16 - 4 * n4, n;
    const unsigned char *wp;
    __asm__ __volatile__(
        R4_ROWS("movl %[wb], %[w]\n")
        : [w] "=&r"(wp), [x] "+r"(x), [n] "=&r"(n), [out] "+r"(out), [rows] "+r"(rows)
        : [wb] "m"(w), [n4] "m"(n4), [rest] "m"(rest), [mask] "m"(nibble_mask)
        : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", X87);
}
#endif

static void row_sums4_c(const unsigned char *w, int rows, int cols, const short *x, int *out)
{
    int r, g, k, j, s;
    unsigned word;
    for (r = 0; r < rows; r++, w += cols / 2) {
        s = 0;
        for (g = 0; g < cols / 16; g++)
            for (k = 0; k < 4; k++) {
                word = w[g * 8 + 2 * k] | (w[g * 8 + 2 * k + 1] << 8);
                for (j = 0; j < 4; j++)
                    s += (int)((word >> (4 * j)) & 15) * x[g * 16 + 4 * j + k];
            }
        out[r] = s;
    }
}

/* a[row] += column ca times xa + column cb times xb, for two 4-bit columns
   packed like rows (rows a multiple of 16; weights plus 8) and xa, xb from
   0 to 16383. Four weights of ca and the four beside them of cb are put in
   turns into one register (a b a b), and pmaddwd with xa xb xa xb gives
   two finished sums: one multiply for four products, and a is in the
   natural order.

   Each four rows take the eight pairs of C4_ROWS. The sums of four rows
   are added to a and stored while the next four are unpacked, so the two
   use different registers; the loop starts a group of 16 rows at its
   second four, and ends by unpacking the first four of the next group
   (after the last group these are 8 bytes past the column and are not
   used). 16 rows of two columns take 34 cycles. No emms. */
#if LITTLE_X86
#define C4_ROWS(o, SHIFT_A, SHIFT_B, MASK_A, MASK_B, STEP_A, STEP_B, so, T1, T2, T3, P1, P3) \
        "movq " #o "(%[ca]), %%" #T1 "\n"       "pmaddwd %%mm6, %%" #P3 "\n" \
        "movq " #o "(%[cb]), %%" #T2 "\n"       SHIFT_A STEP_A \
        "paddd " #so "(%[a]), %%" #P1 "\n"      SHIFT_B STEP_B \
        "paddd " #so "+8(%[a]), %%" #P3 "\n"    MASK_A \
        "movq %%" #P1 ", " #so "(%[a])\n"       MASK_B \
        "movq %%" #P3 ", " #so "+8(%[a])\n"     "movq %%" #T1 ", %%" #T3 "\n" \
        "punpcklwd %%" #T2 ", %%" #T1 "\n" \
        "punpckhwd %%" #T2 ", %%" #T3 "\n"      "pmaddwd %%mm6, %%" #T1 "\n"

static __inline__ void col_add4x2_mmx(const unsigned char *ca, const unsigned char *cb,
                                      int rows, int xa, int xb, int *a)
{
    int n = rows / 16, x = xa | (xb << 16);
    __asm__ __volatile__(
        "movd %[x], %%mm6\n"
        "movq %[mask], %%mm7\n"
        "punpckldq %%mm6, %%mm6\n"      /* xa xb xa xb */
        "movq (%[ca]), %%mm0\n"         /* rows 0-3 of the first group */
        "movq (%[cb]), %%mm1\n"         "pand %%mm7, %%mm0\n"
        "pand %%mm7, %%mm1\n"           "movq %%mm0, %%mm2\n"
        "punpcklwd %%mm1, %%mm0\n"
        "punpckhwd %%mm1, %%mm2\n"      "pmaddwd %%mm6, %%mm0\n"
        ".p2align 4\n"
        "1:\n"
        C4_ROWS(0, "psrlw $4, %%mm3\n", "psrlw $4, %%mm4\n", "pand %%mm7, %%mm3\n", "pand %%mm7, %%mm4\n", "", "",
                0, mm3, mm4, mm5, mm0, mm2)
        C4_ROWS(0, "psrlw $8, %%mm0\n", "psrlw $8, %%mm1\n", "pand %%mm7, %%mm0\n", "pand %%mm7, %%mm1\n", "", "",
                16, mm0, mm1, mm2, mm3, mm5)
        C4_ROWS(0, "psrlw $12, %%mm3\n", "psrlw $12, %%mm4\n", "", "", "", "",
                32, mm3, mm4, mm5, mm0, mm2)
        C4_ROWS(8, "", "", "pand %%mm7, %%mm0\n", "pand %%mm7, %%mm1\n", "addl $8, %[ca]\n", "addl $8, %[cb]\n",
                48, mm0, mm1, mm2, mm3, mm5)
        "addl $64, %[a]\n"              "decl %[n]\n"
        "jnz 1b\n"
        : [ca] "+r"(ca), [cb] "+r"(cb), [a] "+r"(a), [n] "+r"(n)
        : [x] "r"(x), [mask] "m"(nibble_mask)
        : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", X87);
}
#endif

static void col_add4x2_c(const unsigned char *ca, const unsigned char *cb,
                         int rows, int xa, int xb, int *a)
{
    int g, k, m;
    unsigned wa, wb;
    for (g = 0; g < rows / 16; g++, ca += 8, cb += 8, a += 16)
        for (k = 0; k < 4; k++) {
            wa = ca[2 * k] | (ca[2 * k + 1] << 8);
            wb = cb[2 * k] | (cb[2 * k + 1] << 8);
            for (m = 0; m < 4; m++)     /* row 16 g + 4 m + k */
                a[4 * m + k] += (int)((wa >> (4 * m)) & 15) * xa + (int)((wb >> (4 * m)) & 15) * xb;
        }
}

/* ---- several letters at once ------------------------------------------

   While a question is read, its letters do not depend on each other's
   output until attention, so each weight row can be multiplied by several
   letters' vectors while it is in the level 1 cache. The row comes from
   memory once instead of once per letter, and memory is what a table of
   weights mostly costs. The sums are the same whole numbers as one letter
   at a time, so the answers are exactly the same. */

#if LITTLE_X86
/* one 8-bit row times x, as in row_sums; no emms */
static __inline__ int dot8_mmx(const signed char *w, int cols, const short *x)
{
    int n = cols / 16, odd = cols & 8, v;
    __asm__ __volatile__(
        "pxor %%mm0, %%mm0\n"
        "pxor %%mm4, %%mm4\n"
        "testl %3, %3\n"
        "jz 2f\n"
        "1:\n"
        "movq (%1), %%mm1\n"
        "pxor %%mm3, %%mm3\n"
        "movq 8(%1), %%mm5\n"
        "pcmpgtb %%mm1, %%mm3\n"
        "movq %%mm1, %%mm2\n"
        "pxor %%mm7, %%mm7\n"
        "punpcklbw %%mm3, %%mm1\n"
        "pcmpgtb %%mm5, %%mm7\n"
        "punpckhbw %%mm3, %%mm2\n"
        "movq %%mm5, %%mm6\n"
        "pmaddwd  (%2), %%mm1\n"
        "punpcklbw %%mm7, %%mm5\n"
        "pmaddwd 8(%2), %%mm2\n"
        "punpckhbw %%mm7, %%mm6\n"
        "pmaddwd 16(%2), %%mm5\n"
        "paddd %%mm1, %%mm0\n"
        "pmaddwd 24(%2), %%mm6\n"
        "paddd %%mm2, %%mm4\n"
        "addl $16, %1\n"
        "paddd %%mm5, %%mm0\n"
        "addl $32, %2\n"
        "paddd %%mm6, %%mm4\n"
        "decl %3\n"
        "jnz 1b\n"
        "2:\n"
        "testl %4, %4\n"
        "jz 3f\n"
        "movq (%1), %%mm1\n"
        "pxor %%mm3, %%mm3\n"
        "movq %%mm1, %%mm2\n"
        "pcmpgtb %%mm1, %%mm3\n"
        "punpcklbw %%mm3, %%mm1\n"
        "punpckhbw %%mm3, %%mm2\n"
        "pmaddwd  (%2), %%mm1\n"
        "pmaddwd 8(%2), %%mm2\n"
        "paddd %%mm1, %%mm0\n"
        "paddd %%mm2, %%mm4\n"
        "3:\n"
        "paddd %%mm4, %%mm0\n"
        "movq %%mm0, %%mm1\n"
        "psrlq $32, %%mm1\n"
        "paddd %%mm1, %%mm0\n"
        "movd %%mm0, %0\n"
        : "=&r"(v), "+r"(w), "+r"(x), "+r"(n)
        : "r"(odd)
        : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", X87);
    return v;
}
#endif

static int dot8_c(const signed char *w, int cols, const short *x)
{
    int c, s = 0;
    for (c = 0; c < cols; c++)
        s += w[c] * x[c];
    return s;
}

/* MMX when the CPU has it, else plain C with the same results */
#if LITTLE_X86
#define MMX_OR_C(call_mmx, call_c) do { if (little_mmx) call_mmx; else call_c; } while (0)
#else
#define MMX_OR_C(call_mmx, call_c) call_c
#endif

/* after MMX loops that leave it to their caller: the FPU is needed again */
static __inline__ void mmx_end(void)
{
#if LITTLE_X86
    if (little_mmx)
        __asm__ __volatile__("emms" : : : X87);
#endif
}

static void row_sums(const signed char *w, int rows, int cols, long stride,
                     const short *x, int *out)
{
    MMX_OR_C(row_sums_mmx(w, rows, cols, stride, x, out), row_sums_c(w, rows, cols, stride, x, out));
}

/* The MMX loops are given a few rows at a time, whose lines are asked for
   together first (see warm). */
static void rows_u8(const unsigned char *w, int rows, int cols, long stride,
                    const short *x, int *out)
{
#if LITTLE_X86
    if (little_mmx) {
        int step = AHEAD / cols > 0 ? AHEAD / cols : 1, n, r;
        for (; rows > 0; rows -= n, w += n * stride, out += n) {
            n = rows < step ? rows : step;
            if (stride == cols)
                warm(w, (long)n * cols);
            else
                for (r = 0; r < n; r++)
                    warm(w + r * stride, cols);
            if (cols == 64)
                rows64_u8_mmx(w, n, stride, x, out);
            else
                rows_u8_mmx(w, n, cols, stride, x, out);
        }
        mmx_end();
        return;
    }
#endif
    rows_u8_c(w, rows, cols, stride, x, out);
}

static void row_sums4(const unsigned char *w, int rows, int cols, const short *x, int *out)
{
#if LITTLE_X86
    if (little_mmx) {
        int bytes = cols / 2, step = AHEAD / bytes > 0 ? AHEAD / bytes : 1, n;
        for (; rows > 0; rows -= n, w += (long)n * bytes, out += n) {
            n = rows < step ? rows : step;
            warm(w, (long)n * bytes);
            row_sums4_mmx(w, n, cols, x, out);
        }
        mmx_end();
        return;
    }
#endif
    row_sums4_c(w, rows, cols, x, out);
}

static __inline__ void col_add4x2(const unsigned char *ca, const unsigned char *cb,
                                  int rows, int xa, int xb, int *a)
{
    MMX_OR_C(col_add4x2_mmx(ca, cb, rows, xa, xb, a), col_add4x2_c(ca, cb, rows, xa, xb, a));
}

static __inline__ int dot8(const signed char *w, int cols, const short *x)
{
    int v;
    MMX_OR_C(v = dot8_mmx(w, cols, x), v = dot8_c(w, cols, x));
    return v;
}

/* one row of 4-bit weights times n vectors, cols numbers each, at x */
static __inline__ void row4_many(const unsigned char *w, int cols, const short *x, int n, int *out)
{
    int i;
#if LITTLE_X86
    if (little_mmx) {
        row4_many_mmx(w, cols, x, n, out);
        return;
    }
#endif
    for (i = 0; i < n; i++)
        row_sums4_c(w, 1, cols, x + i * cols, out + i);
}

/* y = table * x, with x already as integers (scale sx, sum xsum) */
static void apply(const Table *t, const short *x, int xsum, float sx, float *y)
{
    int r, sum = 0;
    if (t->bits == 4) {
        row_sums4((const unsigned char *)t->w, t->rows, t->cols, x, acc);
        sum = 8 * xsum;                 /* the weights were stored plus 8 */
    } else {
        row_sums(t->w, t->rows, t->cols, t->cols, x, acc);
    }
    warm(y, t->rows * sizeof(float));
    for (r = 0; r < t->rows; r++)
        y[r] = (float)(acc[r] - sum) * sx * t->scale[r];
}

/* y = table * x */
static void matvec(const Table *t, const float *x, float *y)
{
    float sx = to_ints(x, t->cols, xq);
    apply(t, xq, q_total, sx, y);
}

/* For n letters: accv[r * n + i] = row r of the table times letter i's
   vector, which is in xqv as integers.

   The columns are taken in slices of little_slice. The n letters' parts of
   a slice are copied next to each other into xsl, where they stay in the
   level 1 cache while every row's part of the slice streams past. (Left
   where they are, vlen apart, eight letters' parts fall on too few cache
   sets and push each other out.) */
#define MAX_SLICE 512
static int little_slice = MAX_SLICE;
static short xsl[LITTLE_BATCH * MAX_SLICE] __attribute__((aligned(32)));

static void sums_many(const Table *t, int n)
{
    int r, i, k, c0, cn, s0, cols = t->cols, rows = t->rows, part[LITTLE_BATCH];
    int *a;

    for (c0 = 0; c0 < cols; c0 += cn) {
        cn = cols - c0 < little_slice ? cols - c0 : little_slice;
        for (i = 0; i < n; i++)
            memcpy(xsl + i * cn, xqv + i * vlen + c0, cn * sizeof(short));
        if (t->bits == 4) {
            const unsigned char *w = (const unsigned char *)t->w + c0 / 2;
            int bytes = cn / 2, step = AHEAD / bytes > 0 ? AHEAD / bytes : 1;
            for (r = 0, a = accv; r < rows; r++, w += cols / 2, a += n) {
                if (r % step == 0) {    /* the next rows' lines together: see warm */
                    k = rows - r < step ? rows - r : step;
                    if (cn == cols)
                        warm(w, (long)k * bytes);
                    else
                        for (i = 0; i < k; i++)
                            warm(w + (long)i * (cols / 2), bytes);
                }
                warm(a, n * sizeof(int));
                if (c0 == 0) {
                    row4_many(w, cn, xsl, n, a);
                } else {
                    row4_many(w, cn, xsl, n, part);
                    for (i = 0; i < n; i++)
                        a[i] += part[i];
                }
            }
        } else {
            const signed char *w = t->w + c0;
            for (r = 0, a = accv; r < rows; r++, w += cols, a += n) {
                warm(a, n * sizeof(int));
                for (i = 0; i < n; i++) {
                    s0 = dot8(w, cn, xsl + i * cn);
                    a[i] = c0 ? a[i] + s0 : s0;
                }
            }
        }
    }
    mmx_end();
}

/* For n letters: y[i] = table * x[i], x[i] in xqv with scale sxv[i] and
   sum xtv[i]; y[i] is ystride floats after y[i - 1]. */
static void apply_many(const Table *t, int n, float *y, int ystride)
{
    int r, i, sum, rows = t->rows;

    if (n == 1) {
        apply(t, xqv, xtv[0], sxv[0], y);
        return;
    }
    sums_many(t, n);
    for (i = 0; i < n; i++) {
        sum = t->bits == 4 ? 8 * xtv[i] : 0;
        warm(y + i * ystride, rows * sizeof(float));
        for (r = 0; r < rows; r++)
            y[i * ystride + r] = (float)(accv[r * n + i] - sum) * sxv[i] * t->scale[r];
    }
}

/* y = x scaled to a standard size, times the gains g */
static void norm(const float *x, const float *g, float *y)
{
    int i;
    float s = 0.0f;
    for (i = 0; i < D; i++)
        s += x[i] * x[i];
    s = (float)(1.0 / sqrt(s / D + 1e-5));
    warm(y, D * sizeof(float));
    for (i = 0; i < D; i++)
        y[i] = x[i] * s * g[i];
}

/* e to the power x, quietly 0 for very negative x */
static float safe_exp(float x)
{
    if (x < -60.0f)
        return 0.0f;
    return (float)exp(x);
}

/* keep a list of D numbers as bytes (each plus 128), returning the scale */
static float store(unsigned char *dst, const float *src)
{
    union { float f; int i; } big;
    float k;
    int i, v, b = 0;

    for (i = 0; i < D; i++) {
        v = float_bits(src + i) & 0x7FFFFFFF;
        if (v > b) b = v;
    }
    big.i = b;
    if (big.f < 1e-20f)
        big.f = 1e-20f;
    k = 127.0f / big.f;
    warm(dst, D);
    for (i = 0; i < D; i++)
        dst[i] = (unsigned char)(nearest(src[i] * k) + 128);
    return big.f / 127.0f;
}

/* ---- the hidden layer --------------------------------------------- */

/* After the first table of the hidden layer only about one hidden unit in
   15 is above 0, and the rest count as 0. So the second table, f2, is not
   multiplied row by row: the columns of the units above 0 are added up,
   each times its unit (col_add4x2), which takes a fraction of the time
   and gives exactly the same sums. For that, f2 is kept a second time by
   columns (f2c, made when the file is loaded). */

/* Which hidden units are above 0, for n letters: f1's row sums are
   sums[r * n + i], and xsum8[i] is 8 times the sum of letter i's numbers.
   Letter i's units go to hr and hi, HID apart. */
static void alive(const int *sums, int n, const int *xsum8)
{
    int r, i, v, a;

    for (i = 0; i < n; i++)
        hn[i] = 0;
    if (n == 1) {
        int x8 = xsum8[0];
        for (r = 0, a = 0; r < HID; r++) {
            v = sums[r] - x8;
            if (v > 0) {
                hr[a] = (short)r;
                hi[a++] = v;
            }
        }
        hn[0] = a;
        return;
    }
    for (r = 0; r < HID; r++, sums += n)
        for (i = 0; i < n; i++) {
            v = sums[i] - xsum8[i];
            if (v > 0) {
                a = hn[i]++;
                hr[i * HID + a] = (short)r;
                hi[i * HID + a] = v;
            }
        }
}

/* The hidden layer's output for letter i after alive(): out = f2 * the units
   above 0, where sx is the scale of the letter's vector. */
static void hidden(int l, int i, float sx, float *out)
{
    const short *rr = hr + i * HID;
    const int *vi = hi + i * HID;
    const float *sc = f1[l].scale;
    const unsigned char *cols = f2c[l], *ca, *cb;
    union { float f; int i; } big;
    float k, sx2;
    long most = 2147483647L / (HID * 128L);
    int a, r, v, b = 0, n = hn[i], m = 0, total = 0;

    warm(hv, n * sizeof(float));
    for (a = 0; a < n; a++)
        hv[a] = (float)vi[a] * sx * sc[rr[a]];
    for (a = 0; a < n; a++) {           /* all above 0, so the bits are in order */
        v = float_bits(hv + a);
        if (v > b) b = v;
    }
    big.i = b;
    if (n == 0 || big.f < 1e-30f) {
        memset(out, 0, D * sizeof(float));
        return;
    }
    if (most > 16383)
        most = 16383;
    k = (float)most / big.f;
    warm(hc, n * sizeof(short));
    warm(hq, n * sizeof(int));
    for (a = 0; a < n; a++) {           /* as to_ints would write them */
        v = nearest(hv[a] * k);
        if (v > 0) {
            hc[m] = rr[a];
            hq[m++] = v;
            total += v;
        }
    }
    warm(acc2, D * sizeof(int));
    memset(acc2, 0, D * sizeof(int));
    for (a = 0; a < m; a += 2) {        /* two columns at a time; the last may be alone */
        ca = cols + (long)hc[a] * (D / 2);
        cb = a + 1 < m ? cols + (long)hc[a + 1] * (D / 2) : ca;
        warm(ca, D / 2);
        warm(cb, D / 2);
        col_add4x2(ca, cb, D, hq[a], a + 1 < m ? hq[a + 1] : 0, acc2);
    }
    mmx_end();
    sx2 = as_float(big.f / (float)most);
    total *= 8;                         /* the weights were stored plus 8 */
    sc = f2[l].scale;
    warm(out, D * sizeof(float));
    for (r = 0; r < D; r++)
        out[r] = (float)(acc2[r] - total) * sx2 * sc[r];
}

/* f2 of layer l by columns: column j is D / 2 bytes, packed like a row.
   A block of 16 rows by 16 columns is 16 nibbles each way: word k of a
   row's four holds columns k, k + 4, k + 8 and k + 12, word k2 of a
   column's four holds rows k2, k2 + 4, k2 + 8 and k2 + 12. So the four row
   words k of rows k2, k2 + 4, k2 + 8 and k2 + 12 are a square of 4 by 4
   nibbles, and turned over they are the four column words k2 of columns
   k, k + 4, k + 8 and k + 12. The blocks go down 16 columns at a time, so
   that the columns are written while they are in the level 1 cache. */
static void build_columns(int l)
{
    const unsigned char *w = (const unsigned char *)f2[l].w, *row;
    unsigned char *cols = f2c[l], *c0, *c1, *c2, *c3;
    unsigned in[16][4], x, y, t;
    long rowbytes = HID / 2, colbytes = D / 2;
    int g, b, r, k, k2;

    for (b = 0; b < HID / 16; b++) {
        warm(cols + b * 16 * colbytes, 16 * colbytes);
        for (g = 0; g < D / 16; g++) {
            row = w + g * 16 * rowbytes + b * 8;
            for (r = 0; r < 16; r++, row += rowbytes)
                for (k = 0; k < 4; k++)
                    in[r][k] = row[2 * k] | (row[2 * k + 1] << 8);
            for (k = 0; k < 4; k++) {
                c0 = cols + (b * 16 + k) * colbytes + g * 8;    /* column k of the 16 */
                c1 = c0 + 4 * colbytes;                         /* k + 4, k + 8, k + 12 */
                c2 = c1 + 4 * colbytes;
                c3 = c2 + 4 * colbytes;
                for (k2 = 0; k2 < 4; k2++) {
                    x = in[k2][k] | (in[4 + k2][k] << 16);
                    y = in[8 + k2][k] | (in[12 + k2][k] << 16);
                    t = ((x >> 12) ^ x) & 0x0000F0F0; x ^= t ^ (t << 12);
                    t = ((y >> 12) ^ y) & 0x0000F0F0; y ^= t ^ (t << 12);
                    t = ((x >> 8) ^ y) & 0x00FF00FF; y ^= t; x ^= t << 8;
                    c0[2 * k2] = (unsigned char)x;         c0[2 * k2 + 1] = (unsigned char)(x >> 8);
                    c1[2 * k2] = (unsigned char)(x >> 16); c1[2 * k2 + 1] = (unsigned char)(x >> 24);
                    c2[2 * k2] = (unsigned char)y;         c2[2 * k2 + 1] = (unsigned char)(y >> 8);
                    c3[2 * k2] = (unsigned char)(y >> 16); c3[2 * k2 + 1] = (unsigned char)(y >> 24);
                }
            }
        }
    }
}

/* the hidden layer for one letter: the vector x (scale sx, sum xsum) to y */
static void think(int l, const short *x, int xsum, float sx, float *y)
{
    int i, x8 = 8 * xsum;

    if (f2c != NULL) {
        row_sums4((const unsigned char *)f1[l].w, HID, D, x, acc);
        alive(acc, 1, &x8);
        hidden(l, 0, sx, y);
        return;
    }
    apply(&f1[l], x, xsum, sx, bm);     /* 8-bit weights: every row */
    for (i = 0; i < HID; i++)
        if (bm[i] < 0.0f) bm[i] = 0.0f;
    matvec(&f2[l], bm, y);
}

/* the same for n letters, vectors in xqv: y[i] is D floats after y[i - 1] */
static void think_many(int l, int n, float *y)
{
    int i, k, x8[LITTLE_BATCH];
    float *x;

    if (n == 1) {
        think(l, xqv, xtv[0], sxv[0], y);
        return;
    }
    if (f2c != NULL) {
        sums_many(&f1[l], n);
        for (k = 0; k < n; k++)
            x8[k] = 8 * xtv[k];
        alive(accv, n, x8);
        for (k = 0; k < n; k++)
            hidden(l, k, sxv[k], y + k * D);
        return;
    }
    apply_many(&f1[l], n, nm, HID);
    for (k = 0; k < n; k++) {
        x = nm + k * HID;
        for (i = 0; i < HID; i++)
            if (x[i] < 0.0f) x[i] = 0.0f;
        sxv[k] = to_ints(x, HID, xqv + k * vlen);
        xtv[k] = q_total;
    }
    apply_many(&f2[l], n, y, D);
}

/* ---- the network -------------------------------------------------- */

/* keep the key k and value v of the letter at position p in layer l */
static void remember(int l, int p, const float *k, const float *v)
{
    int i, h;
    unsigned char *kl = kc + (long)l * CTX * D, *vl = vc + (long)l * CTX * D, *kh;
    ks[l * CTX + p] = store(vtmp, k);
    for (h = 0; h < H; h++) {
        kh = kl + ((long)h * CTX + p) * HD;
        warm(kh, HD);
        memcpy(kh, vtmp + h * HD, HD);
    }
    vs[l * CTX + p] = store(vtmp, v);
    for (i = 0; i < D; i++)
        vl[(long)i * CTX + p] = vtmp[i];
}

/* ---- looking back -------------------------------------------------

   How much an earlier letter counts is e to the power of its score, less
   the best score: e to the power -d with d from 0 up, for every earlier
   letter, in every head of every layer: 12,000 times a letter for 8 layers
   of 6 heads with 256 letters behind them. The C library's exp takes a
   Pentium MMX about 240 cycles. So it is read from a table: with
   u = d * 256 / ln 2 and i the whole number nearest to u,

       e^-d = 2^-(i/256) * e^-((u - i) * ln 2 / 256)

   The first factor is one of 256 table entries with (i >> 8) taken off its
   exponent, which is a subtraction on the float's bits; the second is so
   near 1 that 1 - x stands for e^-x, good to one part in a million. That
   is far finer than the 14 bits the result is rounded to afterwards. */
static int exp_bits[256];               /* the bits of 2^-(k/256) as a float */
#define EXP_STEPS 369.3299304f          /* 256 / ln 2 */
#define EXP_FINE  0.002707606173f       /* ln 2 / 256 */
#define EXP_NONE  0x42700000            /* the bits of 60.0f: beyond it, 0 as before */

static void exp_table(void)
{
    union { float f; int i; } u;
    int k;
    for (k = 0; k < 256; k++) {
        u.f = (float)pow(2.0, -k / 256.0);
        exp_bits[k] = u.i;
    }
}

/* does any of the 32 numbers at q differ from 0? */
static int any32(const short *q)
{
    int i, two, v = 0;
    for (i = 0; i < 32; i += 2) {
        memcpy(&two, q + i, sizeof(two));   /* two numbers in one read */
        v |= two;
    }
    return v != 0;
}

/* attention in layer l for the letter at position p, whose question is
   qv: the mix of the values of positions 0 to p, into out */
static void attend(int l, int p, const float *qv, float *out)
{
    int i, j, h, b, b0, v, first, off, total, best, n = p + 1, n32 = (n + 31) & ~31, nb = n32 / 32;
    const unsigned char *kl = kc + (long)l * CTX * D, *vl = vc + (long)l * CTX * D, *vh;
    const float *ksl = ks + l * CTX, *vsl = vs + l * CTX;
    union { float f; int i; } big, d, e, r;
    float c, k, t, sum, sx;
    long most = 2147483647L / (n32 * 256L);    /* a value byte is up to 255 */

    if (most > 16383)
        most = 16383;
    for (h = 0; h < H; h++) {
        /* how well each earlier letter's key fits this question */
        sx = to_ints(qv + h * HD, HD, xq2);
        off = 128 * q_total;            /* the keys were stored plus 128 */
        rows_u8(kl + (long)h * CTX * HD, n, HD, HD, xq2, acc);
        /* the best score: the bits of a float, turned over when the sign bit
           is set, are whole numbers in the same order as the floats */
        c = as_float(sx * att_mul);
        best = -2147483647 - 1;
        warm(bs, n * sizeof(float));
        for (j = 0; j < n; j++) {
            bs[j] = (float)(acc[j] - off) * c * ksl[j];
            v = float_bits(bs + j);
            v ^= (v >> 31) & 0x7FFFFFFF;
            if (v > best) best = v;
        }
        big.i = best ^ ((best >> 31) & 0x7FFFFFFF);
        /* each letter's share (see above), times the scale of its value */
        sum = 0.0f;
        best = 0;
        for (j = 0; j < n; j++) {
            d.f = big.f - bs[j];
            if (d.i < EXP_NONE) {
                t = d.f * EXP_STEPS;
                r.f = t + 12582912.0f;
                i = r.i - 0x4B400000;   /* nearest(t) */
                e.i = exp_bits[i & 255] - ((i >> 8) << 23);
                e.f *= 1.0f - (t - (float)i) * EXP_FINE;
                sum += e.f;
                bs[j] = e.f * vsl[j];
                v = float_bits(bs + j);
                if (v > best) best = v;
            } else {
                bs[j] = 0.0f;
            }
        }
        /* as whole numbers up to most; dividing by the sum is left to the
           scale, so that no letter needs a division */
        big.i = best;
        if (big.f < 1e-30f) {
            memset(out + h * HD, 0, HD * sizeof(float));
            continue;
        }
        k = (float)most / big.f;
        total = 0;
        warm(xq2, n32 * sizeof(short));
        for (j = 0; j < n; j++) {
            v = nearest(bs[j] * k);
            xq2[j] = (short)v;
            total += v;
        }
        for (; j < n32; j++)
            xq2[j] = 0;
        sx = as_float(big.f / (sum * (float)most));
        off = 128 * total;              /* the values were stored plus 128 */
        /* Many shares are 0, often for whole turns. The values are taken 32
           positions at a time, which is one cache line of every row, and
           lines whose shares are all 0 are not read. */
        vh = vl + (long)h * HD * CTX;
        first = 1;
        for (b = 0; b < nb; b = b0) {
            while (b < nb && !any32(xq2 + b * 32))
                b++;
            if (b == nb)
                break;
            for (b0 = b + 1; b0 < nb && any32(xq2 + b0 * 32); b0++)
                ;
            rows_u8(vh + b * 32, HD, (b0 - b) * 32, CTX, xq2 + b * 32, first ? acc : acc3);
            if (!first)
                for (i = 0; i < HD; i++)
                    acc[i] += acc3[i];
            first = 0;
        }
        if (first)
            memset(acc, 0, HD * sizeof(int));
        warm(out + h * HD, HD * sizeof(float));
        for (i = 0; i < HD; i++)
            out[h * HD + i] = (float)(acc[i] - off) * sx;
    }
}

/* Reads n letters (at most LITTLE_BATCH) at positions p to p + n - 1, as n
   calls of little_read would, but taking each weight from memory once for
   all n. Only the last letter's scores are worked out. */
void little_read_many(const int *toks, int p, int n)
{
    int i, k, l;
    const signed char *e, *q;
    float es, ps, *x;

    if (n <= 1) {
        if (n == 1)
            little_read(toks[0], p);
        return;
    }
    for (k = 0; k < n; k++) {
        e = emb.w + toks[k] * D;
        q = pos.w + (p + k) * D;
        es = emb.scale[toks[k]];
        ps = pos.scale[p + k];
        warm(nx + k * D, D * sizeof(float));
        for (i = 0; i < D; i++)
            nx[k * D + i] = e[i] * es + q[i] * ps;
    }
    for (l = 0; l < L; l++) {
        /* look back at the earlier letters */
        for (k = 0; k < n; k++) {
            norm(nx + k * D, g1[l], nh + k * D);
            sxv[k] = to_ints(nh + k * D, D, xqv + k * vlen);
            xtv[k] = q_total;
        }
        apply_many(&wk[l], n, nt, D);
        apply_many(&wv[l], n, na, D);
        for (k = 0; k < n; k++)
            remember(l, p + k, nt + k * D, na + k * D);
        apply_many(&wq[l], n, nq, D);
        for (k = 0; k < n; k++) {
            attend(l, p + k, nq + k * D, na + k * D);
            sxv[k] = to_ints(na + k * D, D, xqv + k * vlen);
            xtv[k] = q_total;
        }
        apply_many(&wo[l], n, nt, D);
        for (k = 0; k < n; k++) {
            x = nx + k * D;
            for (i = 0; i < D; i++)
                x[i] += nt[k * D + i];
            norm(x, g2[l], nh + k * D);
            sxv[k] = to_ints(nh + k * D, D, xqv + k * vlen);
            xtv[k] = q_total;
        }

        /* think about it */
        think_many(l, n, nt);
        for (k = 0; k < n; k++)
            for (i = 0; i < D; i++)
                nx[k * D + i] += nt[k * D + i];
    }
    norm(nx + (n - 1) * D, gf, bh);
    matvec(&emb, bh, score);
}

void little_read(int tok, int p)
{
    int i, l, xt;
    const signed char *e = emb.w + tok * D;
    const signed char *q = pos.w + p * D;
    float sx, es = emb.scale[tok], ps = pos.scale[p];

    warm(bx, D * sizeof(float));
    for (i = 0; i < D; i++)
        bx[i] = e[i] * es + q[i] * ps;

    for (l = 0; l < L; l++) {
        /* look back at the earlier letters */
        norm(bx, g1[l], bh);
        sx = to_ints(bh, D, xq);
        xt = q_total;
        apply(&wk[l], xq, xt, sx, bt);
        apply(&wv[l], xq, xt, sx, bq);
        remember(l, p, bt, bq);
        apply(&wq[l], xq, xt, sx, bq);
        attend(l, p, bq, ba);
        matvec(&wo[l], ba, bt);
        for (i = 0; i < D; i++)
            bx[i] += bt[i];

        /* think about it */
        norm(bx, g2[l], bh);
        sx = to_ints(bh, D, xq);
        think(l, xq, q_total, sx, bt);
        for (i = 0; i < D; i++)
            bx[i] += bt[i];
    }
    norm(bx, gf, bh);
    matvec(&emb, bh, score);
}

/* With creativity 0 the best letter. Otherwise a random one among the
   letters that fit nearly as well. */
int little_next(void)
{
    int i, best = 0;
    float t, sum = 0.0f, r;

    for (i = 1; i < LITTLE_VOCAB; i++)
        if (score[i] > score[best]) best = i;
    if (creativity <= 0)
        return best;
    t = creativity / 5.0f;
    for (i = 0; i < LITTLE_VOCAB; i++) {
        bs[i] = safe_exp((score[i] - score[best]) / t);
        if (bs[i] < 0.15f) bs[i] = 0.0f;      /* never pick unlikely letters */
        sum += bs[i];
    }
    r = sum * (float)(rand() % 10000) / 10000.0f;
    for (i = 0; i < LITTLE_VOCAB; i++) {
        r -= bs[i];
        if (r < 0.0f && bs[i] > 0.0f) return i;
    }
    return best;
}

int little_max_question(void)
{
    int n = little_ctx * 9 / 16;
    return n > LITTLE_MAXQ ? LITTLE_MAXQ : n;
}

int little_clean(const char *line, char *q, int max)
{
    int i, n = 0, lower = 0, upper = 0;
    for (i = 0; line[i] && n < max; i++)
        if (line[i] >= 32 && line[i] <= 126)
            q[n++] = line[i];
    while (n > 0 && q[n - 1] == ' ')
        n--;
    q[n] = 0;
    for (i = 0; i < n; i++) {
        if (q[i] >= 'a' && q[i] <= 'z') lower++;
        if (q[i] >= 'A' && q[i] <= 'Z') upper++;
    }
    if (upper > 0 && lower == 0)
        for (i = 0; i < n; i++)
            if (q[i] >= 'A' && q[i] <= 'Z') q[i] += 'a' - 'A';
    return n;
}

int little_is_word(const char *s, const char *word)
{
    int i;
    for (i = 0; s[i] && word[i]; i++)
        if ((s[i] | 32) != word[i]) return 0;
    return s[i] == 0 && word[i] == 0;
}

/* ---- clock slots ---------------------------------------------------- */

static const char *const day_names[7] = {
    "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"
};
static const char *const month_names[12] = {
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December"
};

/* The value of a slot from the clock now, into out; returns its length, or
   -1 if name is not a slot. */
int little_slot(const char *name, char *out)
{
    time_t t = time(NULL);
    struct tm *tm = localtime(&t);
    int h;

    if (tm == NULL)
        return -1;
    h = tm->tm_hour % 12 == 0 ? 12 : tm->tm_hour % 12;
    if (strcmp(name, "time") == 0)
        return sprintf(out, "%d:%02d %s", h, tm->tm_min, tm->tm_hour < 12 ? "AM" : "PM");
    if (strcmp(name, "date") == 0)
        return sprintf(out, "%s %d, %d", month_names[tm->tm_mon], tm->tm_mday, tm->tm_year + 1900);
    if (strcmp(name, "day") == 0)
        return sprintf(out, "%s", day_names[tm->tm_wday]);
    if (strcmp(name, "tomorrow") == 0)
        return sprintf(out, "%s", day_names[(tm->tm_wday + 1) % 7]);
    if (strcmp(name, "yesterday") == 0)
        return sprintf(out, "%s", day_names[(tm->tm_wday + 6) % 7]);
    if (strcmp(name, "month") == 0)
        return sprintf(out, "%s", month_names[tm->tm_mon]);
    if (strcmp(name, "year") == 0)
        return sprintf(out, "%d", tm->tm_year + 1900);
    if (strcmp(name, "season") == 0)       /* by the month, the northern half of the world */
        return sprintf(out, "%s", tm->tm_mon == 11 || tm->tm_mon < 2 ? "winter" : tm->tm_mon < 5 ? "spring" :
                                  tm->tm_mon < 8 ? "summer" : "autumn");
    if (strcmp(name, "daypart") == 0)
        return sprintf(out, "%s", tm->tm_hour >= 5 && tm->tm_hour < 12 ? "morning" :
                                  tm->tm_hour >= 12 && tm->tm_hour < 17 ? "afternoon" :
                                  tm->tm_hour >= 17 && tm->tm_hour < 21 ? "evening" : "night");
    return -1;
}

void little_show_start(LittleShow *s)
{
    s->n = -1;
    s->comma = 0;
}

/* what was held back since '{', as the network wrote it */
static int show_held(LittleShow *s, char *out)
{
    int n = 0;

    if (s->n >= 0) {
        out[n++] = '{';
        memcpy(out + n, s->name, s->n);
        n += s->n;
    }
    s->n = -1;
    return n;
}

static int show_letter(LittleShow *s, int ch, char *out)
{
    int n;

    if (s->n < 0) {
        if (ch == '{') {
            s->n = 0;
            return 0;
        }
        out[0] = (char)ch;
        return 1;
    }
    if (ch == '}') {
        s->name[s->n] = 0;
        n = little_slot(s->name, out);
        if (n >= 0) {
            s->n = -1;
            return n;
        }
        n = show_held(s, out);
        out[n++] = '}';
        return n;
    }
    if (ch >= 'a' && ch <= 'z' && s->n < (int)sizeof(s->name) - 1) {
        s->name[s->n++] = (char)ch;
        return 0;
    }
    n = show_held(s, out);              /* not a slot after all */
    if (ch == '{') {
        s->n = 0;
        return n;
    }
    out[n++] = (char)ch;
    return n;
}

int little_show(LittleShow *s, int ch, char *out)
{
    int k = 0;

    if (s->comma) {                     /* not the last letter after all */
        out[k++] = ',';
        s->comma = 0;
    }
    if (ch == ',' && s->n < 0) {
        s->comma = 1;
        return k;
    }
    return k + show_letter(s, ch, out + k);
}

int little_show_end(LittleShow *s, char *out)
{
    int n = show_held(s, out);

    if (s->comma)
        out[n++] = '.';
    s->comma = 0;
    return n;
}

/* ---- earlier turns -------------------------------------------------- */

/* A network with a context of 512 letters or more was taught with the last
   turns in front of a question, as "question\nanswer\n" letters, so that "what
   else can I get there?" can lean on the answer before. Little keeps them:
   what the network has read stays in its memory, so a new question costs only
   its own letters. After TURN_MAX turns, or when the next question and room
   for its answer might not fit, only the last turn is kept, and it is read
   again from the start: little_tidy() does that between questions, while the
   person reads and types, a few seconds on a Pentium, about every third
   question. A smaller network gets each question on its own, as before. */
#define TURN_MAX    3           /* earlier turns the network was taught to see */
#define ANSWER_ROOM 160         /* letters kept free for an answer */

static int conv[LITTLE_MAXCTX + 1];        /* every letter of the kept turns */
static int conv_n, conv_read;              /* how many; how many the network has read */
static int turn_at[TURN_MAX + 2], turns;   /* where each turn starts; finished turns */

int little_memory(void)
{
    return little_ctx >= 512;
}

void little_forget(void)
{
    conv_n = conv_read = turns = 0;
}

static void drop_oldest(void)
{
    int i, cut = turns > 1 ? turn_at[1] : conv_n;

    memmove(conv, conv + cut, (conv_n - cut) * sizeof(conv[0]));
    conv_n -= cut;
    for (i = 1; i < turns; i++)
        turn_at[i - 1] = turn_at[i] - cut;
    turns--;
    conv_read = 0;                          /* every letter has a new place */
}

int little_pending(void)
{
    return conv_n - conv_read;
}

int little_tidy(int most)
{
    int k;

    while (most > 0 && conv_read < conv_n) {
        k = conv_n - conv_read;
        if (k > little_batch)
            k = little_batch;
        little_read_many(conv + conv_read, conv_read, k);
        conv_read += k;
        most -= k;
    }
    return conv_n - conv_read;
}

int little_begin(int len)
{
    if (!little_memory())
        little_forget();
    while (turns > 0 && conv_n + len + 1 + ANSWER_ROOM > little_ctx)
        drop_oldest();
    turn_at[turns] = conv_n;
    return little_pending() + len + 1;
}

void little_feed(const int *toks, int n)
{
    memcpy(conv + conv_n, toks, n * sizeof(conv[0]));
    conv_n += n;
    little_tidy(conv_n);
}

int little_room(void)
{
    return conv_n < little_ctx;
}

void little_take(int tok)
{
    conv[conv_n] = tok;
    little_read(tok, conv_n);
    conv_n++;
    conv_read = conv_n;
}

void little_end(int finished)
{
    if (!finished) {                        /* stopped before the question was read */
        conv_n = turn_at[turns];
        if (conv_read > conv_n)
            conv_read = conv_n;
        return;
    }
    if (!little_memory()) {
        little_forget();
        return;
    }
    if (conv_n < LITTLE_MAXCTX)
        conv[conv_n++] = LITTLE_END;        /* read with the next letters */
    turns++;
    if (turns > TURN_MAX || conv_n + little_max_question() / 2 + ANSWER_ROOM > little_ctx)
        while (turns > 1)
            drop_oldest();
}

/* ---- plain text and batch modes ------------------------------------ */

static double seconds(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
}

/* Answers q into out (LITTLE_MAXCTX + 1 bytes), with the clock slots filled
   in; returns the number of letters the network wrote. */
static int answer(const char *q, char *out, int echo)
{
    int p, tok, n = 0, k, w, len = (int)strlen(q), toks[LITTLE_BATCH];
    int shown = 0;
    char buf[LITTLE_SHOWMAX];
    LittleShow show;

    little_show_start(&show);
    little_begin(len);
    for (p = 0; p <= len; p += k) {     /* the question and its end mark, after the turns before */
        for (k = 0; k < little_batch && p + k <= len; k++)
            toks[k] = p + k < len ? LITTLE_TOKEN((unsigned char)q[p + k]) : LITTLE_END;
        little_feed(toks, k);
    }
    while (little_room()) {
        tok = little_next();
        if (tok <= LITTLE_END)
            break;
        n++;
        w = little_show(&show, LITTLE_LETTER(tok), buf);
        if (w > LITTLE_MAXCTX - shown)
            w = LITTLE_MAXCTX - shown;
        memcpy(out + shown, buf, w);
        if (echo && w > 0) {
            fwrite(buf, 1, w, stdout);
            fflush(stdout);
        }
        shown += w;
        little_take(tok);
    }
    little_end(1);
    w = little_show_end(&show, buf);
    if (w > LITTLE_MAXCTX - shown)
        w = LITTLE_MAXCTX - shown;
    memcpy(out + shown, buf, w);
    if (echo && w > 0)
        fwrite(buf, 1, w, stdout);
    out[shown + w] = 0;
    return n;
}

/* has the person pressed Enter? (the terminal keeps the line until then) */
static int line_waiting(void)
{
    fd_set f;
    struct timeval tv = { 0, 0 };

    FD_ZERO(&f);
    FD_SET(0, &f);
    return select(1, &f, NULL, NULL, &tv) > 0;
}

static int plain_main(int batch)
{
    static char line[1024], q[LITTLE_MAXQ + 1], out[LITTLE_MAXCTX + 1];
    int n, maxq = little_max_question();
    double t;

    if (!batch) {
        printf("Little%s: %ld weights, %d layers, %d wide. Creativity %d.\n",
               little_mmx ? " MMX" : "", little_weights, little_layers, little_width, creativity);
        printf("Type a question, or QUIT to stop.\n");
    }
    for (;;) {
        if (!batch) {
            printf("\n> ");
            fflush(stdout);
            while (little_pending() > 0 && !line_waiting())  /* turns read again while the person types */
                little_tidy(little_batch);
        }
        if (fgets(line, sizeof(line), stdin) == NULL)
            break;
        if (little_clean(line, q, maxq) == 0) {
            if (batch)
                putchar('\n');
            continue;
        }
        if (!batch && (little_is_word(q, "quit") || little_is_word(q, "exit")))
            break;
        if (batch) {
            answer(q, out, 0);
            printf("%s\n", out);
            continue;
        }
        printf("  ");
        t = seconds();
        n = answer(q, out, 1);
        printf("\n   [%d letters in %.1f seconds]\n", n, seconds() - t);
    }
    return 0;
}

/* little.bin in the current directory, else next to this program */
static const char *find_model(const char *argv0)
{
    static char path[4096];
    char *slash;
    int n;

    if (access("little.bin", R_OK) == 0)
        return "little.bin";
    n = (int)readlink("/proc/self/exe", path, sizeof(path) - 16);
    if (n <= 0) {
        strncpy(path, argv0, sizeof(path) - 16);
        path[sizeof(path) - 16] = 0;
        n = (int)strlen(path);
    } else {
        path[n] = 0;
    }
    slash = strrchr(path, '/');
    if (slash == NULL)
        return "little.bin";
    strcpy(slash + 1, "little.bin");
    return path;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *term = getenv("TERM"), *err, *b = getenv("LITTLE_BATCH");
    const char *m = getenv("LITTLE_MMX");
    int i, plain = 0, batch = 0;

    little_mmx = cpu_has_mmx() && !(m && strcmp(m, "0") == 0);

    if (b && *b >= '1' && *b <= '0' + LITTLE_BATCH && b[1] == 0)
        little_batch = *b - '0';          /* for speed tests */

    for (i = 1; i < argc; i++) {
        if (argv[i][0] >= '0' && argv[i][0] <= '9' && argv[i][1] == 0)
            creativity = argv[i][0] - '0';
        else if (strcmp(argv[i], "-p") == 0)
            plain = 1;
        else if (strcmp(argv[i], "-b") == 0)
            batch = 1;
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc)
            model = argv[++i];
        else {
            fprintf(stderr, "usage: little [-p | -b] [-m FILE] [0-9]\n"
                            "  -p plain text   -b one answer per line   -m weight file\n"
                            "  0-9 creativity (0 = always the surest answer)\n");
            return 2;
        }
    }
    if (model == NULL)
        model = find_model(argv[0]);
    srand((unsigned)time(NULL));

    if (!plain && !batch && isatty(0) && isatty(1) && term && strcmp(term, "dumb") != 0)
        return tui_main(model);

    err = little_load(model, NULL);
    if (err) {
        fprintf(stderr, "little: %s: %s\n", model, err);
        return 1;
    }
    return plain_main(batch);
}
