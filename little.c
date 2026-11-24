/* little.c - Little, a small question answering transformer for Linux.

   The network reads and writes one letter at a time. Its weights are bytes
   with one scale per row; the weight file is mapped into memory, not
   copied, so a network needs little more memory than its file size.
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
static float att_div;                   /* sqrt(HD) */
static Table emb, pos, *wq, *wk, *wv, *wo, *f1, *f2;
static const float **g1, **g2, *gf;

/* Memory of earlier letters: for every layer and position, the key and
   value lists of D numbers, kept as bytes with one scale per list. Keys
   are stored a position per row, values a number per row (CTX positions
   across), so that both parts of attention are rows times a vector. */
static signed char *kc, *vc, *vtmp;
static float *ks, *vs;

static float *bx, *bh, *bq, *bt, *ba, *bm, *bs, *score;
static short *xq, *xq2;                 /* vectors as integers   */
static int *acc;                        /* integer row sums      */

/* The same for up to LITTLE_BATCH letters read together (little_read_many) */
static float *nx, *nh, *nq, *nt, *na, *nm;
static short *xqv;                      /* letter i's vector at i * vlen */
static int *accv;                       /* row r, letter i at r * n + i  */
static float sxv[LITTLE_BATCH];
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
static int wbits;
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
    att_div = (float)sqrt((double)HD);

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

    kc = get((long)L * CTX * D);
    vc = get((long)L * CTX * D);
    vtmp = get(D);
    ks = get((long)L * CTX * sizeof(float));
    vs = get((long)L * CTX * sizeof(float));
    big = HID > LITTLE_VOCAB ? HID : LITTLE_VOCAB;
    if (CTX > big) big = CTX;
    bx = get(D * sizeof(float)); bh = get(D * sizeof(float));
    bq = get(D * sizeof(float)); bt = get(D * sizeof(float));
    ba = get(D * sizeof(float)); bm = get(HID * sizeof(float));
    bs = get(big * sizeof(float)); score = get(LITTLE_VOCAB * sizeof(float));
    if (D > big) big = D;
    xq = get(big * sizeof(short));
    xq2 = get(big * sizeof(short));
    acc = get(big * sizeof(int));
    vlen = HID > D ? HID : D;
    nx = get(LITTLE_BATCH * D * sizeof(float)); nh = get(LITTLE_BATCH * D * sizeof(float));
    nq = get(LITTLE_BATCH * D * sizeof(float)); nt = get(LITTLE_BATCH * D * sizeof(float));
    na = get(LITTLE_BATCH * D * sizeof(float)); nm = get(LITTLE_BATCH * HID * sizeof(float));
    xqv = get(LITTLE_BATCH * vlen * sizeof(short));
    accv = get(LITTLE_BATCH * vlen * sizeof(int));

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
    if (progress)
        progress(100);
    return NULL;
}

/* ---- arithmetic -------------------------------------------------- */

/* The nearest whole number to v (|v| below 4 million). A cast would switch
   the FPU's rounding mode twice, which is slow on a Pentium. */
static int nearest(float v)
{
    union { float f; int i; } u;
    u.f = v + 12582912.0f;              /* 1.5 * 2^23: the units fall into place */
    return u.i - 0x4B400000;
}

/* x as whole numbers, as large as a row of n bytes times them can be without
   overflowing a 32-bit sum (at most 16383, so MMX pairs cannot overflow
   either). Returns the scale. */
static float to_ints(const float *x, int n, short *q)
{
    float big = 0.0f, v, k;
    long most = 2147483647L / (n * 128L);
    int i;

    if (most > 16383)
        most = 16383;
    for (i = 0; i < n; i++) {
        v = x[i] < 0 ? -x[i] : x[i];
        if (v > big) big = v;
    }
    if (big < 1e-30f) {
        memset(q, 0, n * sizeof(short));
        return 0.0f;
    }
    k = (float)most / big;
    for (i = 0; i < n; i++)
        q[i] = (short)nearest(x[i] * k);
    return big / (float)most;
}

/* out[r] = row r of the bytes w times x. Rows are cols long (a multiple
   of 8) and start stride bytes apart.

   The MMX loop takes 16 bytes a turn. Each byte becomes a 16-bit word by
   pairing it with a byte of its sign (from a compare), which keeps the
   Pentium's single shift unit free; two sums let the two halves overlap.
   pmaddwd multiplies four words and adds them in pairs. */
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

/* The same for 4-bit rows (cols a multiple of 16, packed as described at
   the top), giving the sums of (weight + 8) times x.

   Each 8 bytes hold 16 weights in four words. Masking a word's low nibbles
   gives weights 0-3 as words, shifting by 4, 8 and 12 gives the others:
   three shifts and three masks per 16 weights, and no unpacking. */
#if LITTLE_X86
static const unsigned long long nibble_mask __attribute__((aligned(8))) = 0x000F000F000F000FULL;

static void row_sums4_mmx(const unsigned char *w, int rows, int cols, const short *x, int *out)
{
    int r;
    for (r = 0; r < rows; r++, w += cols / 2) {
        const unsigned char *wp = w;
        const short *xp = x;
        int n = cols / 16, v;
        __asm__ __volatile__(
            "movq %4, %%mm7\n"
            "pxor %%mm0, %%mm0\n"
            "pxor %%mm4, %%mm4\n"
            "1:\n"
            "movq (%1), %%mm1\n"
            "movq %%mm1, %%mm2\n"
            "psrlw $4, %%mm2\n"
            "movq %%mm1, %%mm3\n"
            "pand %%mm7, %%mm1\n"           /* weights 0-3   */
            "psrlw $8, %%mm3\n"
            "pand %%mm7, %%mm2\n"           /* weights 4-7   */
            "movq %%mm3, %%mm5\n"
            "pmaddwd   (%2), %%mm1\n"
            "pand %%mm7, %%mm3\n"           /* weights 8-11  */
            "pmaddwd  8(%2), %%mm2\n"
            "psrlw $4, %%mm5\n"             /* weights 12-15 */
            "pmaddwd 16(%2), %%mm3\n"
            "paddd %%mm1, %%mm0\n"
            "pmaddwd 24(%2), %%mm5\n"
            "paddd %%mm2, %%mm4\n"
            "addl $8, %1\n"
            "paddd %%mm3, %%mm0\n"
            "addl $32, %2\n"
            "paddd %%mm5, %%mm4\n"
            "decl %3\n"
            "jnz 1b\n"
            "paddd %%mm4, %%mm0\n"
            "movq %%mm0, %%mm1\n"
            "psrlq $32, %%mm1\n"
            "paddd %%mm1, %%mm0\n"
            "movd %%mm0, %0\n"
            : "=&r"(v), "+r"(wp), "+r"(xp), "+r"(n)
            : "m"(nibble_mask)
            : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm7", X87);
        out[r] = v;
    }
    __asm__ __volatile__("emms" : : : X87);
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

/* ---- several letters at once ------------------------------------------

   While a question is read, its letters do not depend on each other's
   output until attention, so each weight row can be multiplied by several
   letters' vectors while it is in the level 1 cache. The row comes from
   memory once instead of once per letter. dot4x2 also unpacks each 16
   weights once for two vectors. The sums are the same whole numbers as one
   letter at a time, so the answers are exactly the same. */

#if LITTLE_X86
static int dot_out0, dot_out1;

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

/* one 4-bit row times x (weights plus 8), as in row_sums4; no emms */
static __inline__ int dot4_mmx(const unsigned char *w, int cols, const short *x)
{
    int n = cols / 16, v;
    __asm__ __volatile__(
        "movq %4, %%mm7\n"
        "pxor %%mm0, %%mm0\n"
        "pxor %%mm4, %%mm4\n"
        "1:\n"
        "movq (%1), %%mm1\n"
        "movq %%mm1, %%mm2\n"
        "psrlw $4, %%mm2\n"
        "movq %%mm1, %%mm3\n"
        "pand %%mm7, %%mm1\n"
        "psrlw $8, %%mm3\n"
        "pand %%mm7, %%mm2\n"
        "movq %%mm3, %%mm5\n"
        "pmaddwd   (%2), %%mm1\n"
        "pand %%mm7, %%mm3\n"
        "pmaddwd  8(%2), %%mm2\n"
        "psrlw $4, %%mm5\n"
        "pmaddwd 16(%2), %%mm3\n"
        "paddd %%mm1, %%mm0\n"
        "pmaddwd 24(%2), %%mm5\n"
        "paddd %%mm2, %%mm4\n"
        "addl $8, %1\n"
        "paddd %%mm3, %%mm0\n"
        "addl $32, %2\n"
        "paddd %%mm5, %%mm4\n"
        "decl %3\n"
        "jnz 1b\n"
        "paddd %%mm4, %%mm0\n"
        "movq %%mm0, %%mm1\n"
        "psrlq $32, %%mm1\n"
        "paddd %%mm1, %%mm0\n"
        "movd %%mm0, %0\n"
        : "=&r"(v), "+r"(w), "+r"(x), "+r"(n)
        : "m"(nibble_mask)
        : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm7", X87);
    return v;
}

/* one 4-bit row times two vectors: each group of four weights is unpacked
   once and multiplied for both letters. A multiply's result is added only
   a few instructions later, as the Pentium needs three cycles for it; an
   earlier order that added it at once took 39 cycles per 16 weights
   instead of 24. */
static __inline__ void dot4x2_mmx(const unsigned char *w, int cols, const short *x0,
                              const short *x1, int *o0, int *o1)
{
    int n = cols / 16;
    __asm__ __volatile__(
        "movq %6, %%mm7\n"
        "pxor %%mm0, %%mm0\n"
        "pxor %%mm4, %%mm4\n"
        "1:\n"
        "movq (%2), %%mm1\n"
        "movq %%mm1, %%mm5\n"
        "pand %%mm7, %%mm1\n"           /* weights 0-3   */
        "psrlw $4, %%mm5\n"
        "movq %%mm1, %%mm2\n"
        "pmaddwd (%3), %%mm1\n"
        "movq %%mm5, %%mm3\n"
        "pmaddwd (%4), %%mm2\n"
        "pand %%mm7, %%mm3\n"           /* weights 4-7   */
        "psrlw $4, %%mm5\n"
        "movq %%mm3, %%mm6\n"
        "pmaddwd 8(%3), %%mm3\n"
        "paddd %%mm1, %%mm0\n"
        "pmaddwd 8(%4), %%mm6\n"
        "paddd %%mm2, %%mm4\n"
        "movq %%mm5, %%mm1\n"
        "pand %%mm7, %%mm1\n"           /* weights 8-11  */
        "psrlw $4, %%mm5\n"             /* weights 12-15 */
        "movq %%mm1, %%mm2\n"
        "pmaddwd 16(%3), %%mm1\n"
        "paddd %%mm3, %%mm0\n"
        "pmaddwd 16(%4), %%mm2\n"
        "paddd %%mm6, %%mm4\n"
        "movq %%mm5, %%mm3\n"
        "pmaddwd 24(%3), %%mm5\n"
        "addl $8, %2\n"
        "pmaddwd 24(%4), %%mm3\n"
        "addl $32, %3\n"
        "paddd %%mm1, %%mm0\n"
        "addl $32, %4\n"
        "paddd %%mm2, %%mm4\n"
        "decl %5\n"
        "paddd %%mm5, %%mm0\n"
        "paddd %%mm3, %%mm4\n"
        "jnz 1b\n"
        "movq %%mm0, %%mm1\n"
        "psrlq $32, %%mm1\n"
        "paddd %%mm1, %%mm0\n"
        "movd %%mm0, %0\n"
        "movq %%mm4, %%mm1\n"
        "psrlq $32, %%mm1\n"
        "paddd %%mm1, %%mm4\n"
        "movd %%mm4, %1\n"
        : "=m"(dot_out0), "=m"(dot_out1), "+r"(w), "+r"(x0), "+r"(x1), "+r"(n)
        : "m"(nibble_mask)
        : "cc", "memory", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", X87);
    *o0 = dot_out0;
    *o1 = dot_out1;
}
#endif

static int dot8_c(const signed char *w, int cols, const short *x)
{
    int c, s = 0;
    for (c = 0; c < cols; c++)
        s += w[c] * x[c];
    return s;
}

static int dot4_c(const unsigned char *w, int cols, const short *x)
{
    int s;
    row_sums4_c(w, 1, cols, x, &s);
    return s;
}

static void dot4x2_c(const unsigned char *w, int cols, const short *x0, const short *x1,
                     int *o0, int *o1)
{
    *o0 = dot4_c(w, cols, x0);
    *o1 = dot4_c(w, cols, x1);
}

/* MMX when the CPU has it, else plain C with the same results */
#if LITTLE_X86
#define MMX_OR_C(call_mmx, call_c) do { if (little_mmx) call_mmx; else call_c; } while (0)
#else
#define MMX_OR_C(call_mmx, call_c) call_c
#endif

static void row_sums(const signed char *w, int rows, int cols, long stride,
                     const short *x, int *out)
{
    MMX_OR_C(row_sums_mmx(w, rows, cols, stride, x, out), row_sums_c(w, rows, cols, stride, x, out));
}

static void row_sums4(const unsigned char *w, int rows, int cols, const short *x, int *out)
{
    MMX_OR_C(row_sums4_mmx(w, rows, cols, x, out), row_sums4_c(w, rows, cols, x, out));
}

static __inline__ int dot8(const signed char *w, int cols, const short *x)
{
    int v;
    MMX_OR_C(v = dot8_mmx(w, cols, x), v = dot8_c(w, cols, x));
    return v;
}

static __inline__ int dot4(const unsigned char *w, int cols, const short *x)
{
    int v;
    MMX_OR_C(v = dot4_mmx(w, cols, x), v = dot4_c(w, cols, x));
    return v;
}

static __inline__ void dot4x2(const unsigned char *w, int cols, const short *x0,
                              const short *x1, int *o0, int *o1)
{
    MMX_OR_C(dot4x2_mmx(w, cols, x0, x1, o0, o1), dot4x2_c(w, cols, x0, x1, o0, o1));
}

/* after a run of dot8, dot4 and dot4x2: the FPU is needed again */
static __inline__ void mmx_end(void)
{
#if LITTLE_X86
    if (little_mmx)
        __asm__ __volatile__("emms" : : : X87);
#endif
}

/* y = table * x, with x already as integers (scale sx) */
static void apply(const Table *t, const short *x, float sx, float *y)
{
    int r, c, sum = 0;
    if (t->bits == 4) {
        row_sums4((const unsigned char *)t->w, t->rows, t->cols, x, acc);
        for (c = 0; c < t->cols; c++)   /* the weights were stored plus 8 */
            sum += x[c];
        sum *= 8;
    } else {
        row_sums(t->w, t->rows, t->cols, t->cols, x, acc);
    }
    for (r = 0; r < t->rows; r++)
        y[r] = (float)(acc[r] - sum) * sx * t->scale[r];
}

/* y = table * x */
static void matvec(const Table *t, const float *x, float *y)
{
    apply(t, xq, to_ints(x, t->cols, xq), y);
}

/* For n letters: y[i] = table * x[i], x[i] in xqv as integers with scale
   sxv[i]; y[i] is ystride floats after y[i - 1].

   The columns are taken in slices of little_slice. The n letters' parts of
   a slice are copied next to each other into xsl, where they stay in the
   level 1 cache while every row's part of the slice streams past. (Left
   where they are, vlen apart, eight letters' parts fall on too few cache
   sets and push each other out.) */
#define MAX_SLICE 512
static int little_slice = MAX_SLICE;
static short xsl[LITTLE_BATCH * MAX_SLICE] __attribute__((aligned(32)));

static void apply_many(const Table *t, int n, float *y, int ystride)
{
    int r, i, c, c0, cn, s0, s1, sum, cols = t->cols, rows = t->rows;
    const short *x;
    int *a;

    if (n == 1) {
        apply(t, xqv, sxv[0], y);
        return;
    }
    for (c0 = 0; c0 < cols; c0 += cn) {
        cn = cols - c0 < little_slice ? cols - c0 : little_slice;
        for (i = 0; i < n; i++)
            memcpy(xsl + i * cn, xqv + i * vlen + c0, cn * sizeof(short));
        if (t->bits == 4) {
            const unsigned char *w = (const unsigned char *)t->w + c0 / 2;
            for (r = 0, a = accv; r < rows; r++, w += cols / 2, a += n) {
                for (i = 0; i + 1 < n; i += 2) {
                    dot4x2(w, cn, xsl + i * cn, xsl + (i + 1) * cn, &s0, &s1);
                    a[i] = c0 ? a[i] + s0 : s0;
                    a[i + 1] = c0 ? a[i + 1] + s1 : s1;
                }
                if (i < n) {
                    s0 = dot4(w, cn, xsl + i * cn);
                    a[i] = c0 ? a[i] + s0 : s0;
                }
            }
        } else {
            const signed char *w = t->w + c0;
            for (r = 0, a = accv; r < rows; r++, w += cols, a += n)
                for (i = 0; i < n; i++) {
                    s0 = dot8(w, cn, xsl + i * cn);
                    a[i] = c0 ? a[i] + s0 : s0;
                }
        }
    }
    mmx_end();
    for (i = 0; i < n; i++) {
        x = xqv + i * vlen;
        sum = 0;
        if (t->bits == 4) {
            for (c = 0; c < cols; c++)
                sum += x[c];
            sum *= 8;
        }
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

/* keep a list of D numbers as bytes, returning the scale */
static float store(signed char *dst, const float *src)
{
    int i;
    float big = 0.0f, v, k;
    for (i = 0; i < D; i++) {
        v = src[i] < 0 ? -src[i] : src[i];
        if (v > big) big = v;
    }
    if (big < 1e-20f)
        big = 1e-20f;
    k = 127.0f / big;
    for (i = 0; i < D; i++)
        dst[i] = (signed char)nearest(src[i] * k);
    return big / 127.0f;
}

/* ---- the network -------------------------------------------------- */

/* keep the key k and value v of the letter at position p in layer l */
static void remember(int l, int p, const float *k, const float *v)
{
    int i;
    signed char *vl = vc + (long)l * CTX * D;
    ks[l * CTX + p] = store(kc + ((long)l * CTX + p) * D, k);
    vs[l * CTX + p] = store(vtmp, v);
    for (i = 0; i < D; i++)
        vl[(long)i * CTX + p] = vtmp[i];
}

/* attention in layer l for the letter at position p, whose question is
   qv: the mix of the values of positions 0 to p, into out */
static void attend(int l, int p, const float *qv, float *out)
{
    int i, j, h, n8 = (p + 8) & ~7;
    const signed char *kl = kc + (long)l * CTX * D, *vl = vc + (long)l * CTX * D;
    const float *ksl = ks + l * CTX, *vsl = vs + l * CTX;
    float s, sx, big, sum;

    for (h = 0; h < H; h++) {
        /* how well each earlier letter's key fits this question */
        sx = to_ints(qv + h * HD, HD, xq2);
        row_sums(kl + h * HD, p + 1, HD, D, xq2, acc);
        big = -1e30f;
        for (j = 0; j <= p; j++) {
            s = (float)acc[j] * sx * ksl[j] / att_div;
            bs[j] = s;
            if (s > big) big = s;
        }
        sum = 0.0f;
        for (j = 0; j <= p; j++) {
            bs[j] = safe_exp(bs[j] - big);
            sum += bs[j];
        }
        /* the mix of their values, weights rounded to 8 positions */
        for (j = 0; j <= p; j++)
            bs[j] = bs[j] * vsl[j] / sum;
        for (; j < n8; j++)
            bs[j] = 0.0f;
        sx = to_ints(bs, n8, xq2);
        row_sums(vl + (long)h * HD * CTX, HD, n8, CTX, xq2, acc);
        for (i = 0; i < HD; i++)
            out[h * HD + i] = (float)acc[i] * sx;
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
        for (i = 0; i < D; i++)
            nx[k * D + i] = e[i] * es + q[i] * ps;
    }
    for (l = 0; l < L; l++) {
        /* look back at the earlier letters */
        for (k = 0; k < n; k++) {
            norm(nx + k * D, g1[l], nh + k * D);
            sxv[k] = to_ints(nh + k * D, D, xqv + k * vlen);
        }
        apply_many(&wk[l], n, nt, D);
        apply_many(&wv[l], n, na, D);
        for (k = 0; k < n; k++)
            remember(l, p + k, nt + k * D, na + k * D);
        apply_many(&wq[l], n, nq, D);
        for (k = 0; k < n; k++) {
            attend(l, p + k, nq + k * D, na + k * D);
            sxv[k] = to_ints(na + k * D, D, xqv + k * vlen);
        }
        apply_many(&wo[l], n, nt, D);
        for (k = 0; k < n; k++) {
            x = nx + k * D;
            for (i = 0; i < D; i++)
                x[i] += nt[k * D + i];
            norm(x, g2[l], nh + k * D);
            sxv[k] = to_ints(nh + k * D, D, xqv + k * vlen);
        }

        /* think about it */
        apply_many(&f1[l], n, nm, HID);
        for (k = 0; k < n; k++) {
            x = nm + k * HID;
            for (i = 0; i < HID; i++)
                if (x[i] < 0.0f) x[i] = 0.0f;
            sxv[k] = to_ints(x, HID, xqv + k * vlen);
        }
        apply_many(&f2[l], n, nt, D);
        for (k = 0; k < n; k++)
            for (i = 0; i < D; i++)
                nx[k * D + i] += nt[k * D + i];
    }
    norm(nx + (n - 1) * D, gf, bh);
    matvec(&emb, bh, score);
}

void little_read(int tok, int p)
{
    int i, l;
    const signed char *e = emb.w + tok * D;
    const signed char *q = pos.w + p * D;
    float sx, es = emb.scale[tok], ps = pos.scale[p];

    for (i = 0; i < D; i++)
        bx[i] = e[i] * es + q[i] * ps;

    for (l = 0; l < L; l++) {
        /* look back at the earlier letters */
        norm(bx, g1[l], bh);
        sx = to_ints(bh, D, xq);
        apply(&wk[l], xq, sx, bt);
        apply(&wv[l], xq, sx, bq);
        remember(l, p, bt, bq);
        apply(&wq[l], xq, sx, bq);
        attend(l, p, bq, ba);
        matvec(&wo[l], ba, bt);
        for (i = 0; i < D; i++)
            bx[i] += bt[i];

        /* think about it */
        norm(bx, g2[l], bh);
        matvec(&f1[l], bh, bm);
        for (i = 0; i < HID; i++)
            if (bm[i] < 0.0f) bm[i] = 0.0f;
        matvec(&f2[l], bm, bt);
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

/* ---- plain text and batch modes ------------------------------------ */

static double seconds(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
}

/* Answers q into out (little_ctx + 1 bytes); returns the number of letters. */
static int answer(const char *q, char *out, int echo)
{
    int p, tok, n = 0, k, len = (int)strlen(q), toks[LITTLE_BATCH];

    for (p = 0; p <= len; p += k) {     /* the question and its end mark */
        for (k = 0; k < little_batch && p + k <= len; k++)
            toks[k] = p + k < len ? LITTLE_TOKEN((unsigned char)q[p + k]) : LITTLE_END;
        little_read_many(toks, p, k);
    }
    for (; p < little_ctx; p++) {
        tok = little_next();
        if (tok <= LITTLE_END)
            break;
        out[n++] = (char)LITTLE_LETTER(tok);
        if (echo) {
            putchar(LITTLE_LETTER(tok));
            fflush(stdout);
        }
        little_read(tok, p);
    }
    out[n] = 0;
    return n;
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
