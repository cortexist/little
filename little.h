/* little.h - the Little network, shared by the plain mode and the chat screen. */
#ifndef LITTLE_H
#define LITTLE_H

#define LITTLE_VOCAB   97     /* 0 pad, 1 end of line, 2.. the letters ' '..'~' */
#define LITTLE_END     1
#define LITTLE_MAXCTX  512    /* longest question + answer this program allows */
#define LITTLE_MAXQ    255    /* longest question, in letters                   */

/* the letter c (32..126) as a network input, and back */
#define LITTLE_TOKEN(c)  ((c) - 30)
#define LITTLE_LETTER(t) ((t) + 30)

extern int little_width, little_layers, little_heads, little_hidden, little_ctx;
extern int little_bits;               /* bits per layer weight, 4 or 8 */
extern long little_weights;
extern int creativity;          /* 0 = always the surest letter, 9 = wild */
extern int little_mmx;            /* 1 if the arithmetic uses MMX (set in main) */

/* Opens a weight file. progress (may be NULL) is told how far loading got,
   0 to 100. Returns NULL, or a message saying what is wrong. */
const char *little_load(const char *path, void (*progress)(int percent));

/* Feeds token tok at position p (0, 1, 2, ...), then little_next() picks the
   token that comes after it. */
void little_read(int tok, int p);
int  little_next(void);

/* Feeds n tokens (n at most LITTLE_BATCH) at positions p, p + 1, ..., with
   exactly the result of n little_read calls, but faster: each weight is read
   from memory once for all n. For questions, whose letters are known. */
#define LITTLE_BATCH   8
void little_read_many(const int *toks, int p, int n);
extern int little_batch;          /* letters read together, 1 to LITTLE_BATCH */

/* How long a question may be with this network's context. */
int  little_max_question(void);

/* Printable letters only, no trailing spaces, CAPS LOCK text in lower case.
   Returns the length of q. */
int  little_clean(const char *line, char *q, int max);
int  little_is_word(const char *s, const char *word);

int  tui_main(const char *model);

#endif
