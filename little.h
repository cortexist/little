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

/* Clock slots. The network writes {time}, {date}, {day}, {month}, {year},
   {daypart}, {tomorrow}, {yesterday} or {season}, and the program shows the value from
   this computer's clock instead: "2:05 PM", "November 24, 1998", "Tuesday",
   "November", "1998", "afternoon", "Wednesday", "Monday"; {season} gives
   "winter", "spring", "summer" or "autumn" by the month. The network still
   reads back the letters it wrote; only what is shown changes.
   little_show() takes the network's letters one by one and writes what to
   show now into out (at least LITTLE_SHOWMAX bytes, not 0-terminated), and
   returns how many bytes that is: 0 while a slot may still be open. At the end
   of the answer, little_show_end() gives back anything left open.
   A comma is held back until the next letter: an answer that ends on a comma
   ends on a period instead (book replies cut before "said Tom" taught it that). */
#define LITTLE_SHOWMAX 40
typedef struct { char name[12]; int n, comma; } LittleShow;  /* n = -1: no slot open */
void little_show_start(LittleShow *s);
int  little_show(LittleShow *s, int ch, char *out);
int  little_show_end(LittleShow *s, char *out);
int  little_slot(const char *name, char *out);          /* value, or -1 */

/* Earlier turns (see little.c). For each question: little_begin(its length),
   which says how many letters are to be read before the answer starts;
   little_feed() the question and its end mark; little_take() each letter the
   network writes, while little_room(); then little_end(1), or little_end(0)
   when stopped before the question was read. little_tidy(n) reads up to n
   letters of turns waiting to be read again, and returns how many still wait;
   little_forget() starts a new conversation. */
int  little_memory(void);
void little_forget(void);
int  little_begin(int len);
void little_feed(const int *toks, int n);
int  little_room(void);
void little_take(int tok);
void little_end(int finished);
int  little_pending(void);
int  little_tidy(int most);

int  tui_main(const char *model);

#endif
