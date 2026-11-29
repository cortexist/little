/* little.h - the Little network, shared by the plain mode and the chat screen. */
#ifndef LITTLE_H
#define LITTLE_H

#define LITTLE_VOCAB   148    /* most tokens a network may have: 0 pad, 1 end of line, 2.. letters */
#define LITTLE_END     1
#define LITTLE_MAXCTX  512    /* longest question + answer this program allows */
#define LITTLE_MAXQ    255    /* longest question, in letters                   */

/* Inside the program a letter is one byte: ' '..'~', an accented letter or
   sign as its Latin-1 byte (the 41 that the PC's text screen also has, like
   e acute, u umlaut, the pound sign), or 0x90..0x99 for a run of letters of
   another alphabet (0x90 Han, 0x91 kana, 0x92 Hangul, 0x93 Cyrillic, 0x94
   Greek, 0x95 Arabic, 0x96 Hebrew, 0x97 Thai, 0x98 Devanagari, 0x99 others).
   A network from before v10 has 97 tokens, ASCII only: it gets accented
   letters without the accent and other alphabets as '?'. */
extern int little_vocab;              /* this network's tokens, 97 or 148 */
int  little_token(int c);             /* an inside letter as a network input */
int  little_letter(int tok);          /* and back */

/* UTF-8: the code point at s[*i] (a byte that does not start a UTF-8 letter
   is a Latin-1 letter), moving *i on; a code point as 1 to 4 bytes; inside
   letters as UTF-8 (out has room for 2n bytes), returning the bytes written. */
long little_decode(const char *s, int n, int *i);
int  little_byte(long cp, int cp437);   /* cp on a screen of 8-bit letters: CP437 or ASCII, else '?' */
int  little_encode(long cp, char *out);
int  little_utf8(const char *in, int n, char *out);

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

/* Typed text (UTF-8, or Latin-1) as inside letters: accents the network
   does not know are taken off, curly quotes and dashes made plain, a run of
   another alphabet's letters becomes its one sign, anything else (control
   letters, emoji) is left out. No trailing spaces, CAPS LOCK text in lower
   case. At most max letters; returns the length of q. */
int  little_clean(const char *line, char *q, int max);
int  little_is_word(const char *s, const char *word);

/* Clock slots. The network writes {time}, {date}, {day}, {month}, {year},
   {daypart}, {tomorrow}, {yesterday} or {season}, and the program shows the value from
   this computer's clock instead: "2:05 PM", "November 24, 1998", "Tuesday",
   "November", "1998", "afternoon", "Wednesday", "Monday"; {season} gives
   "winter", "spring", "summer" or "autumn" by the month. {birthday} is the
   date the training finished, from the weight file, and {age} the time since:
   "29 seconds", "5 minutes", "20 hours and 40 minutes", "5 days". {name} and
   {yourname} are the person's name, below. The network still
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

/* The person's name. little_hear() reads each question before it is
   answered and keeps a name it is sure of ("Hi! I'm Bob."): a very common
   first name right after "my name is", "I'm", "call me" ..., with nothing but
   punctuation after it. {name} is that name, or "friend"; {yourname} says it
   ("Your name is Bob.") or that Little does not know it yet. little_forget()
   forgets it. */
void little_hear(const char *q);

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
