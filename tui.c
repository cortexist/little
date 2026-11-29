/* tui.c - Little's chat screen, for the Linux console and ANSI terminals.

   The screen is drawn into a grid and only changed cells are sent, which
   keeps it quick on an old framebuffer console and over SSH. */

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <termios.h>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <sys/time.h>
#include <linux/kd.h>

#include "little.h"

#define MAXMSG   128
#define MAXHIST  16
#define MAXWRAP  40
#define MINCOLS  40
#define MINROWS  12
#define MAXCOLS  400
#define MAXROWS  150
#define MAXWIDTH 92
#define INPUTMAX (4 * LITTLE_MAXQ)                      /* bytes of UTF-8 typed */
#define MSGTEXT  (INPUTMAX + 2 * LITTLE_MAXCTX + 1)      /* bytes of a shown message */
#define TAIL     (-1L)                                  /* the right half of a wide letter */

/* ---- colours: the warm dark palette ------------------------------- */

typedef struct { unsigned char r, g, b, lin, x256, ansi; } Token;

enum { T_PAGE, T_RAISED, T_LINE, T_FAINT, T_MUTED, T_INK2, T_INK,
       T_ACCENT, T_MATCHA, T_WARN, T_BAD, T_STAT, T_TAN, T_COUNT };

static const Token tokens[T_COUNT] = {
    { 0x12, 0x11, 0x10,  0, 233,  0 },
    { 0x3a, 0x3a, 0x3a,  5, 237,  8 },
    { 0x2c, 0x2c, 0x2a,  6, 236,  8 },
    { 0x5d, 0x5c, 0x57,  8, 241,  8 },
    { 0x89, 0x87, 0x81,  9, 245,  7 },
    { 0xc3, 0xc2, 0xb7,  7, 251,  7 },
    { 0xf0, 0xef, 0xec, 15, 255, 15 },
    { 0x39, 0x87, 0xe5,  4,  68, 12 },
    { 0x8e, 0xde, 0x2b,  2, 112, 10 },
    { 0xfa, 0xb2, 0x19,  3, 214, 11 },
    { 0xf0, 0x62, 0x5a,  1, 203,  9 },
    { 0x74, 0x72, 0x6d,  8, 243,  8 },      /* dim grey: letter count and speed */
    { 0xf9, 0xe2, 0xaf, 11, 223,  3 }
};

enum { R_PAGE, R_TEXT, R_MUTED, R_FAINT, R_LINE, R_ACCENT, R_MATCHA, R_WARN,
       R_BAD, R_BUBBLE, R_TITLE, R_MMX, R_STATS, R_INPUT_ACCENT, R_COUNT };

static const unsigned char roles[R_COUNT][2] = {
    { T_INK2, T_PAGE }, { T_INK, T_PAGE }, { T_MUTED, T_PAGE }, { T_FAINT, T_PAGE },
    { T_LINE, T_PAGE }, { T_ACCENT, T_PAGE }, { T_MATCHA, T_PAGE }, { T_WARN, T_PAGE },
    { T_BAD, T_PAGE }, { T_TAN, T_RAISED },
    { T_INK, T_PAGE },
    { T_WARN, T_PAGE },         /* "MMX" in the title, golden yellow */
    { T_STAT, T_PAGE },         /* letter count and speed under an answer: dim */
    { T_TAN, T_PAGE }
};

enum { C_16, C_256, C_TRUE, C_LINUX, C_FBTERM };
enum { GM_ASCII, GM_CP437, GM_UTF8 };

static int color_mode, glyph_mode;

/* ---- line and symbol characters ----------------------------------- */

enum { G_H = 128, G_V, G_TL, G_TR, G_BL, G_BR, G_DOT, G_BULLET, G_PROMPT,
       G_UP, G_DOWN, G_BLOCK, G_SP0, G_SP1, G_SP2, G_SP3, G_END };

static const struct { const char *utf8; unsigned char cp437; char ascii; }
glyphs[G_END - G_H] = {
    { "\xe2\x94\x80", 0xC4, '-' }, { "\xe2\x94\x82", 0xB3, '|' },
    { "\xe2\x95\xad", 0xDA, '+' }, { "\xe2\x95\xae", 0xBF, '+' },
    { "\xe2\x95\xb0", 0xC0, '+' }, { "\xe2\x95\xaf", 0xD9, '+' },
    { "\xc2\xb7",     0xFA, '.' }, { "\xe2\x97\x8f", 0xFE, '*' },
    { "\xe2\x80\xba", 0xAF, '>' }, { "\xe2\x86\x91", 0x18, '^' },
    { "\xe2\x86\x93", 0x19, 'v' }, { "\xe2\x96\x8c", 0xDD, '_' },
    { "\xe2\xa0\x8b", '|',  '|' }, { "\xe2\xa0\x99", '/',  '/' },
    { "\xe2\xa0\xb8", '-',  '-' }, { "\xe2\xa0\xb4", '\\', '\\' }
};

/* ---- the chat ----------------------------------------------------- */

typedef struct {
    char role;                  /* u you, a Little, s a note */
    short len;
    char text[MSGTEXT];         /* UTF-8, as it is shown */
    char stats[48];
} Msg;

static Msg msgs[MAXMSG];
static int msg_first, msg_count;

static char input[INPUTMAX + 1];        /* UTF-8; input_len, input_pos in bytes, input_view a column */
static int input_len, input_pos, input_view, input_letters, maxq;
static char history[MAXHIST][INPUTMAX + 1];
static int hist_count, hist_at = -1;
static char hist_draft[INPUTMAX + 1];

static int chat_scroll, want_quit, loading, load_pct = 0;
static int gen_state, gen_i, gen_n;     /* 0 idle, 1 reading, 2 writing */
static Msg *live;
static char size_label[48];

/* ---- the terminal ------------------------------------------------- */

typedef struct { long ch; unsigned char role; } Cell;     /* ch: a code point, a G_ line letter, or TAIL */

static Cell *want, *shown;
static int cols, rows;
static int term_r, term_c, term_role, term_cursor;
static int cur_x, cur_y, cur_show;
static int active;
static volatile sig_atomic_t resized;
static struct termios saved_tty;
static unsigned long last_frame;

static char obuf[8192];
static int olen;

static unsigned long now_ms(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (unsigned long)tv.tv_sec * 1000UL + tv.tv_usec / 1000;
}

static void out_flush(void)
{
    int done = 0, n;
    while (done < olen) {
        n = write(1, obuf + done, olen - done);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            break;
        done += n;
    }
    olen = 0;
}

static void out(const char *s)
{
    int n = (int)strlen(s);
    if (olen + n > (int)sizeof(obuf))
        out_flush();
    memcpy(obuf + olen, s, n);
    olen += n;
}

static void out_n(const char *s, int n)
{
    if (olen + n > (int)sizeof(obuf))
        out_flush();
    memcpy(obuf + olen, s, n);
    olen += n;
}

static void out_ch(int c)
{
    if (olen + 1 > (int)sizeof(obuf))
        out_flush();
    obuf[olen++] = (char)c;
}

static void set_role(int role)
{
    const Token *f, *b;
    char s[64];
    int fg, bg, bold = role == R_TITLE || role == R_MMX;

    if (role == term_role)
        return;
    term_role = role;
    f = &tokens[roles[role][0]];
    b = &tokens[roles[role][1]];
    switch (color_mode) {
    case C_TRUE:
        sprintf(s, "\033[0;%s38;2;%d;%d;%d;48;2;%d;%d;%dm", bold ? "1;" : "",
                f->r, f->g, f->b, b->r, b->g, b->b);
        break;
    case C_256:
        sprintf(s, "\033[0;%s38;5;%d;48;5;%dm", bold ? "1;" : "", f->x256, b->x256);
        break;
    case C_LINUX:
        sprintf(s, "\033[0;%s3%d;4%dm", f->lin >= 8 ? "1;" : "", f->lin & 7, b->lin);
        break;
    default:
        fg = f->ansi < 8 ? 30 + f->ansi : 82 + f->ansi;
        if (color_mode == C_FBTERM && b != &tokens[T_PAGE]) {
            /* FbTerm uses a private escape sequence for indexed backgrounds. */
            sprintf(s, "\033[0;%s%dm\033[2;%d}", bold ? "1;" : "", fg, b->x256);
            break;
        }
        bg = b->ansi < 8 ? 40 + b->ansi : 92 + b->ansi;
        /* The terminal's default background can differ from ANSI color 0. */
        if (b == &tokens[T_PAGE])
            bg = 49;
        sprintf(s, "\033[0;%s%d;%dm", bold ? "1;" : "", fg, bg);
    }
    out(s);
}

static void move_to(int r, int c)
{
    char s[32];
    if (r == term_r && c == term_c)
        return;
    sprintf(s, "\033[%d;%dH", r + 1, c + 1);
    out(s);
    term_r = r;
    term_c = c;
}

static void emit(long ch)
{
    char u[4];

    if (ch < G_H)
        out_ch((int)ch);
    else if (ch < G_END && glyph_mode == GM_UTF8)
        out(glyphs[ch - G_H].utf8);
    else if (ch < G_END && glyph_mode == GM_CP437)
        out_ch(glyphs[ch - G_H].cp437);
    else if (ch < G_END)
        out_ch(glyphs[ch - G_H].ascii);
    else if (glyph_mode == GM_UTF8)
        out_n(u, little_encode(ch, u));
    else
        out_ch(little_byte(ch, glyph_mode == GM_CP437));
}

/* Columns a letter takes: 2 for the wide East Asian ones, where the
   terminal shows them (a UTF-8 terminal with such a font, like fbterm), 0 for
   marks that sit on the letter before, which are not shown. */
static int width(long cp)
{
    if (cp < 0x300)
        return 1;
    if (cp < 0x370 || (cp >= 0x200B && cp <= 0x200F) || (cp >= 0x20D0 && cp < 0x2100) ||
        (cp >= 0xFE00 && cp < 0xFE10) || (cp >= 0xFE20 && cp < 0xFE30))
        return 0;
    if (glyph_mode != GM_UTF8)
        return 1;
    if ((cp >= 0x1100 && cp < 0x1160) || (cp >= 0x2E80 && cp < 0xA4D0 && cp != 0x303F) ||
        (cp >= 0xAC00 && cp < 0xD7A4) || (cp >= 0xF900 && cp < 0xFB00) ||
        (cp >= 0xFE30 && cp < 0xFE50) || (cp >= 0xFF00 && cp < 0xFF61) ||
        (cp >= 0xFFE0 && cp < 0xFFE7) || (cp >= 0x1F300 && cp < 0x1FB00) ||
        (cp >= 0x20000 && cp < 0x3FFFE))
        return 2;
    return 1;
}

static void ui_restore(void)
{
    if (!active)
        return;
    active = 0;
    olen = 0;
    out("\033[0m\033[?7h\033[?1006l\033[?1000l");
    if (glyph_mode == GM_CP437)
        out("\033[10m");
    if (color_mode == C_LINUX)
        out("\033]R");
    out("\033[2J\033[H\033[?1049l\033[?25h");
    out_flush();
    tcsetattr(0, TCSAFLUSH, &saved_tty);
}

static void on_signal(int sig)
{
    ui_restore();
    signal(sig, SIG_DFL);
    raise(sig);
}

static void on_winch(int sig)
{
    (void)sig;
    resized = 1;
}

static void set_size(void)
{
    struct winsize ws;
    int n, i;

    cols = 80;
    rows = 24;
    if (ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        cols = ws.ws_col > MAXCOLS ? MAXCOLS : ws.ws_col;
        rows = ws.ws_row > MAXROWS ? MAXROWS : ws.ws_row;
    }
    n = cols * rows;
    free(want);
    free(shown);
    want = (Cell *)malloc(n * sizeof(Cell));
    shown = (Cell *)malloc(n * sizeof(Cell));
    if (want == NULL || shown == NULL) {
        ui_restore();
        fprintf(stderr, "little: not enough memory for the screen\n");
        exit(1);
    }
    for (i = 0; i < n; i++) {
        shown[i].ch = -2;               /* repaint everything */
        shown[i].role = 255;
    }
    term_r = term_c = -1;
}

/* ---- finding out what the terminal can do --------------------------- */

static int pushed = -1;                 /* a byte read too early, see utf8_key */

static int in_byte(int ms)
{
    fd_set f;
    struct timeval tv;
    unsigned char b;
    int n;

    if (pushed >= 0) {
        n = pushed;
        pushed = -1;
        return n;
    }
    FD_ZERO(&f);
    FD_SET(0, &f);
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000L;
    n = select(1, &f, NULL, NULL, ms < 0 ? NULL : &tv);
    if (n <= 0)
        return -1;
    do
        n = read(0, &b, 1);
    while (n < 0 && errno == EINTR);
    return n == 1 ? b : -2;
}

/* Print one two-byte UTF-8 letter and ask where the cursor went. */
static int probe_utf8(void)
{
    int c, col = 0, state = 0;
    unsigned long end;

    out("\r\xc3\xa9\033[6n");           /* after what ui_init queued: never drop that */
    out_flush();
    end = now_ms() + 250;
    while (now_ms() < end) {
        c = in_byte(40);
        if (c < 0)
            continue;
        if (state == 0 && c == 27) state = 1;
        else if (state == 1 && c == '[') state = 2;
        else if (state == 2 && c == ';') state = 3;
        else if (state == 3 && c >= '0' && c <= '9') col = col * 10 + c - '0';
        else if (state == 3 && c == 'R') return col;
        else if (state != 2) state = 0;
    }
    return 0;
}

static void detect_colors(int console)
{
    const char *t = getenv("TERM"), *ct = getenv("COLORTERM");

    if (console)
        color_mode = C_LINUX;
    else if (t && (!strcmp(t, "linux") || !strcmp(t, "fbterm")))
        color_mode = C_FBTERM;
    else if ((ct && (strstr(ct, "truecolor") || strstr(ct, "24bit"))) ||
             (t && (strstr(t, "ghostty") || strstr(t, "kitty") || strstr(t, "foot") ||
                    strstr(t, "alacritty") || strstr(t, "wezterm"))))
        color_mode = C_TRUE;
    else if (t && strstr(t, "256"))
        color_mode = C_256;
    else
        color_mode = C_16;
}

/* The screen modes Little needs on the alternate screen: no line wrap, no
   cursor, and the mouse wheel reported to Little, so that the wheel scrolls
   the chat and the terminal never scrolls its own view; holding Shift still
   selects text with the mouse. Asked for again on every full repaint, in
   case something reset the terminal. */
static void screen_modes(void)
{
    out("\033[?7l\033[?25l");
    if (color_mode != C_LINUX)
        out("\033[?1000h\033[?1006h");
    term_cursor = 0;
}

static void ui_init(void)
{
    static const int sigs[] = { SIGHUP, SIGINT, SIGQUIT, SIGILL, SIGABRT,
                                SIGBUS, SIGFPE, SIGSEGV, SIGTERM, 0 };
    struct termios t;
    char kb, s[16];
    int i, col, console = ioctl(1, KDGKBTYPE, &kb) == 0;

    tcgetattr(0, &saved_tty);
    t = saved_tty;
    t.c_lflag &= ~(ICANON | ECHO | ISIG | IEXTEN);
    t.c_iflag &= ~(ICRNL | INLCR | IGNCR | IXON);
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    tcsetattr(0, TCSADRAIN, &t);

    for (i = 0; sigs[i]; i++)
        signal(sigs[i], on_signal);
    signal(SIGWINCH, on_winch);
    atexit(ui_restore);
    active = 1;

    out("\033[?1049h\033[H");
    col = probe_utf8();
    detect_colors(console);
    if (col == 2)
        glyph_mode = GM_UTF8;
    else if (console)
        glyph_mode = GM_CP437;
    else
        glyph_mode = GM_ASCII;

    if (glyph_mode == GM_CP437)
        out("\033[11m");
    if (color_mode == C_LINUX)
        for (i = 0; i < T_COUNT; i++) {
            sprintf(s, "\033]P%X%02X%02X%02X", tokens[i].lin,
                    tokens[i].r, tokens[i].g, tokens[i].b);
            out(s);
        }
    term_role = -1;
    set_role(R_PAGE);
    screen_modes();
    out("\033[2J");
    set_size();
}

/* ---- drawing ------------------------------------------------------ */

static void put(int x, int y, long ch, int role)
{
    Cell *c;
    int w = width(ch);

    if (x < 0 || y < 0 || x >= cols || y >= rows || w == 0)
        return;
    if (w == 2 && x + 1 >= cols)
        ch = ' ', w = 1;
    c = &want[y * cols + x];
    c->ch = ch;
    c->role = (unsigned char)role;
    if (w == 2) {
        c[1].ch = TAIL;
        c[1].role = (unsigned char)role;
    }
}

/* UTF-8 text s[0..n) from column x; returns the column after it */
static int put_text(int x, int y, const char *s, int n, int role)
{
    int i = 0;
    long cp;

    while (i < n) {
        cp = little_decode(s, n, &i);
        if (cp < 32)
            continue;
        put(x, y, cp, role);
        x += width(cp);
    }
    return x;
}

/* the columns of UTF-8 text s[a..b) */
static int text_width(const char *s, int a, int b)
{
    int w = 0;
    long cp;

    while (a < b) {
        cp = little_decode(s, b, &a);
        w += cp < 32 ? 0 : width(cp);
    }
    return w;
}

static int text_at(int x, int y, const char *s, int role)
{
    for (; *s; s++, x++)
        put(x, y, *s == '|' ? G_DOT : (unsigned char)*s, role);
    return x;
}

static void center_text(int left, int w, int y, const char *s, int role)
{
    text_at(left + (w - (int)strlen(s)) / 2, y, s, role);
}

/* Break UTF-8 text into lines at most w columns wide, at spaces where
   possible; st and ln are each line's first byte and its length in bytes. */
static int wrap(const char *s, int n, int w, short *st, short *ln)
{
    int i = 0, count = 0, end, j, col, at;
    long cp;

    while (i < n && count < MAXWRAP) {
        end = i;
        col = 0;
        while (end < n && s[end] != '\n') {
            at = end;
            cp = little_decode(s, n, &at);
            if (col + width(cp) > w)
                break;
            col += width(cp);
            end = at;
        }
        if (end < n && s[end] != '\n' && s[end] != ' ') {
            j = end;
            while (j > i && s[j] != ' ')
                j--;
            if (j > i)
                end = j;
        }
        if (end == i && end < n && s[end] != '\n')
            little_decode(s, n, &end);  /* a letter wider than the line */
        st[count] = (short)i;
        ln[count] = (short)(end - i);
        count++;
        i = end;
        if (i < n && (s[i] == ' ' || s[i] == '\n'))
            i++;
    }
    return count;
}

static int bubble_width(int w)
{
    int b = w * 3 / 4;
    return (b < 20 ? 20 : b) - 2;
}

static int msg_height(const Msg *m, int w)
{
    short st[MAXWRAP], ln[MAXWRAP];
    int n;

    if (m->role == 'u')
        return wrap(m->text, m->len, bubble_width(w), st, ln);
    n = wrap(m->text, m->len, w - 2, st, ln);
    if (n == 0)
        n = 1;
    return n + (m->stats[0] ? 1 : 0);
}

static void draw_msg(const Msg *m, int top, int left, int w, int clip_t, int clip_b)
{
    short st[MAXWRAP], ln[MAXWRAP];
    char s[40];
    int n, i, j, y, x, big = 0;

    if (m->role == 'u') {
        n = wrap(m->text, m->len, bubble_width(w), st, ln);
        for (i = 0; i < n; i++)
            if (text_width(m->text, st[i], st[i] + ln[i]) > big)
                big = text_width(m->text, st[i], st[i] + ln[i]);
        x = left + w - big - 2;
        for (i = 0; i < n; i++) {
            y = top + i;
            if (y < clip_t || y > clip_b)
                continue;
            for (j = 0; j < big + 2; j++)
                put(x + j, y, ' ', R_BUBBLE);
            put_text(x + 1, y, m->text + st[i], ln[i], R_BUBBLE);
        }
        return;
    }

    n = wrap(m->text, m->len, w - 2, st, ln);
    if (m->role == 'a' && top >= clip_t && top <= clip_b)
        put(left, top, G_BULLET, R_MATCHA);
    for (i = 0; i < n; i++) {
        y = top + i;
        if (y < clip_t || y > clip_b)
            continue;
        put_text(left + 2, y, m->text + st[i], ln[i], m->role == 'a' ? R_TEXT : R_MUTED);
    }
    if (m == live && gen_state) {
        if (n == 0) {
            if (top >= clip_t && top <= clip_b) {
                put(left + 2, top, G_SP0 + (int)((now_ms() / 120) & 3), R_ACCENT);
                sprintf(s, "reading %d/%d", gen_i, gen_n);
                text_at(left + 4, top, s, R_MUTED);
            }
        } else {
            y = top + n - 1;
            if (y >= clip_t && y <= clip_b)
                put(left + 2 + text_width(m->text, st[n - 1], st[n - 1] + ln[n - 1]), y,
                    G_BLOCK, R_ACCENT);
        }
    }
    if (m->stats[0]) {
        y = top + (n ? n : 1);
        if (y >= clip_t && y <= clip_b)
            text_at(left + 2, y, m->stats, R_STATS);
    }
}

static const Msg *msg_at(int i)
{
    return &msgs[(msg_first + i) % MAXMSG];
}

static void draw_empty(int left, int w, int t, int b)
{
    static const char *tries[] = { "what is the capital of peru",
                                   "how many legs does a spider have",
                                   "what is 7 times 8" };
    int h = b - t + 1, y, i;

    if (h >= 8) {
        y = t + (h - 7) / 2;
        center_text(left, w, y, "Little", R_TITLE);
        center_text(left, w, y + 1, "A small neural network on your computer.", R_MUTED);
        center_text(left, w, y + 3, "try asking", R_FAINT);
        for (i = 0; i < 3; i++)
            center_text(left, w, y + 4 + i, tries[i], R_PAGE);
    } else {
        center_text(left, w, t + h / 2, "Ask Little something.", R_MUTED);
    }
}

static void draw_chat(int left, int w, int t, int b)
{
    int view = b - t + 1, total = 0, i, h, bottom, most;

    if (msg_count == 0) {
        draw_empty(left, w, t, b);
        return;
    }
    if (chat_scroll > 0) {
        for (i = 0; i < msg_count; i++)
            total += msg_height(msg_at(i), w) + 1;
        total--;
        most = total > view ? total - view : 0;
        if (chat_scroll > most)
            chat_scroll = most;
    }
    bottom = b + chat_scroll;
    for (i = msg_count - 1; i >= 0 && bottom >= t; i--) {
        h = msg_height(msg_at(i), w);
        if (bottom - h + 1 <= b)
            draw_msg(msg_at(i), bottom - h + 1, left, w, t, b);
        bottom -= h + 1;
    }
    if (chat_scroll > 0) {
        i = left + (w - 16) / 2;
        put(i, b, G_DOWN, R_ACCENT);
        text_at(i + 2, b, "PgDn for newer", R_ACCENT);
    }
}

static void draw_header(int left, int w)
{
    char s[32];
    int x, at = left + 8;

    text_at(left, 0, "Little", R_TITLE);
    if (little_mmx) {
        text_at(left + 7, 0, "MMX", R_MMX);
        at = left + 12;
    }
    sprintf(s, "creativity %d", creativity);
    if (size_label[0] && (loading || at + (int)strlen(size_label) + 2 + (int)strlen(s) <= left + w))
        text_at(at, 0, size_label, R_MUTED);
    if (!loading) {
        x = left + w - (int)strlen(s);
        text_at(x, 0, s, R_MUTED);
    }
    for (x = 0; x < w; x++)
        put(left + x, 1, G_H, R_LINE);
}

static void draw_input(int left, int w, int y)
{
    char s[16];
    int border = gen_state ? R_FAINT : R_INPUT_ACCENT;
    int x, tw, i, at, col, pc, right = 0;
    long cp = 0;

    put(left, y, G_TL, border);
    put(left + w - 1, y, G_TR, border);
    put(left, y + 2, G_BL, border);
    put(left + w - 1, y + 2, G_BR, border);
    for (x = 1; x < w - 1; x++) {
        put(left + x, y, G_H, border);
        put(left + x, y + 2, G_H, border);
    }
    put(left, y + 1, G_V, border);
    put(left + w - 1, y + 1, G_V, border);
    put(left + 2, y + 1, G_PROMPT, border);

    s[0] = 0;
    if (gen_state)
        strcpy(s, "Esc stop");
    else if (input_letters >= maxq - 16)
        sprintf(s, "%d/%d", input_letters, maxq);
    if (s[0]) {
        right = (int)strlen(s) + 1;
        text_at(left + w - 1 - right, y + 1, s,
                gen_state ? R_MUTED : (input_letters >= maxq ? R_WARN : R_MUTED));
    }

    tw = w - 6 - right;
    pc = text_width(input, 0, input_pos);       /* the cursor's column in the text */
    if (pc < input_view)
        input_view = pc;
    if (pc > input_view + tw - 1)
        input_view = pc - tw + 1;
    if (input_len == 0)
        text_at(left + 4, y + 1, gen_state ? "Little is answering" : "Message Little", R_FAINT);
    for (i = 0, col = 0; i < input_len; i = at, col += width(cp)) {
        at = i;
        cp = little_decode(input, input_len, &at);
        if (col >= input_view && col + width(cp) <= input_view + tw)
            put(left + 4 + col - input_view, y + 1, cp, R_TEXT);
    }

    cur_show = !gen_state;
    cur_x = left + 4 + pc - input_view;
    cur_y = y + 1;
}

static void draw_footer(int left, int w, int y)
{
    static const struct { const char *key, *label; } hints[] = {
        { "Enter", "send" }, { "\x01", "history" }, { "PgUp", "scroll" },
        { "/help", "commands" }, { "Ctrl-C", "quit" }
    };
    int i, x = left, n;

    for (i = 0; i < 5; i++) {
        n = (hints[i].key[0] == 1 ? 1 : (int)strlen(hints[i].key)) +
            (int)strlen(hints[i].label) + 3;
        if (x + n - 2 > left + w)
            break;
        if (hints[i].key[0] == 1)
            put(x, y, G_UP, R_PAGE), x++;
        else
            x = text_at(x, y, hints[i].key, R_PAGE);
        x = text_at(x + 1, y, hints[i].label, R_MUTED) + 2;
    }
}

static void draw_loading(int left, int w)
{
    int y = rows / 2 - 1, bw = w < 44 ? w - 4 : 40, x = left + (w - bw) / 2, i;
    char s[16];

    center_text(left, w, y, "Loading the network", R_PAGE);
    for (i = 0; i < bw; i++)
        put(x + i, y + 2, G_H, i * 100 < load_pct * bw ? R_ACCENT : R_LINE);
    sprintf(s, "%d%%", load_pct);
    center_text(left, w, y + 3, s, R_MUTED);
}

static void draw(void)
{
    int i, n = cols * rows, w, left;

    for (i = 0; i < n; i++) {
        want[i].ch = ' ';
        want[i].role = R_PAGE;
    }
    cur_show = 0;
    if (cols < MINCOLS || rows < MINROWS) {
        text_at(0, 0, "Window too small", R_WARN);
        return;
    }
    w = cols - 2 > MAXWIDTH ? MAXWIDTH : cols - 2;
    left = (cols - w) / 2;
    draw_header(left, w);
    if (loading) {
        draw_loading(left, w);
        return;
    }
    draw_chat(left, w, 3, rows - 6);
    draw_input(left, w, rows - 4);
    draw_footer(left, w, rows - 1);
}

static void paint(void)
{
    int r, c;
    Cell *a, *b;

    for (r = 0; r < rows; r++) {
        a = want + r * cols;
        b = shown + r * cols;
        for (c = 0; c < cols; c++, a++, b++) {
            if (a->ch == b->ch && a->role == b->role)
                continue;
            if (a->ch == TAIL) {        /* drawn with the letter before */
                *b = *a;
                continue;
            }
            move_to(r, c);
            set_role(a->role);
            if (c + 1 < cols && b[1].ch == TAIL)
                b[1].ch = -2;           /* a wide letter goes: draw the cell after it again */
            emit(a->ch);
            *b = *a;
            if (c + 1 < cols && a[1].ch == TAIL) {
                b[1] = a[1];
                c++, a++, b++;
            }
            term_c = c + 1 < cols ? c + 1 : -1;
        }
    }
    set_role(R_PAGE);
    if (cur_show) {
        move_to(cur_y, cur_x);
        if (!term_cursor) {
            out("\033[?25h");
            term_cursor = 1;
        }
    } else if (term_cursor) {
        out("\033[?25l");
        term_cursor = 0;
    }
    out_flush();
}

/* force = 0: at most 20 frames a second, so drawing never slows the network */
static void frame(int force)
{
    unsigned long now = now_ms();

    if (resized) {
        resized = 0;
        set_size();
        screen_modes();
        term_role = -1;
        set_role(R_PAGE);
        out("\033[2J");
        force = 1;
    }
    if (!force && now - last_frame < 50)
        return;
    last_frame = now;
    draw();
    paint();
}

/* ---- keyboard ----------------------------------------------------- */

enum { K_NONE = -1, K_EOF = -2, K_UP = 0x200000, K_DOWN, K_LEFT, K_RIGHT, K_HOME,
       K_END, K_DEL, K_PGUP, K_PGDN, K_WHEEL_UP, K_WHEEL_DOWN, K_OTHER };

/* a mouse report: button 64 is the wheel turned up, 65 down; clicks are ignored */
static int mouse_key(int button)
{
    return button == 64 ? K_WHEEL_UP : button == 65 ? K_WHEEL_DOWN : K_OTHER;
}

/* the rest of a UTF-8 letter; a byte that does not go on it is read again
   next time, and c is then a Latin-1 letter (from a Latin-1 console) */
static int utf8_key(int c)
{
    char u[4];
    int n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2, k, d, i = 0;
    long cp;

    u[0] = (char)c;
    for (k = 1; k < n; k++) {
        d = in_byte(40);
        if (d < 0x80 || d > 0xBF) {
            if (d >= 0)
                pushed = d;
            return c;
        }
        u[k] = (char)d;
    }
    cp = little_decode(u, n, &i);
    return i == n ? (int)cp : c;
}

static int read_key(int ms)
{
    int c = in_byte(ms), d, n;

    if (c == -1)
        return K_NONE;
    if (c == -2)
        return K_EOF;
    if (c == 127 || c == 8)
        return 8;
    if (c == 10)
        return 13;
    if (c >= 0xC2 && c <= 0xF4)
        return utf8_key(c);
    if (c != 27)
        return c;
    d = in_byte(40);
    if (d < 0)
        return 27;
    if (d == 'O') {
        d = in_byte(40);
    } else if (d == '[') {
        d = in_byte(40);
        if (d == '[') {                 /* Linux console F1 to F5 */
            in_byte(40);
            return K_OTHER;
        }
        if (d == '<') {                 /* mouse, ESC [ < button ; x ; y M (or m) */
            n = 0;
            d = in_byte(40);
            while (d >= '0' && d <= '9') {
                n = n * 10 + d - '0';
                d = in_byte(40);
            }
            while (d == ';' || (d >= '0' && d <= '9'))
                d = in_byte(40);
            return d == 'M' ? mouse_key(n) : K_OTHER;
        }
        if (d == 'M') {                 /* mouse, older form: ESC [ M and three bytes */
            n = in_byte(40);
            in_byte(40);
            in_byte(40);
            return n >= 32 ? mouse_key(n - 32) : K_OTHER;
        }
        if (d >= '0' && d <= '9') {
            n = 0;
            while (d >= '0' && d <= '9') {
                n = n * 10 + d - '0';
                d = in_byte(40);
            }
            while (d == ';' || (d >= '0' && d <= '9'))
                d = in_byte(40);
            if (d != '~')
                return K_OTHER;
            switch (n) {
            case 1: case 7: return K_HOME;
            case 3: return K_DEL;
            case 4: case 8: return K_END;
            case 5: return K_PGUP;
            case 6: return K_PGDN;
            }
            return K_OTHER;
        }
    } else {
        return K_OTHER;
    }
    switch (d) {
    case 'A': return K_UP;
    case 'B': return K_DOWN;
    case 'C': return K_RIGHT;
    case 'D': return K_LEFT;
    case 'H': return K_HOME;
    case 'F': return K_END;
    }
    return K_OTHER;
}

/* ---- conversation -------------------------------------------------- */

static Msg *add_msg(int role, const char *text)
{
    Msg *m;

    if (msg_count < MAXMSG)
        m = &msgs[(msg_first + msg_count++) % MAXMSG];
    else {
        m = &msgs[msg_first];
        msg_first = (msg_first + 1) % MAXMSG;
    }
    m->role = (char)role;
    strncpy(m->text, text, sizeof(m->text) - 1);
    m->text[sizeof(m->text) - 1] = 0;
    m->len = (short)strlen(m->text);
    m->stats[0] = 0;
    return m;
}

/* Between letters: Esc or Ctrl-C stops the answer. */
static int stop_requested(void)
{
    int k;

    for (;;) {
        k = read_key(0);
        if (k == K_NONE)
            return 0;
        if (k == 27 || k == 3)
            return 1;
        if (k == K_EOF) {
            want_quit = 1;
            return 1;
        }
    }
}

/* adds n shown bytes to Little's answer, as far as they fit */
static void show_add(Msg *m, const char *buf, int n)
{
    if (n > (int)sizeof(m->text) - 1 - m->len)
        n = (int)sizeof(m->text) - 1 - m->len;
    if (n <= 0)
        return;
    memcpy(m->text + m->len, buf, n);
    m->len = (short)(m->len + n);
    m->text[m->len] = 0;
}

/* shown: what was typed; q: its inside letters, for the network */
static void ask(const char *shown, const char *q)
{
    Msg *m;
    int p = 0, k, w, tok, len, stopped = 0, letters = 0, toks[LITTLE_BATCH];
    unsigned long t0, first = 0, end;
    char buf[LITTLE_SHOWMAX], u8[2 * LITTLE_SHOWMAX];
    LittleShow show;

    add_msg('u', shown);
    m = add_msg('a', "");
    little_show_start(&show);
    live = m;
    chat_scroll = 0;
    gen_state = 1;
    len = (int)strlen(q);
    little_hear(q);
    gen_n = little_begin(len);         /* earlier turns still to be read, the question, its end mark */
    gen_i = 0;
    t0 = now_ms();
    frame(1);

    while (!stopped && little_tidy(little_batch) > 0) {
        gen_i = gen_n - len - 1 - little_pending();
        stopped = stop_requested();
        frame(0);
    }
    /* the question and its end mark, several letters at a time */
    for (p = 0; p <= len && !stopped; p += k) {
        for (k = 0; k < little_batch && p + k <= len; k++)
            toks[k] = p + k < len ? little_token((unsigned char)q[p + k]) : LITTLE_END;
        little_feed(toks, k);
        gen_i = gen_n - len - 1 + p + k;
        stopped = stop_requested();
        frame(0);
    }
    if (stopped && p <= len) {
        little_end(0);                  /* the question was not read: as if never asked */
    } else {
        gen_state = 2;
        while (little_room()) {
            tok = little_next();
            if (tok <= LITTLE_END)
                break;
            if (letters == 0)
                first = now_ms();
            letters++;
            /* the clock slots ({time}, {date} ...) are shown filled in */
            w = little_show(&show, little_letter(tok), buf);
            show_add(m, u8, little_utf8(buf, w, u8));
            if (w > 0)
                frame(0);
            little_take(tok);
            if (stop_requested()) {
                stopped = 1;
                break;
            }
        }
        little_end(1);
    }
    w = little_show_end(&show, buf);
    show_add(m, u8, little_utf8(buf, w, u8));
    end = now_ms();
    if (letters > 1 && end > first)
        sprintf(m->stats, "%s%d letters | %.1f/s | first in %.1f s", stopped ? "stopped | " : "",
                letters, (letters - 1) * 1000.0 / (end - first), (first - t0) / 1000.0);
    else if (stopped)
        strcpy(m->stats, "stopped");
    gen_state = 0;
    live = NULL;
    frame(1);
}

/* how many letters the network would get from the input */
static void count_input(void)
{
    char q[LITTLE_MAXQ + 2];

    input[input_len] = 0;
    input_letters = little_clean(input, q, LITTLE_MAXQ + 1);
}

static void set_input(const char *s)
{
    strcpy(input, s);
    input_len = input_pos = (int)strlen(s);
    input_view = 0;
    count_input();
}

/* the input byte where the letter before (dir -1) or after (1) position i starts */
static int input_step(int i, int dir)
{
    do
        i += dir;
    while (i > 0 && i < input_len && (input[i] & 0xC0) == 0x80);
    return i;
}

static void insert_key(long cp)
{
    char u[4];
    int n = little_encode(cp, u);

    if (input_len + n > INPUTMAX)
        return;
    memmove(input + input_pos + n, input + input_pos, input_len - input_pos);
    memcpy(input + input_pos, u, n);
    input_len += n;
    input_pos += n;
    count_input();
    if (input_letters > maxq) {         /* too long for the network: take it back */
        input_pos -= n;
        memmove(input + input_pos, input + input_pos + n, input_len - input_pos - n);
        input_len -= n;
        count_input();
    }
}

static void remember(const char *q)
{
    if (hist_count && strcmp(history[hist_count - 1], q) == 0)
        return;
    if (hist_count == MAXHIST) {
        memmove(history[0], history[1], (MAXHIST - 1) * sizeof(history[0]));
        hist_count--;
    }
    strcpy(history[hist_count++], q);
}

static void command(const char *q)
{
    const char *arg = strchr(q, ' ');
    int n = arg ? (int)(arg - q) : (int)strlen(q);

    if ((n == 2 && strncmp(q, "/q", 2) == 0) || (n == 5 && strncmp(q, "/quit", 5) == 0) ||
        (n == 5 && strncmp(q, "/exit", 5) == 0)) {
        want_quit = 1;
    } else if (n == 6 && strncmp(q, "/clear", 6) == 0) {
        msg_count = msg_first = chat_scroll = 0;
        little_forget();                /* a new chat: Little forgets the turns before */
    } else if ((n == 2 && strncmp(q, "/c", 2) == 0) ||
               (n == 11 && strncmp(q, "/creativity", 11) == 0)) {
        while (arg && *arg == ' ')
            arg++;
        if (arg && arg[0] >= '0' && arg[0] <= '9' && arg[1] == 0)
            creativity = arg[0] - '0';
        else
            add_msg('s', "Creativity is a number from 0 (surest) to 9 (wild), like /creativity 3.");
    } else if (n == 5 && strncmp(q, "/help", 5) == 0) {
        add_msg('s', "/clear  new chat, and Little forgets the turns before\n/creativity 0-9  0 is surest, 9 is wild\n/quit  leave\n"
                     "Esc stops an answer. PgUp, PgDn and the mouse wheel scroll. Up and Down recall "
                     "questions. Hold Shift to select text with the mouse.");
    } else {
        add_msg('s', "Unknown command. Try /help.");
    }
}

static void submit(void)
{
    char q[LITTLE_MAXQ + 1], shown[INPUTMAX + 1];
    int n = input_len;

    input[input_len] = 0;
    if (little_clean(input, q, maxq) == 0)
        return;
    while (n > 0 && input[n - 1] == ' ')
        n--;
    memcpy(shown, input, n);
    shown[n] = 0;
    hist_at = -1;
    set_input("");
    chat_scroll = 0;
    if (q[0] == '/') {
        command(q);
        return;
    }
    if (little_is_word(q, "quit") || little_is_word(q, "exit")) {
        want_quit = 1;
        return;
    }
    remember(shown);
    ask(shown, q);
}

static void recall(int dir)
{
    if (hist_count == 0)
        return;
    if (dir < 0) {
        if (hist_at < 0) {
            input[input_len] = 0;
            strcpy(hist_draft, input);
            hist_at = hist_count - 1;
        } else if (hist_at > 0) {
            hist_at--;
        } else {
            return;
        }
        set_input(history[hist_at]);
    } else if (hist_at >= 0) {
        if (++hist_at >= hist_count) {
            hist_at = -1;
            set_input(hist_draft);
        } else {
            set_input(history[hist_at]);
        }
    }
}

static void delete_range(int from, int to)
{
    memmove(input + from, input + to, input_len - to);
    input_len -= to - from;
    input[input_len] = 0;
    input_pos = from;
    count_input();
}

static void handle_key(int k)
{
    int page = rows > 12 ? rows - 10 : 2, i;

    switch (k) {
    case 3:  want_quit = 1; break;
    case 4:
        if (input_len == 0) want_quit = 1;
        else if (input_pos < input_len) delete_range(input_pos, input_step(input_pos, 1));
        break;
    case K_EOF: want_quit = 1; break;
    case 13: submit(); break;
    case 12: resized = 1; break;
    case 8:
        if (input_pos > 0) delete_range(input_step(input_pos, -1), input_pos);
        break;
    case K_DEL:
        if (input_pos < input_len) delete_range(input_pos, input_step(input_pos, 1));
        break;
    case K_LEFT:  if (input_pos > 0) input_pos = input_step(input_pos, -1); break;
    case K_RIGHT: if (input_pos < input_len) input_pos = input_step(input_pos, 1); break;
    case 1: case K_HOME: input_pos = 0; break;
    case 5: case K_END:  input_pos = input_len; break;
    case 21: delete_range(0, input_pos); break;
    case 11: delete_range(input_pos, input_len); break;
    case 23:
        i = input_pos;
        while (i > 0 && input[i - 1] == ' ') i--;
        while (i > 0 && input[i - 1] != ' ') i--;
        delete_range(i, input_pos);
        break;
    case K_UP:   recall(-1); break;
    case K_DOWN: recall(1); break;
    case K_PGUP: chat_scroll += page; break;
    case K_PGDN:
        chat_scroll -= page;
        if (chat_scroll < 0) chat_scroll = 0;
        break;
    case K_WHEEL_UP: chat_scroll += 3; break;
    case K_WHEEL_DOWN:
        chat_scroll -= 3;
        if (chat_scroll < 0) chat_scroll = 0;
        break;
    default:
        if (k >= 32 && k != 127 && k <= 0x10FFFF && !(k >= 0x80 && k < 0xA0))
            insert_key(k);
    }
}

static void load_progress(int percent)
{
    load_pct = percent;
    frame(0);
}

static void describe_model(void)
{
    long n = little_weights;

    if (n >= 1000000L)
        sprintf(size_label, "%ld.%ldM weights | %d layers | %d-bit", n / 1000000L,
                n / 100000L % 10, little_layers, little_bits);
    else
        sprintf(size_label, "%ldK weights | %d layers | %d-bit", (n + 500) / 1000, little_layers,
                little_bits);
}

int tui_main(const char *model)
{
    const char *err;
    int k;

    ui_init();
    loading = 1;
    frame(1);
    err = little_load(model, load_progress);
    if (err) {
        ui_restore();
        fprintf(stderr, "little: %s: %s\n", model, err);
        return 1;
    }
    loading = 0;
    maxq = little_max_question();
    describe_model();
    frame(1);

    while (!want_quit) {
        /* turns waiting to be read again are read while the person reads and types */
        k = read_key(little_pending() > 0 ? 0 : -1);
        if (k == K_NONE && little_pending() > 0) {
            little_tidy(little_batch);
            continue;
        }
        if (k != K_NONE)
            handle_key(k);
        frame(1);
    }
    ui_restore();
    return 0;
}
