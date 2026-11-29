"""Little's letters (since v10).

The network reads and writes 148 tokens: 0 pad, 1 end of line, 2..96 the printable ASCII letters
' '..'~' (as before v10), then 41 accented letters and signs that both the PC's text screen (code
page 437) and Latin-1 have, then one sign per other alphabet. Inside the program a letter is one
byte: ASCII as it is, the accented ones as their Latin-1 byte, the alphabet signs as 0x90..0x99.

Text in, from any keyboard or file: other accented Latin letters lose the accent (o for ø, c for
č), curly quotes, dashes and wide punctuation become ASCII, a run of letters of another alphabet
becomes its one sign ("你好" is one Han sign), and anything else (emoji, symbols) is left out.
little.c does the same with the tables this module prints (python3 letters.py c); the test in
tests/ compares the two.
"""
import sys
import unicodedata

EXTRA = 'àáâäåæçèéêëìíîïñòóôöùúûüÿßÄÅÆÇÉÑÖÜ°£¥¿¡½¼'
SCRIPTS = ['Han', 'kana', 'Hangul', 'Cyrillic', 'Greek', 'Arabic', 'Hebrew', 'Thai', 'Devanagari', 'other']
MARK = ''.join(chr(0x90 + i) for i in range(len(SCRIPTS)))       # the inside byte of each alphabet's sign
VOCAB = 97 + len(EXTRA) + len(SCRIPTS)
OLD_VOCAB = 97                                                    # weight files before v10

TOKEN = {'\n': 1}
TOKEN.update((chr(c), c - 30) for c in range(32, 127))
TOKEN.update((ch, 97 + i) for i, ch in enumerate(EXTRA + MARK))
LETTER = {t: ch for ch, t in TOKEN.items()}

# (first, last, sign) for the other alphabets; anything not here and not Latin is left out
RANGES = [(0x2E80, 0x2FDF, 0), (0x3005, 0x3007, 0), (0x3400, 0x4DBF, 0), (0x4E00, 0x9FFF, 0), (0xF900, 0xFAFF, 0),
          (0x20000, 0x3134F, 0),
          (0x3040, 0x30FF, 1), (0x31F0, 0x31FF, 1), (0xFF66, 0xFF9F, 1),
          (0x1100, 0x11FF, 2), (0x3130, 0x318F, 2), (0xAC00, 0xD7AF, 2),
          (0x0400, 0x052F, 3),
          (0x0370, 0x03FF, 4), (0x1F00, 0x1FFF, 4),
          (0x0600, 0x06FF, 5), (0x0750, 0x077F, 5), (0xFB50, 0xFDFF, 5), (0xFE70, 0xFEFF, 5),
          (0x0590, 0x05FF, 6), (0xFB1D, 0xFB4F, 6),
          (0x0E00, 0x0E7F, 7),
          (0x0900, 0x097F, 8),
          (0x0530, 0x058F, 9), (0x0700, 0x08FF, 9), (0x0980, 0x0DFF, 9), (0x0E80, 0x0FFF, 9), (0x1000, 0x10FF, 9),
          (0x1200, 0x139F, 9), (0x13A0, 0x18AF, 9), (0xA000, 0xA4CF, 9)]
_SPECIAL = {'ø': 'o', 'Ø': 'O', 'ł': 'l', 'Ł': 'L', 'đ': 'd', 'Đ': 'D', 'ð': 'd', 'Ð': 'D', 'þ': 't', 'Þ': 'T',
            'œ': 'o', 'Œ': 'O', 'ı': 'i', 'ĸ': 'k', 'ŉ': 'n', 'ſ': 's', 'ħ': 'h', 'Ħ': 'H', 'ŧ': 't', 'Ŧ': 'T',
            '«': '"', '»': '"', '×': 'x', '÷': '/', '·': '-', '\xa0': ' ', '\xad': '',
            'ƒ': 'f', 'ǀ': '|', 'ȷ': 'j'}
_PUNCT = {0x2010: '-', 0x2011: '-', 0x2012: '-', 0x2013: '-', 0x2014: '-', 0x2015: '-', 0x2212: '-',
          0x2018: "'", 0x2019: "'", 0x201A: "'", 0x201B: "'", 0x2032: "'", 0x201C: '"', 0x201D: '"', 0x201E: '"',
          0x201F: '"', 0x2033: '"', 0x2039: '"', 0x203A: '"', 0x2026: '.', 0x2022: '-', 0x3000: ' ', 0x3001: ',',
          0x3002: '.', 0x300C: '"', 0x300D: '"', 0x300E: '"', 0x300F: '"', 0xFF61: '.', 0xFF64: ','}
_PUNCT.update((c, ' ') for c in list(range(0x2000, 0x200B)) + [0x202F, 0x205F])
_PUNCT.update((c, chr(c - 0xFEE0)) for c in range(0xFF01, 0xFF5F))       # wide ASCII


def _latin(cp):
    """the inside letter of a Latin-1 or Latin Extended letter: itself, its plain letter, or ''"""
    ch = chr(cp)
    if ch in EXTRA:
        return ch
    if ch in _SPECIAL:
        return _SPECIAL[ch]
    base = ''.join(c for c in unicodedata.normalize('NFKD', ch) if not unicodedata.combining(c))
    if len(base) == 1 and 32 <= ord(base) <= 126:
        return base
    if len(base) == 1 and base in EXTRA:                          # Ǻ -> Å
        return base
    return ''


LATIN = [_latin(cp) for cp in range(0xA0, 0x250)]                 # U+00A0..U+024F
LATIN2 = [_latin(cp) for cp in range(0x1E00, 0x1F00)]             # U+1E00..U+1EFF (Vietnamese and others)


def one(cp):
    """one code point as an inside letter, or '' to leave it out (no runs folded here)"""
    if cp == 10:
        return '\n'
    if cp == 9:
        return ' '
    if 32 <= cp <= 126:
        return chr(cp)
    if 0xA0 <= cp < 0x250:
        return LATIN[cp - 0xA0]
    if 0x1E00 <= cp < 0x1F00:
        return LATIN2[cp - 0x1E00]
    if cp in _PUNCT:
        return _PUNCT[cp]
    for lo, hi, k in RANGES:
        if lo <= cp <= hi:
            return MARK[k]
    return ''


_CACHE = {}


def inner(s):
    """text as Little's inside letters: one byte each, a run of one alphabet's letters one sign"""
    out = []
    for ch in s:
        c = _CACHE.get(ch)
        if c is None:
            c = _CACHE[ch] = ch if ch in MARK else one(ord(ch))     # inner(inner(s)) == inner(s)
        if c and not (c in MARK and out and out[-1] == c):
            out.append(c)
    return ''.join(out)


def encode(s):
    return [TOKEN[c] for c in inner(s)]


def decode(ids):
    return ''.join(LETTER[i] for i in ids if i > 0)


def shown(s):
    """an inside text for a person to read: the alphabet signs as <Han>, <kana> ..."""
    return ''.join('<%s>' % SCRIPTS[ord(c) - 0x90] if c in MARK else c for c in s)


def plain(s):
    """an inside text in ASCII only (for weight files before v10): accents off, alphabet signs as '?'"""
    return ''.join('?' if c in MARK else _ascii1(c) for c in s)


def _ascii1(c):
    if ord(c) < 128:
        return c
    return {'æ': 'a', 'Æ': 'A', 'ß': 's', '°': 'o', '£': 'L', '¥': 'Y', '¿': '?', '¡': '!', '½': '2', '¼': '4'}.get(
        c) or unicodedata.normalize('NFKD', c)[0]


def decode_bytes(b):
    """bytes as code points, the way little.c reads typed text: UTF-8 where it is, else Latin-1"""
    out, i, n = [], 0, len(b)
    while i < n:
        c = b[i]
        more = 3 if 0xF0 <= c <= 0xF4 else 2 if 0xE0 <= c < 0xF0 else 1 if 0xC2 <= c < 0xE0 else 0
        cp = c & (0x3F >> more)
        ok = more and i + more < n and all(b[i + k] & 0xC0 == 0x80 for k in range(1, more + 1))
        if ok:
            for k in range(1, more + 1):
                cp = cp << 6 | (b[i + k] & 0x3F)
            ok = not ((more == 2 and cp < 0x800) or (more == 3 and not 0x10000 <= cp <= 0x10FFFF))
        if ok:
            out.append(cp)
            i += more + 1
        else:
            out.append(c)
            i += 1
    return out


def clean_bytes(b, most=255):
    """little_clean(): typed bytes as inside letters, no trailing spaces, CAPS LOCK text lowered"""
    q = []
    for cp in decode_bytes(b):
        if len(q) >= most:
            break
        c = '' if cp in (10, 13) or cp < 32 and cp != 9 else one(cp)
        if c and not (c in MARK and q and q[-1] == c):
            q.append(c)
    s = ''.join(q).rstrip(' ')
    up = lambda c: 'A' <= c <= 'Z' or 0xC0 <= ord(c) < 0xDF and c != '×'
    low = lambda c: 'a' <= c <= 'z' or ord(c) >= 0xDF and c != '÷' and c not in MARK
    if any(map(up, s)) and not any(map(low, s)):
        s = ''.join(chr(ord(c) + 32) if up(c) else c for c in s)
    return s


def c_tables():
    """the tables for little.c"""
    def bytes_of(xs):
        return ''.join('\\x%02x' % (ord(x) if x else 0) for x in xs)
    lines = ['/* made by training/letters.py (python3 letters.py c); do not edit by hand */']
    lines.append('static const char extra_letters[] = "%s";' % bytes_of(EXTRA))
    lines.append('static const char extra_ascii[] = "%s";' % ''.join(_ascii1(c) for c in EXTRA))
    lines.append('static const char extra_cp437[] = "%s";' % ''.join('\\x%02x' % c.encode('cp437')[0] for c in EXTRA))
    for name, t in (('latin1', LATIN), ('latin2', LATIN2)):
        assert all(len(x) <= 1 for x in t)
        body = bytes_of(t)
        parts = [body[i:i + 96] for i in range(0, len(body), 96)]
        lines.append('static const char %s[] =     /* %d letters */\n    "%s";' % (name, len(t), '"\n    "'.join(parts)))
    lines.append('static const struct { long lo, hi; int sign; } scripts[] = {')
    row = '   '
    for lo, hi, k in RANGES:
        item = ' {0x%X, 0x%X, %d},' % (lo, hi, k)
        if len(row) + len(item) > 100:
            lines.append(row)
            row = '   '
        row += item
    lines.append(row)
    lines.append('};')
    lines.append('static const struct { long cp; char to; } punct[] = {')
    row = '   '
    for cp in sorted(_PUNCT):
        if 0xFF01 <= cp <= 0xFF5E:                                # wide ASCII: a rule in little.c
            continue
        to = _PUNCT[cp]
        item = " {0x%X, '%s'}," % (cp, "\\'" if to == "'" else '\\\\' if to == '\\' else to)
        if len(row) + len(item) > 100:
            lines.append(row)
            row = '   '
        row += item
    lines.append(row)
    lines.append('};')
    return '\n'.join(lines)


if __name__ == '__main__':
    if sys.argv[1:] == ['c']:
        print(c_tables())
    else:
        for t in sys.argv[1:] or ['Héllo, Zürich! Привет, как дела? 你好，元気ですか？ São Paulo… “Ça va?” 😀']:
            i = inner(t)
            print(repr(t), '->', repr(i), len(encode(t)), 'tokens;', repr(plain(i)))
