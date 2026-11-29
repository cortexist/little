"""The chat screen with letters of other alphabets (Python 3): types Chinese, Japanese, Russian and
accented letters into a pseudo-terminal that says it shows UTF-8, follows what the program draws
with a small terminal of its own (wide East Asian letters take two columns, as in fbterm or an X
terminal), and checks that the input line, its box and the message bubbles come out where they
should: every letter in its place, the box's right edge unmoved, long lines wrapped inside the
bubble, Backspace taking a wide letter off whole.

  python3 chat_wide.py COMMAND ...      (COMMAND as for chat_smoke.py)
"""
import fcntl
import os
import pty
import re
import select
import struct
import sys
import termios
import time
import unicodedata

ROWS, COLS = 24, 80
command = sys.argv[1:]
if not command:
    sys.exit(__doc__)


class Screen:
    """just enough of a terminal for little's chat screen"""

    def __init__(self):
        self.g = [[' '] * COLS for _ in range(ROWS)]
        self.r = self.c = 0
        self.pending = b''

    def width(self, ch):
        return 2 if unicodedata.east_asian_width(ch) in 'WF' else 1

    def put(self, ch):
        w = self.width(ch)
        if self.c + w > COLS:
            return
        row = self.g[self.r]
        for x in (self.c, self.c + w - 1):          # a wide letter written over goes whole
            if row[x] == '':
                row[x - 1] = ' '
            if x + 1 < COLS and row[x + 1] == '' and row[x] != '':
                row[x + 1] = ' '
        row[self.c] = ch
        if w == 2:
            row[self.c + 1] = ''
        self.c += w

    def feed(self, b):
        b = self.pending + b
        self.pending = b''
        i = 0
        while i < len(b):
            if b[i] == 0x1b:
                m = re.match(rb'\x1b\[([0-9;?<>]*)([A-Za-z])|\x1b\][^\x1b\x07]*(\x07|\x1b\\\\)|\x1b\]P[0-9A-F]{7}|\x1b[()][0-9A-Z]', b[i:])
                if not m:
                    self.pending = b[i:]
                    return
                if m.group(2) == b'H':
                    p = [int(x or 1) for x in m.group(1).split(b';')] + [1, 1]
                    self.r, self.c = p[0] - 1, p[1] - 1
                elif m.group(2) == b'J' and m.group(1) == b'2':
                    self.g = [[' '] * COLS for _ in range(ROWS)]
                i += m.end()
                continue
            if b[i] == 13:
                self.c, i = 0, i + 1
                continue
            n = 1 if b[i] < 0x80 else 2 if b[i] < 0xE0 else 3 if b[i] < 0xF0 else 4
            if i + n > len(b):
                self.pending = b[i:]
                return
            ch = b[i:i + n].decode('utf-8', 'replace')
            if ch >= ' ':
                self.put(ch)
            i += n

    def row(self, r):
        return ''.join(self.g[r])

    def find(self, text):
        return [r for r in range(ROWS) if text in self.row(r)]


pid, fd = pty.fork()
if pid == 0:
    os.environ['TERM'] = 'xterm-256color'
    os.execvp(command[0], command)
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack('HHHH', ROWS, COLS, 0, 0))
scr = Screen()


def pump(seconds, until=None):
    end = time.time() + seconds
    while time.time() < end:
        if until is not None and until():
            return True
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                b = os.read(fd, 65536)
            except OSError:
                return False
            if b'\033[6n' in b:
                os.write(fd, b'\033[1;2R')          # the probe's e acute took one column: UTF-8
            scr.feed(b)
    return until is None


def typed(s):
    os.write(fd, s.encode('utf-8'))
    pump(1.5)


def edge(r):
    """the column of the input box's right edge on row r"""
    return max([x for x in range(COLS) if scr.g[r][x] == '│'] or [-1])


def input_row():
    rows = scr.find('›')                       # the prompt
    return rows[-1] if rows else -1


def answered():
    """waits while Little answers (keys typed meanwhile only stop it)"""
    pump(10, lambda: 'Esc stop' in scr.row(input_row()))
    pump(120, lambda: 'Esc stop' not in scr.row(input_row()))


bad = 0


def check(ok, what):
    global bad
    print(('ok:      ' if ok else 'FAILED:  ') + what)
    bad += 0 if ok else 1


pump(60, lambda: input_row() >= 0 and 'Message Little' in scr.row(input_row()))
r = input_row()
right = edge(r)
typed('你好，Pelé')
line = scr.row(input_row())
check('你好，Pelé' in line, 'typed 你好，Pelé shows on the input line: %r' % line.strip())
check(edge(input_row()) == right, 'the box keeps its right edge at column %d' % right)
typed('\x7f')                                       # Backspace: é, one letter of two bytes
check('你好，Pel' in scr.row(input_row()) and 'Pelé' not in scr.row(input_row()), 'Backspace takes é off')
typed('\x7f\x7f\x7f\x7f')                           # l, e, P, ，(a wide comma)
check('你好' in scr.row(input_row()) and '，' not in scr.row(input_row()),
      'Backspace takes the wide comma off whole')
typed('\x7f\x7f\x7f')
long = '我们今天去公园散步然后在湖边的小咖啡馆喝茶看书聊天直到太阳下山才回家' * 2   # 68 letters, 136 columns
typed(long)
line = scr.row(input_row())
check(edge(input_row()) == right, 'a long Chinese line scrolls inside the box: %r' % line.strip()[-20:])
os.write(fd, b'\r')
answered()
print('answer: %r' % ''.join(scr.row(x).strip() + '|' for x in range(2, input_row() - 1)).strip('|')[-160:])
shown = ''.join(scr.row(x).strip() for x in range(2, input_row() - 1))
check(long in shown, 'the long line is shown whole, wrapped in its bubble')
widest = max(sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in scr.row(x).strip())
             for x in range(2, input_row() - 1))
check(widest <= COLS, 'no bubble line is wider than the screen (%d columns)' % widest)
typed('Привет! Zürich? ')
os.write(fd, b'\r')
answered()
check(bool(scr.find('Привет! Zürich?')), 'Russian and an umlaut in a bubble, as typed')
os.write(fd, b'/quit\r')
pump(5)
try:
    _, status = os.waitpid(pid, 0)
    code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1
except ChildProcessError:
    code = 0
print('exit status %d' % code)
sys.exit(1 if bad or code else 0)
