"""Runs the chat screen in a pseudo-terminal, asks it questions and checks
that the answers the plain mode gave appear on the screen and that /quit
ends the program cleanly (Python 3).

  python3 chat_smoke.py QUESTIONS ANSWERS COMMAND ...

QUESTIONS has one question per line, ANSWERS the answers of
`little -b ... < QUESTIONS`. COMMAND starts the chat screen, for example
`../little -m ../little.bin 0`, or `ssh -tt HOST 'cd DIR && ./little 0'`
for another PC. Each answer may take up to 120 s to appear.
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

questions = open(sys.argv[1]).read().splitlines()
answers = open(sys.argv[2]).read().splitlines()
command = sys.argv[3:]
if not command or len(answers) < len(questions):
    sys.exit(__doc__)

pid, fd = pty.fork()
if pid == 0:
    os.environ['TERM'] = 'xterm-256color'
    os.execvp(command[0], command)
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack('HHHH', 24, 80, 0, 0))
screen = b''
mark = 0                                # where the screen of the last question starts


def pump(seconds, until=None):
    """Reads what the program writes, for seconds or until the text shows."""
    global screen
    end = time.time() + seconds
    while time.time() < end:
        if until is not None and until in text():
            return True
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                b = os.read(fd, 65536)
            except OSError:
                return False
            screen += b
            if b'\033[6n' in b:          # the program asks where the cursor is
                os.write(fd, b'\033[1;2R')
    return until is None


def text():
    t = re.sub(rb'\033\[[0-9;?<>]*[A-Za-z]|\033[()][0-9A-Z]', b' ', screen[mark:]).decode('utf-8', 'replace')
    return re.sub(r'\s+', ' ', t)


def start(answer):
    """The first words of an answer, which do not wrap at 80 columns."""
    words, out = answer.split(), ''
    for w in words:
        if len(out) + len(w) > 24:
            break
        out = (out + ' ' + w).strip()
    return out or answer[:24]


bad = 0
pump(3)
for q, a in zip(questions, answers):
    mark = len(screen)
    os.write(fd, q.encode() + b'\r')
    want = start(a)
    if pump(120, want):
        print('shown:   %s -> %s' % (q, want))
    else:
        print('MISSING: %s -> %s' % (q, want))
        bad += 1
os.write(fd, b'/quit\r')
pump(5)
try:
    _, status = os.waitpid(pid, 0)
    code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1
except ChildProcessError:
    code = 0
print('exit status %d' % code)
sys.exit(1 if bad or code else 0)
