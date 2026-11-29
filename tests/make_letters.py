"""Writes letters.txt (typed text: UTF-8, some Latin-1 and broken bytes) and letters.out (what
little_clean() must make of each line, by training/letters.py). check.sh runs the C side, which
needs no Python. Usage: python3 make_letters.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'training'))
import letters  # noqa: E402

cases = []
cps = list(range(0x20, 0x250)) + list(range(0x1E00, 0x1F00)) + sorted(letters._PUNCT) + list(range(0xFF01, 0xFF70))
for lo, hi, _ in letters.RANGES:
    cps += [lo - 1, lo, (lo + hi) // 2, hi, hi + 1]
cps += [0x300, 0x301, 0x36F, 0x200B, 0x2028, 0x2122, 0x20AC, 0x1F600, 0x1F44D, 0xFFFD, 0xE000, 0x10FFFF, 9]
for cp in sorted(set(cps)):
    if 0xD800 <= cp < 0xE000 or cp in (10, 13):
        continue
    cases.append(('x' + chr(cp) + 'y').encode('utf-8'))
for t in ['Héllo, Zürich! Привет, как дела? 你好，元気ですか？ São Paulo… “Ça va?” 😀',
          '你好', '你好！', '你 好', '안녕하세요', 'こんにちは', 'Γειά σου', 'שלום', 'مرحبا', 'สวัสดี', 'नमस्ते',
          'ÇA VA? ÉTÉ!', 'HELLO WÖRLD', 'ÜBER', 'MÜNCHEN ½', 'Bonjour, ça va ?', '¿Cómo estás? ¡Hola!',
          'Grüß Gott', 'Dvořák', 'Łódź', 'Ærøskøbing', 'Nguyễn Văn Đức', 'Ελλάδα and English', 'trailing   ',
          'été', 'tab\there', '中文English中文', '日本語のテキスト', 'x' * 300, '好' * 300 + 'a',
          '😀😀😀', '   ', 'a  b']:
    cases.append(t.encode('utf-8'))
cases += [b'caf\xe9 cr\xe8me', b'\xc9T\xc9', b'na\xefve', b'\xc3(', b'abc\xe4\xb8', b'\xe0\x80\xaf', b'\xc0\xaf',
          b'\xf5\x80\x80\x80', b'\xed\xa0\x80', b'\x80\x81\x9f', b'\xff\xfe', b'\x7f\x01\x1b[A']

with open(os.path.join(HERE, 'letters.txt'), 'wb') as f:
    f.write(b''.join(c + b'\n' for c in cases))
with open(os.path.join(HERE, 'letters.out'), 'wb') as f:
    f.write(b''.join(letters.clean_bytes(c).encode('latin-1') + b'\n' for c in cases))
print(len(cases), 'lines')
