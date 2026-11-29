"""Writes a 4-bit weight file again with one byte per layer weight: the same
weights, so the program's 8-bit paths can be checked against the 4-bit ones
(Python 3; uses ../training/weights.py).

  python3 to8.py little.bin little8.bin
"""
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'training'))
import weights  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
b = open(src, 'rb').read()
if b[:4] != b'LTL1':
    sys.exit('%s is not a Little weight file' % src)
D, L, H, HID, CTX, VOCAB, bits, _, born = struct.unpack('<8HI', b[4:24])
if bits != 4:
    sys.exit('%s has %d-bit layer weights already' % (src, bits))
at = 24


def take(n):
    global at
    v = b[at:at + n]
    at += n + (-n % 8)
    return v


blocks = []
for kind, *shape in weights.layout(D, L, HID, CTX, VOCAB):
    if kind == 'g':
        blocks.append(take(D * 4))
        continue
    rows, cols, layer = shape
    scales = take(rows * 4)
    if not layer:
        blocks.append((scales, take(rows * cols)))
        continue
    words = struct.unpack('<%dH' % (rows * cols // 4), take(rows * cols // 2))
    out = bytearray(rows * cols)
    for r in range(rows):
        for g in range(cols // 16):     # word k holds weights k, k+4, k+8, k+12, each plus 8
            for k in range(4):
                w = words[(r * cols + g * 16) // 4 + k]
                for m in range(4):
                    out[r * cols + g * 16 + 4 * m + k] = (((w >> (4 * m)) & 15) - 8) & 255
    blocks.append((scales, bytes(out)))
if at != len(b):
    sys.exit('%s has the wrong size' % src)
weights.write(dst, D, L, H, HID, CTX, blocks, bits=8, born=born, vocab=VOCAB)
