"""Little weight files.

  python3 weights.py info FILE      show a file's network shape

"LTL1", then eight little-endian 16-bit numbers: width D, layers L, heads
H, hidden HID, context CTX, vocabulary, bits per layer weight (4 or 8), 0,
then four zero bytes. Then, each block padded to 8 bytes so the program
can use the weights in place:
  letters table (VOCAB x D), positions table (CTX x D),
  for each layer: gains, q, k, v, o (D x D), gains, f1 (HID x D), f2 (D x HID),
  final gains.
A table is its row scales (float32), then its rows. The letters and
positions tables always have one signed byte per weight. Layer tables have
signed bytes, or with 4 bits, groups of 16 weights as four 16-bit words:
word k holds weights k, k+4, k+8, k+12 in its nibbles, lowest first, each
stored plus 8 (see pack4). Gains are D float32."""
import struct
import sys

VOCAB = 97


def _pad(b):
    return b + b'\0' * (-len(b) % 8)


def layout(D, L, HID, CTX):
    """The blocks of a file in order: ('t', rows, cols, layer?) or ('g',)."""
    out = [('t', VOCAB, D, False), ('t', CTX, D, False)]
    for _ in range(L):
        out += [('g',)] + [('t', D, D, True)] * 4 + [('g',), ('t', HID, D, True), ('t', D, HID, True)]
    return out + [('g',)]


def pack4(q):
    """q: NumPy integer array (rows, cols), values -8..7, cols a multiple of 16."""
    import numpy as np
    rows, cols = q.shape
    u = (q.astype(np.int16) + 8).astype(np.uint16).reshape(rows, cols // 16, 4, 4)  # [.., j, k] = weight 4j+k
    words = u[:, :, 0, :] | (u[:, :, 1, :] << 4) | (u[:, :, 2, :] << 8) | (u[:, :, 3, :] << 12)
    return words.astype('<u2').tobytes()


def write(path, D, L, H, HID, CTX, blocks, bits=8):
    """blocks follow layout(): (scales, weights) byte strings for a table,
    float32 bytes for gains. Layer weights are already packed for bits."""
    want = layout(D, L, HID, CTX)
    if len(blocks) != len(want):
        raise ValueError('expected %d blocks, got %d' % (len(want), len(blocks)))
    step = 16 if bits == 4 else 8
    if bits not in (4, 8) or D % H or (D // H) % 8 or D % step or HID % step or CTX % 8:
        raise ValueError('bits must be 4 or 8; width per head and context multiples of 8; '
                         'width and hidden multiples of %d' % step)
    with open(path, 'wb') as f:
        f.write(b'LTL1' + struct.pack('<8H', D, L, H, HID, CTX, VOCAB, bits, 0) + b'\0' * 4)
        for (kind, *shape), b in zip(want, blocks):
            if kind == 't':
                rows, cols, layer = shape
                scales, weights = b
                size = rows * cols * (bits if layer else 8) // 8
                if len(scales) != rows * 4 or len(weights) != size:
                    raise ValueError('a %dx%d table has the wrong size' % (rows, cols))
                f.write(_pad(scales) + _pad(weights))
            else:
                if len(b) != D * 4:
                    raise ValueError('gains have the wrong size')
                f.write(_pad(b))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'info':
        b = open(sys.argv[2], 'rb').read(24)
        if b[:4] != b'LTL1':
            sys.exit('not a Little weight file')
        print('D=%d L=%d H=%d HID=%d CTX=%d VOCAB=%d bits=%d' % struct.unpack('<8H', b[4:20])[:7])
    else:
        sys.exit(__doc__)
