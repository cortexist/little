"""Read the records of a dBase III table (.dbf), such as the attribute
table of a shapefile. Returns a list of dicts of stripped strings."""
import struct


def read(path, encoding='utf-8'):
    data = open(path, 'rb').read()
    count, header, size = struct.unpack('<IHH', data[4:12])
    fields, at = [], 32
    while data[at] != 0x0D:
        name = data[at:at + 11].split(b'\0')[0].decode('ascii')
        fields.append((name, data[at + 16]))
        at += 32
    rows = []
    for i in range(count):
        rec = data[header + i * size: header + (i + 1) * size]
        if rec[:1] == b'*':                     # deleted
            continue
        row, pos = {}, 1
        for name, width in fields:
            row[name] = rec[pos:pos + width].decode(encoding, 'replace').strip('\0 ')
            pos += width
        rows.append(row)
    return rows
