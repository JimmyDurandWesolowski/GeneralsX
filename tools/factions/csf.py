"""Read and write the game's string table (Data/<Language>/generals.csf)."""
import struct


def read(data):
    assert data[:4] == b' FSC'
    ver, nlab, nstr, res, lang = struct.unpack_from('<5i', data, 4)
    p, labels = 24, []
    for _ in range(nlab):
        assert data[p:p + 4] == b' LBL'
        cnt, ln = struct.unpack_from('<ii', data, p + 4); p += 12
        name = data[p:p + ln].decode('latin-1'); p += ln
        vals = []
        for _ in range(cnt):
            tag = data[p:p + 4]; n, = struct.unpack_from('<i', data, p + 4); p += 8
            raw = bytes(~b & 0xff for b in data[p:p + 2 * n]); p += 2 * n
            extra = None
            if tag == b'WRTS':
                en, = struct.unpack_from('<i', data, p); p += 4
                extra = data[p:p + en]; p += en
            vals.append((raw.decode('utf-16-le'), extra))
        labels.append((name, vals))
    return dict(version=ver, reserved=res, lang=lang, labels=labels)


def write(t):
    out = bytearray(b' FSC')
    nstr = sum(len(v) for _, v in t['labels'])
    out += struct.pack('<5i', t['version'], len(t['labels']), nstr, t['reserved'], t['lang'])
    for name, vals in t['labels']:
        e = name.encode('latin-1')
        out += b' LBL' + struct.pack('<ii', len(vals), len(e)) + e
        for text, extra in vals:
            u = text.encode('utf-16-le')
            out += (b'WRTS' if extra is not None else b' RTS') + struct.pack('<i', len(u) // 2)
            out += bytes(~b & 0xff for b in u)
            if extra is not None:
                out += struct.pack('<i', len(extra)) + extra
    return bytes(out)


def set_labels(t, new):
    """Add or replace labels: new = {label: text}."""
    idx = {n.lower(): i for i, (n, _) in enumerate(t['labels'])}
    for k, v in new.items():
        if k.lower() in idx:
            t['labels'][idx[k.lower()]] = (k, [(v, None)])
        else:
            t['labels'].append((k, [(v, None)]))


def get(t, label):
    for n, v in t['labels']:
        if n.lower() == label.lower():
            return v[0][0] if v else ''
    return None
