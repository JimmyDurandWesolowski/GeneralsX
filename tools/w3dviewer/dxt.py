"""DDS (DXT1/DXT5) read/write with all mip levels, numpy decoder + Pillow encoder."""
import io
import struct

import numpy as np
from PIL import Image

HEADER = 128


def parse(data):
    """-> dict(width, height, mips, fourcc, levels=[(offset, size, w, h)])"""
    if data[:4] != b'DDS ':
        return None
    h, w, _, _, mips = struct.unpack_from('<IIIII', data, 12)
    fourcc = data[84:88]
    mips = max(mips, 1)
    block = 8 if fourcc == b'DXT1' else 16
    levels, off = [], HEADER
    for i in range(mips):
        lw, lh = max(w >> i, 1), max(h >> i, 1)
        size = max(1, (lw + 3) // 4) * max(1, (lh + 3) // 4) * block
        if off + size > len(data):
            break
        levels.append((off, size, lw, lh))
        off += size
    return dict(width=w, height=h, mips=len(levels), fourcc=fourcc, levels=levels, block=block)


def _565(c):
    r = ((c >> 11) & 31) * 255 // 31
    g = ((c >> 5) & 63) * 255 // 63
    b = (c & 31) * 255 // 31
    return np.stack([r, g, b], -1).astype(np.int32)


def _decode_color(blk, dxt1):
    c0 = blk[:, 0].astype(np.uint32) | (blk[:, 1].astype(np.uint32) << 8)
    c1 = blk[:, 2].astype(np.uint32) | (blk[:, 3].astype(np.uint32) << 8)
    p0, p1 = _565(c0), _565(c1)
    four = (c0 > c1) | (not dxt1)
    pal = np.zeros((len(blk), 4, 4), np.int32)
    pal[:, 0, :3], pal[:, 1, :3] = p0, p1
    pal[:, 2, :3] = np.where(four[:, None], (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, 3, :3] = np.where(four[:, None], (p0 + 2 * p1) // 3, 0)
    pal[:, :, 3] = 255
    if dxt1:
        pal[:, 3, 3] = np.where(four, 255, 0)
    bits = blk[:, 4:8].astype(np.uint32)
    idx = bits[:, 0] | (bits[:, 1] << 8) | (bits[:, 2] << 16) | (bits[:, 3] << 24)
    sel = (idx[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    return np.take_along_axis(pal, sel[:, :, None].astype(np.int64).repeat(4, 2), 1)  # (N,16,4)


def _decode_alpha5(blk):
    a0, a1 = blk[:, 0].astype(np.int32), blk[:, 1].astype(np.int32)
    pal = np.zeros((len(blk), 8), np.int32)
    pal[:, 0], pal[:, 1] = a0, a1
    eight = a0 > a1
    for i in range(1, 7):
        pal[:, i + 1] = np.where(eight, ((7 - i) * a0 + i * a1) // 7, 0)
    for i in range(1, 5):
        pal[:, i + 1] = np.where(eight, pal[:, i + 1], ((5 - i) * a0 + i * a1) // 5)
    pal[:, 6] = np.where(eight, pal[:, 6], 0)
    pal[:, 7] = np.where(eight, pal[:, 7], 255)
    bits = np.zeros(len(blk), np.uint64)
    for i in range(6):
        bits |= blk[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    sel = (bits[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))) & np.uint64(7)
    return np.take_along_axis(pal, sel.astype(np.int64), 1)


def decode_level(data, info, i):
    off, size, w, h = info['levels'][i]
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    raw = np.frombuffer(data, np.uint8, size, off).reshape(-1, info['block'])
    if info['fourcc'] == b'DXT1':
        px = _decode_color(raw, True)
    elif info['fourcc'] == b'DXT5':
        px = _decode_color(raw[:, 8:], False)
        px[:, :, 3] = _decode_alpha5(raw[:, :8])
    else:  # DXT3: explicit 4-bit alpha
        px = _decode_color(raw[:, 8:], False)
        a = raw[:, :8]
        px[:, :, 3] = np.stack([(a[:, k // 2] >> (4 * (k % 2))) & 15 for k in range(16)], 1) * 17
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return img[:h, :w].astype(np.uint8)


def decode_all(data):
    info = parse(data)
    if info is None or info['fourcc'] not in (b'DXT1', b'DXT3', b'DXT5'):
        return None
    return [decode_level(data, info, i) for i in range(info['mips'])]


def encode_level(rgba, fourcc):
    """Encode one RGBA uint8 level with Pillow's BCn encoder; returns raw block bytes."""
    h, w = rgba.shape[:2]
    pw, ph = max(4, (w + 3) // 4 * 4), max(4, (h + 3) // 4 * 4)
    if (pw, ph) != (w, h):
        pad = np.zeros((ph, pw, 4), np.uint8)
        pad[:h, :w] = rgba
        pad[h:, :w] = rgba[-1:, :]
        pad[:, w:] = pad[:, w - 1:w]
        rgba = pad
    im = Image.fromarray(rgba, 'RGBA' if fourcc != b'DXT1' else 'RGBA')
    if fourcc == b'DXT1':
        im = im.convert('RGB')
    buf = io.BytesIO()
    im.save(buf, 'DDS', pixel_format=fourcc.decode())
    raw = buf.getvalue()
    hdr = HEADER + (20 if raw[84:88] == b'DX10' else 0)
    return raw[hdr:]
