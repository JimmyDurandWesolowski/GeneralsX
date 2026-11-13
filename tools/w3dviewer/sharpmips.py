"""Regenerate the mip chain of every DDS texture with a sharper, gamma-correct filter.

At RTS zoom a 256x256 unit texture is drawn from mip level 1-3 (64-128 px), so the mip chain is
what the player actually sees. The stock mips are box-filtered in gamma space, which blurs and
darkens detail. Here every level is resampled straight from the full-size image with Lanczos in
linear light, then lightly unsharp-masked. Level 0 is copied byte-for-byte (no re-compression),
so close-ups are unchanged. DXT1 textures with 1-bit alpha are left alone.

    python sharpmips.py --out DIR [--amount 60] [--radius 0.7] [--filter REGEX] [--limit N]
"""
import argparse
import os
import re
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

import dxt
from assets import GAME_DIR

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bigtools'))
from biglist import entries  # noqa: E402

TEXTURE_ARCHIVES = ['TexturesZH.big', 'ZH_Generals/Textures.big']


def to_linear(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255.0


def resize_f(chan, w, h):
    return np.asarray(Image.fromarray(chan.astype(np.float32), 'F').resize((w, h), Image.LANCZOS))


def make_level(lin, alpha, w, h, amount, radius):
    rgb = np.stack([resize_f(lin[..., k], w, h) for k in range(3)], -1)
    rgb8 = np.clip(np.round(to_srgb(rgb)), 0, 255).astype(np.uint8)
    if amount > 0 and min(w, h) >= 8:
        rgb8 = np.asarray(Image.fromarray(rgb8, 'RGB').filter(
            ImageFilter.UnsharpMask(radius=radius, percent=int(amount), threshold=1)))
    a = np.clip(np.round(resize_f(alpha, w, h)), 0, 255).astype(np.uint8) if alpha is not None else np.full((h, w), 255, np.uint8)
    return np.dstack([rgb8, a])


def process(data, amount, radius):
    info = dxt.parse(data)
    if info is None or info['fourcc'] not in (b'DXT1', b'DXT5') or info['mips'] < 2:
        return None, 'unsupported'
    if info['levels'][-1][0] + info['levels'][-1][1] != len(data):
        return None, 'odd layout'
    l0 = dxt.decode_level(data, info, 0)
    if info['fourcc'] == b'DXT1' and (l0[..., 3] < 255).any():
        return None, 'dxt1 alpha'
    lin = to_linear(l0[..., :3].astype(np.float32))
    alpha = l0[..., 3].astype(np.float32) if info['fourcc'] == b'DXT5' else None
    out = [data[:info['levels'][0][0] + info['levels'][0][1]]]
    for off, size, w, h in info['levels'][1:]:
        enc = dxt.encode_level(make_level(lin, alpha, w, h, amount, radius), info['fourcc'])
        if len(enc) != size:
            return None, 'size mismatch'
        out.append(enc)
    return b''.join(out), 'ok'


# replaced by another GeneralsX mod (Clouds.big): leave out so that archive's version wins
SKIP = {'tscloudmed.dds'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--amount', type=float, default=60)
    ap.add_argument('--radius', type=float, default=0.7)
    ap.add_argument('--filter', default=None)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    seen, t0, stats = set(), time.time(), {}
    for arc in TEXTURE_ARCHIVES:
        path = os.path.join(GAME_DIR, arc)
        with open(path, 'rb') as f:
            for name, off, size in entries(path):
                base = name.replace('\\', '/').rsplit('/', 1)[-1].lower()
                if not base.endswith('.dds') or base in seen or base in SKIP or (args.filter and not re.search(args.filter, base)):
                    continue
                seen.add(base)
                if args.limit and len(seen) > args.limit:
                    break
                f.seek(off)
                try:
                    new, why = process(f.read(size), args.amount, args.radius)
                except Exception as ex:
                    new, why = None, f'error {type(ex).__name__}'
                stats[why] = stats.get(why, 0) + 1
                if new is None:
                    continue
                dst = os.path.join(args.out, name.replace('\\', '/'))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, 'wb') as g:
                    g.write(new)
                if stats['ok'] % 500 == 0:
                    print(f"{stats['ok']} done ({time.time() - t0:.0f}s)", flush=True)
    print(f'{stats} in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
