"""Cloud shadow texture for the terrain cloud map (replaces TSCloudMed, which the engine loads as
art/textures/tscloudmed.dds).

The engine multiplies the terrain (terrainnoise.pso: mul r0, r0, t2) and, with the GeneralsX object
cloud pass, every unit and building by this texture, projected from above and drifting with the
wind. One tile covers 31.5 terrain cells (315 world units) and wraps, so the noise is periodic.

Stock texture: 128x128, blotchy everywhere (0.66..1.0, mean 0.87). This one: clear sky stays 1.0,
separate soft-edged clouds darken to `--shadow`, with a slight blue tint (shade lit by the sky).

    python cloudtex.py OUT.dds [--size 256] [--cover 0.42] [--shadow 0.40] [--seed 11] [--preview PNG]
"""
import argparse
import io
import struct

import numpy as np
from PIL import Image

import dxt


def periodic_noise(n, seed, beta=2.7, kmin=1.5):
    """Tileable fractal noise (1/f^beta spectrum), zero mean, unit std."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(k, k)
    r = np.hypot(kx, ky)
    amp = np.where(r >= kmin, np.maximum(r, 1e-6) ** -beta, 0.0)
    spec = amp * np.exp(2j * np.pi * rng.random((n, n)))
    f = np.real(np.fft.ifft2(spec))
    return (f - f.mean()) / f.std()


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def make(size, cover, shadow, seed):
    n = periodic_noise(size, seed)
    thr = np.quantile(n, 1.0 - cover)               # threshold giving the requested sky coverage
    d = smoothstep(thr - 0.4, thr + 0.7, n)          # soft cloud edges
    tint = np.array([1.0, 0.95, 0.85])                # less darkening in blue: shade is lit by the sky
    rgb = 1.0 - (1.0 - shadow) * d[..., None] * tint
    return np.clip(rgb, 0, 1)


def downsample(rgb):
    return (rgb[0::2, 0::2] + rgb[1::2, 0::2] + rgb[0::2, 1::2] + rgb[1::2, 1::2]) / 4


def write_dds(rgb, path):
    levels, cur = [], rgb
    while True:
        a = np.empty(cur.shape[:2] + (4,), np.uint8)
        a[..., :3] = np.round(cur * 255)
        a[..., 3] = 255
        levels.append(dxt.encode_level(a, b'DXT1'))
        if cur.shape[0] == 1:
            break
        cur = downsample(cur) if cur.shape[0] > 1 else cur
    # header from Pillow (level 0), then mark the mip chain
    buf = io.BytesIO()
    Image.fromarray(np.round(rgb * 255).astype(np.uint8), 'RGB').save(buf, 'DDS', pixel_format='DXT1')
    hdr = bytearray(buf.getvalue()[:128])
    flags = struct.unpack_from('<I', hdr, 8)[0] | 0x20000          # DDSD_MIPMAPCOUNT
    struct.pack_into('<I', hdr, 8, flags)
    struct.pack_into('<I', hdr, 28, len(levels))
    caps = struct.unpack_from('<I', hdr, 108)[0] | 0x8 | 0x400000   # COMPLEX | MIPMAP
    struct.pack_into('<I', hdr, 108, caps)
    with open(path, 'wb') as f:
        f.write(bytes(hdr) + b''.join(levels))
    return len(levels)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--cover', type=float, default=0.42, help='fraction of the sky covered by clouds')
    ap.add_argument('--shadow', type=float, default=0.40, help='brightness under a thick cloud')
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--preview', help='also write a 2x2 tiled PNG preview')
    a = ap.parse_args()
    rgb = make(a.size, a.cover, a.shadow, a.seed)
    n = write_dds(rgb, a.out)
    print(f'{a.out}: {a.size}x{a.size} DXT1, {n} mips, min {rgb.min():.2f} mean {rgb.mean():.2f}')
    if a.preview:
        im = Image.fromarray(np.round(np.tile(rgb, (2, 2, 1)) * 255).astype(np.uint8), 'RGB')
        im.save(a.preview)


if __name__ == '__main__':
    main()
