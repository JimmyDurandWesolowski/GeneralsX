"""Before/after sheet for a mod .big: each model rendered with the stock data and with the mod.

    python compare.py --mod ~/GeneralsX/Mods/enhanced/AO.big avcrusader cbbarracks ... [--out file.png]

Rows = models. Columns: close-up stock | close-up mod | in-game size (x3) stock | mod.
Uses the game-like lighting of render.py (per-vertex sun + flat ambient, vertex colours applied).
"""
import argparse
import os

import moderngl
import numpy as np
from PIL import Image, ImageDraw

import render
import w3d
from assets import Assets

BG = (0.40, 0.38, 0.30)


def shot(ctx, r, gm, size, yaw, pitch, zoom, samples=4):
    fbo = ctx.framebuffer(ctx.renderbuffer((size, size), samples=samples), ctx.depth_renderbuffer((size, size), samples=samples))
    out = ctx.framebuffer(ctx.renderbuffer((size, size)))
    fbo.use(); ctx.clear(*BG)
    gm.draw(ctx, r.prog, r.view_proj(gm, yaw, pitch, zoom, 1.0), False, True)
    ctx.copy_framebuffer(out, fbo)
    img = Image.frombytes('RGB', (size, size), out.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    fbo.release(); out.release()
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+')
    ap.add_argument('--mod', action='append', required=True)
    ap.add_argument('--size', type=int, default=420)
    ap.add_argument('--small', type=int, default=110, help='in-game pixel size of the unit view')
    ap.add_argument('--yaw', type=float, default=215)
    ap.add_argument('--pitch', type=float, default=38)
    ap.add_argument('--out', default=os.path.expanduser('~/GeneralsX/Mods/viewer-output/compare.png'))
    args = ap.parse_args()
    ctx = moderngl.create_standalone_context()
    ctx.enable(moderngl.DEPTH_TEST)
    r = render.Renderer(ctx)
    stock, mod = Assets(), Assets([os.path.expanduser(m) for m in args.mod])
    S, s3 = args.size, args.small * 3
    W = 2 * S + 2 * s3
    sheet = Image.new('RGB', (W, 30 + len(args.models) * (S + 24)), (25, 25, 25))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(['stock', 'mod: ' + ', '.join(os.path.basename(m) for m in args.mod)]):
        d.text((i * S + 8, 8), t, fill='white')
        d.text((2 * S + i * s3 + 8, 8), ('stock' if i == 0 else 'mod') + ' - in-game size x3', fill='white')
    for row, name in enumerate(args.models):
        y = 30 + row * (S + 24)
        d.text((8, y + 4), name, fill=(220, 220, 150))
        for col, a in enumerate((stock, mod)):
            gm = render.GpuModel(ctx, r.prog, w3d.load(a.model_bytes(name), name), a, 'original')
            sheet.paste(shot(ctx, r, gm, S, args.yaw, args.pitch, 1.35), (col * S, y + 24))
            small = shot(ctx, r, gm, args.small, args.yaw, 50, 1.0)
            sheet.paste(small.resize((s3, s3), Image.NEAREST), (2 * S + col * s3, y + 24))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sheet.save(args.out)
    print(args.out)


if __name__ == '__main__':
    main()
