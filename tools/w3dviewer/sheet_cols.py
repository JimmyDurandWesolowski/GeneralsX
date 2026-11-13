"""Side-by-side sheet with any number of columns, each column a set of mod archives on top of the stock data.

    python sheet_cols.py --col Stock= --col "Geo now=~/GeneralsX/Mods/build/geo.big" \
        --col "New=/tmp/new.big" --wire New nvbtmstr cvtank ... [--out sheet.png]

--wire NAME adds a wireframe view of that column (shows where triangles were added).
"""
import argparse
import os

import moderngl
import numpy as np
from PIL import Image, ImageDraw

import render
import w3d
from assets import Assets
from compare import BG


def view(ctx, r, gm, size, yaw, pitch, zoom, wire=False):
    fbo = ctx.framebuffer(ctx.renderbuffer((size, size), samples=4), ctx.depth_renderbuffer((size, size), samples=4))
    out = ctx.framebuffer(ctx.renderbuffer((size, size)))
    fbo.use()
    ctx.clear(*BG)
    vp = r.view_proj(gm, yaw, pitch, zoom, 1.0)
    gm.draw(ctx, r.prog, vp, wire, True)
    ctx.copy_framebuffer(out, fbo)
    img = Image.frombytes('RGB', (size, size), out.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    fbo.release()
    out.release()
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+')
    ap.add_argument('--col', action='append', required=True, help='TITLE=archive1,archive2 (empty = stock)')
    ap.add_argument('--wire', action='append', default=[])
    ap.add_argument('--size', type=int, default=360)
    ap.add_argument('--yaw', type=float, default=215)
    ap.add_argument('--pitch', type=float, default=32)
    ap.add_argument('--zoom', type=float, default=1.5)
    ap.add_argument('--out', default=os.path.expanduser('~/GeneralsX/Mods/viewer-output/cols.png'))
    a = ap.parse_args()
    cols = []
    for c in a.col:
        title, _, mods = c.partition('=')
        cols.append((title, Assets([os.path.expanduser(m) for m in mods.split(',') if m]), False))
        if title in a.wire:
            cols.append((title + ' (wireframe)', cols[-1][1], True))
    ctx = moderngl.create_standalone_context()
    ctx.enable(moderngl.DEPTH_TEST)
    r = render.Renderer(ctx)
    S = a.size
    sheet = Image.new('RGB', (len(cols) * S, 24 + len(a.models) * (S + 20)), (25, 25, 25))
    d = ImageDraw.Draw(sheet)
    for i, (t, _, _) in enumerate(cols):
        d.text((i * S + 8, 6), t, fill='white')
    for row, name in enumerate(a.models):
        y = 24 + row * (S + 20)
        for i, (t, assets, wire) in enumerate(cols):
            gm = render.GpuModel(ctx, r.prog, w3d.load(assets.model_bytes(name), name), assets, 'original')
            sheet.paste(view(ctx, r, gm, S, a.yaw, a.pitch, a.zoom, wire), (i * S, y + 20))
            d.text((i * S + 8, y + 4), f'{name}  {gm.triangles} tris', fill=(220, 220, 150))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sheet.save(a.out)
    print(a.out)


if __name__ == '__main__':
    main()
