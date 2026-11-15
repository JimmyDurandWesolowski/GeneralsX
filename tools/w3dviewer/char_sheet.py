"""Compare sheet for skinned characters: stock vs charbake variants, posed by an animation frame.

    python char_sheet.py airngr_skn niagnt_skn ... [--anim RNA] [--frame 6] [--out sheet.png]
Columns: stock, then one per --variant LEVEL:STRENGTH (default 2:1.0 3:1.0), plus a wireframe of the last.
"""
import argparse
import os

import moderngl
import numpy as np
from PIL import Image, ImageDraw

import charbake
import posed
import render
import w3d
from assets import Assets
from compare import BG


class Override(Assets):
    def __init__(self, base, files):
        self.__dict__.update(base.__dict__)
        self.files = files

    def read(self, filename):
        return self.files.get(filename.lower()) or Assets.read(self, filename)


def render_one(ctx, r, assets, name, anim_key, frame, yaw, pitch, zoom, size, wire):
    cache = posed.ModelCache(assets)
    model = cache.model(name)
    pm = posed.PosedModel(ctx, model, assets)
    anim = cache.animation(anim_key) if anim_key else None
    mats = pm.matrices(anim, frame)
    pts = np.vstack([pm.world_points(p, mats) for p in pm.parts])
    pts = pts[np.linalg.norm(pts - np.median(pts, 0), axis=1) < 40]   # parts parked far away (hidden items)
    pm.min, pm.max = pts.min(0), pts.max(0)
    pm.center, pm.radius = (pm.min + pm.max) / 2, float(np.linalg.norm(pm.max - pm.min) / 2)
    fbo = ctx.framebuffer(ctx.renderbuffer((size, size), samples=4), ctx.depth_renderbuffer((size, size), samples=4))
    out = ctx.framebuffer(ctx.renderbuffer((size, size)))
    fbo.use()
    ctx.clear(*BG)
    pm.draw(ctx, r.prog, r.view_proj(pm, yaw, pitch, zoom, 1.0), mats, anim, frame, wire=wire)
    ctx.copy_framebuffer(out, fbo)
    img = Image.frombytes('RGB', (size, size), out.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    fbo.release(); out.release()
    return img, pm.triangles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+')
    ap.add_argument('--variant', action='append')
    ap.add_argument('--anim', default='RNA', help='animation suffix (model prefix + _ + this), "" = bind pose')
    ap.add_argument('--frame', type=float, default=6)
    ap.add_argument('--size', type=int, default=320)
    ap.add_argument('--yaw', type=float, default=215)
    ap.add_argument('--pitch', type=float, default=20)
    ap.add_argument('--zoom', type=float, default=1.4)
    ap.add_argument('--out', default=os.path.expanduser('~/GeneralsX/Mods/viewer-output/chars/chars.png'))
    a = ap.parse_args()
    variants = [tuple(float(x) for x in v.split(':')) for v in (a.variant or ['2:1.0', '3:1.0'])]
    base = Assets()
    ctx = moderngl.create_standalone_context()
    ctx.enable(moderngl.DEPTH_TEST)
    r = render.Renderer(ctx)
    titles = ['Stock'] + [f'L{int(v[0])} PN {v[1]:g}' + (' smooth shading' if len(v) < 3 or v[2] else '') for v in variants] + ['wireframe']
    S = a.size
    sheet = Image.new('RGB', (len(titles) * S, 24 + len(a.models) * (S + 20)), (25, 25, 25))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(titles):
        d.text((i * S + 8, 6), t, fill='white')
    for row, name in enumerate(a.models):
        y = 24 + row * (S + 20)
        data = base.model_bytes(name)
        hier = w3d.load(data).hierarchy_name or ''
        pre = hier.upper().removesuffix('_SKL')
        anim_key = f'{hier}.{pre}_{a.anim}'.upper() if a.anim and hier else None
        cols = [(base, False)]
        for lv, st, *sh in variants:
            charbake.SMOOTH_SHADING = bool(sh[0]) if sh else True
            new, _ = charbake.bake(data, base, int(lv), st)
            cols.append((Override(base, {name.lower() + '.w3d': new}) if new else base, False))
        cols.append((cols[-1][0], True))
        for i, (assets, wire) in enumerate(cols):
            img, tris = render_one(ctx, r, assets, name, anim_key, a.frame, a.yaw, a.pitch, a.zoom, S, wire)
            sheet.paste(img, (i * S, y + 20))
            d.text((i * S + 8, y + 4), f'{name}  {tris} tris', fill=(220, 220, 150))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sheet.save(a.out)
    print(a.out)


if __name__ == '__main__':
    main()
