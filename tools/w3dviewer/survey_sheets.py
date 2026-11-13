"""Picture sheets for the smoothing survey (run survey.py first).

Each model: the stock look (textured, game-like lighting) next to a map of what the survey found:
  blue = cylinder (geobake rounds these today)   green = cone   magenta = dome
  orange = other gently faceted curve           grey = left alone (flat or hard-edged)

Groups (one sheet each, models ranked by candidate area, duplicates/cinematics removed):
  tanks     ground vehicles with a turret          vehicles   other ground vehicles
  air_sea   aircraft and boats                     buildings  faction structures
  civilian  civilian / neutral structures

    python survey_sheets.py [--top 24] [--survey DIR]
"""
import argparse
import json
import os
import re

import moderngl
import numpy as np
from PIL import Image, ImageDraw

import render
import unitdb
import w3d
from aobake import model_entries, MeshInfo, mesh_bones
from assets import Assets
from compare import shot
from geobake import MeshData

COL = dict(cyl=(0.25, 0.5, 1.0), cone=(0.2, 0.85, 0.3), dome=(0.9, 0.3, 0.9), free=(1.0, 0.6, 0.1))
BASE = (0.62, 0.62, 0.6)
AIR_SEA = re.compile(r'Jet|Helix|Chinook|Comanche|Plane|Airliner|Cessna|Boat|Ship|Ferry|Carrier|Amphib|Gunship|Bomber', re.I)
VS = """#version 330
uniform mat4 vp; in vec3 p; in vec3 n; in vec3 c; out vec3 col;
void main(){ gl_Position = vp*vec4(p,1); vec3 l=normalize(vec3(-0.4,-0.6,0.7));
  col = c*(0.35+0.65*max(dot(normalize(n),l),0.0)); }"""
FS = """#version 330
in vec3 col; out vec4 o; void main(){ o=vec4(col,1); }"""


def overlay_geometry(data, mres):
    """Unshared triangles (world space) with a colour per face from the survey result."""
    by_name = {m['full']: m for m in mres['meshes']}
    bones, _, mats = mesh_bones(data)
    P, N, C = [], [], []
    for cid, cb, ce, _ in w3d._chunks(data, 0, len(data)):
        if cid != 0x00:
            continue
        info = MeshInfo(data, cb, ce)
        m = by_name.get(info.name)
        if m is None:
            continue
        md = MeshData(data, cb, ce)
        M = mats[bones.get(info.name.upper(), 0)] if mats else np.eye(4)
        X = md.P @ M[:3, :3].T + M[:3, 3]
        tri = X[md.T]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        col = np.tile(np.array(BASE), (len(md.T), 1))
        for k, faces in m['faces'].items():
            if faces:
                col[faces] = COL[k]
        P.append(tri.reshape(-1, 3))
        N.append(np.repeat(fn, 3, 0))
        C.append(np.repeat(col, 3, 0))
    if not P:
        return None
    return np.concatenate(P), np.concatenate(N), np.concatenate(C)


def overlay_shot(ctx, prog, geom, vp, size):
    P, N, C = geom
    buf = ctx.buffer(np.hstack([P, N, C]).astype('f4').tobytes())
    vao = ctx.vertex_array(prog, [(buf, '3f 3f 3f', 'p', 'n', 'c')])
    fbo = ctx.framebuffer(ctx.renderbuffer((size, size), samples=4), ctx.depth_renderbuffer((size, size), samples=4))
    out = ctx.framebuffer(ctx.renderbuffer((size, size)))
    fbo.use()
    ctx.clear(0.16, 0.16, 0.18)
    prog['vp'].write(vp.T.astype('f4').tobytes())
    vao.render()
    ctx.copy_framebuffer(out, fbo)
    img = Image.frombytes('RGB', (size, size), out.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    for o in (fbo, out, vao, buf):
        o.release()
    return img


def group_of(u, o):
    if o['category'] == 'STRUCTURE':
        return 'buildings' if o['side'] and o['side'] not in ('Civilian',) else 'civilian'
    if 'AIRCRAFT' in u.kinds or 'BOAT' in u.kinds or AIR_SEA.search(u.name):
        return 'air_sea'
    d = u.main_draw()
    if d and any(s.turret for s in d.states):
        return 'tanks'
    return 'vehicles'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--survey', default=os.path.expanduser('~/GeneralsX/Mods/viewer-output/survey'))
    ap.add_argument('--top', type=int, default=24)
    ap.add_argument('--size', type=int, default=300)
    a = ap.parse_args()
    sv = json.load(open(os.path.join(a.survey, 'survey.json')))
    units = unitdb.load_units()
    groups, by_model = {}, {}
    for name, o in sv['objects'].items():
        if name.upper().startswith('CINE_') or o['main'] not in sv['models']:
            continue
        by_model.setdefault(o['main'], []).append((name, group_of(units[name], o)))
    order = ['air_sea', 'tanks', 'buildings', 'vehicles', 'civilian']
    for m, objs in by_model.items():
        g = min((gg for _, gg in objs), key=order.index)
        groups.setdefault(g, {})[m] = dict(names=[n for n, _ in objs], s=sv['models'][m]['summary'])

    files = {e[1].replace('\\', '/').rsplit('/', 1)[-1].lower()[:-4]: e for e in model_entries(None)}
    ctx = moderngl.create_standalone_context()
    ctx.enable(moderngl.DEPTH_TEST)
    r = render.Renderer(ctx)
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    assets = Assets()
    S = a.size
    index = {}
    for g, models in groups.items():
        ranked = sorted(models.items(), key=lambda kv: -kv[1]['s']['score'])
        index[g] = [dict(model=m, objects=v['names'], **{k: v['s'][k] for k in ('tris', 'tris_adaptive', 'cyl', 'cone', 'dome', 'free', 'score', 'cand_share', 'flat_shaded')}) for m, v in ranked]
        top = ranked[:a.top]
        cols = 2
        rows = (len(top) + cols - 1) // cols
        cell_w, cell_h = 2 * S, S + 34
        sheet = Image.new('RGB', (cols * cell_w + (cols - 1) * 12, 40 + rows * cell_h), (25, 25, 25))
        d = ImageDraw.Draw(sheet)
        d.text((8, 6), f'{g}: top {len(top)} of {len(models)} models by faceted round/curved area', fill='white')
        x0 = 8
        for k, c in [('cylinder', 'cyl'), ('cone', 'cone'), ('dome', 'dome'), ('other curve', 'free')]:
            d.rectangle((x0, 24, x0 + 10, 34), fill=tuple(int(v * 255) for v in COL[c]))
            d.text((x0 + 14, 22), k, fill='white')
            x0 += 110
        for i, (m, v) in enumerate(top):
            x, y = (i % cols) * (cell_w + 12), 40 + (i // cols) * cell_h
            arch, ename, off, size = files[m]
            with open(arch, 'rb') as f:
                f.seek(off)
                data = f.read(size)
            try:
                gm = render.GpuModel(ctx, r.prog, w3d.load(data, m), assets, 'original')
                sheet.paste(shot(ctx, r, gm, S, 215, 38, 1.35), (x, y + 34))
                geom = overlay_geometry(data, sv['models'][m])
                if geom is not None:
                    sheet.paste(overlay_shot(ctx, prog, geom, r.view_proj(gm, 215, 38, 1.35, 1.0), S), (x + S, y + 34))
            except Exception as ex:  # noqa: BLE001
                d.text((x + 8, y + 60), f'render failed: {type(ex).__name__}', fill='red')
            s = v['s']
            names = ', '.join(v['names'][:2]) + (f' +{len(v["names"]) - 2}' if len(v['names']) > 2 else '')
            d.text((x + 4, y + 4), f'{i + 1}. {m}  ({names})', fill=(230, 220, 150))
            d.text((x + 4, y + 18), f"{s['tris']} tris -> ~{s['tris_adaptive']}  cyl {s['cyl']} cone {s['cone']} dome {s['dome']} other {s['free']}  "
                                     f"curved {s['cand_share'] * 100:.0f}%  flat-shaded {s['flat_shaded'] * 100:.0f}%", fill=(190, 190, 190))
        out = os.path.join(a.survey, f'sheet_{g}.png')
        sheet.save(out)
        print(out, len(models))
    json.dump(index, open(os.path.join(a.survey, 'ranking.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
