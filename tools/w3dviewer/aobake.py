"""Bake ambient occlusion into W3D models as per-vertex colours (W3D_CHUNK_DCG).

The 2003 engine already supports per-vertex colours: when a material pass has a DCG array and
the vertex material uses diffuse+ambient, MeshMatDescClass::Post_Load_Process switches both
D3D colour sources to COLOR1, so the vertex colour multiplies the ambient AND sun light.
Storing occlusion there gives darker crevices, turret rings, gaps between parts and undersides
without any engine change. Delete the mod .big to undo.

Occlusion is computed on the GPU: the model (all top-LOD meshes, in bind pose) is rendered into
orthographic depth maps from N directions over the sphere; each vertex then checks, for every
direction in its normal hemisphere, whether it is the first surface hit (cosine weighted).

    python aobake.py --out DIR [--strength 0.75] [--filter REGEX] [--limit N]
"""
import argparse
import os
import re
import struct
import sys
import time

import numpy as np
import moderngl

import w3d
from assets import Assets, GAME_DIR, ARCHIVES

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bigtools'))
from biglist import entries  # noqa: E402

MESH, HEADER3, SHADERS, VMATS, VMAT, VMAT_INFO = 0x00, 0x1F, 0x29, 0x2A, 0x2B, 0x2D
PRELIT = (0x23, 0x24, 0x25, 0x26)
MATERIAL_PASS, DCG = 0x38, 0x3B
GEOM_MASK = 0x00FF0000

DEPTH_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); }
"""
DEPTH_FS = """
#version 330
void main() {}
"""


def chunk(cid, body, sub):
    return struct.pack('<II', cid, len(body) | (0x80000000 if sub else 0)) + body


def sphere_dirs(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1).astype(np.float32)


def ortho_vp(d, center, radius):
    """Orthographic view-projection looking along -d (from direction d toward center). Depth in [0,1] = near..far."""
    f = -d / np.linalg.norm(d)
    up = np.array([0, 0, 1], np.float32) if abs(f[2]) < 0.95 else np.array([0, 1, 0], np.float32)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    view = np.eye(4, dtype=np.float32)
    view[0, :3], view[1, :3], view[2, :3] = s, u, -f
    eye = center - f * radius * 2
    view[:3, 3] = -view[:3, :3] @ eye
    near, far = radius * 0.5, radius * 3.5
    proj = np.eye(4, dtype=np.float32)
    proj[0, 0] = proj[1, 1] = 1 / radius
    proj[2, 2], proj[2, 3] = -2 / (far - near), -(far + near) / (far - near)
    return proj @ view


class MeshInfo:
    """What the baker needs from one MESH chunk (plus whether it is safe to colour)."""

    def __init__(self, data, b, e):
        self.b, self.e = b, e
        self.attrs, self.name = 0, '?'
        self.positions = self.normals = self.tris = None
        self.reason = None
        shaders, pass_shader, emissive, diffuse, prelit = [], [], False, False, False
        for cid, cb, ce, _ in w3d._chunks(data, b, e):
            if cid == HEADER3:
                self.attrs = struct.unpack_from('<I', data, cb + 4)[0]
                mesh, cont = w3d._cstr(data[cb + 8:cb + 24]), w3d._cstr(data[cb + 24:cb + 40])
                self.name = f"{cont}.{mesh}" if cont else mesh
            elif cid == w3d.VERTICES:
                self.positions = np.frombuffer(data, '<f4', (ce - cb) // 4, cb).reshape(-1, 3)
            elif cid == w3d.VERTEX_NORMALS:
                self.normals = np.frombuffer(data, '<f4', (ce - cb) // 4, cb).reshape(-1, 3)
            elif cid == w3d.TRIANGLES:
                self.tris = np.frombuffer(data, '<u4', (ce - cb) // 4, cb).reshape(-1, 8)[:, :3]
            elif cid == SHADERS:
                shaders = [(data[o + 7], data[o + 3], data[o + 12]) for o in range(cb, ce, 16)]  # src, dest, alpha test
            elif cid == MATERIAL_PASS:
                sid = None
                for c2, b2, e2, _ in w3d._chunks(data, cb, ce):
                    if c2 == 0x3A and e2 > b2:
                        sid = struct.unpack_from('<I', data, b2)[0]
                pass_shader.append(sid)
            elif cid == VMATS:
                for c2, b2, e2, _ in w3d._chunks(data, cb, ce):
                    if c2 == VMAT:
                        for c3, b3, e3, _ in w3d._chunks(data, b2, e2):
                            if c3 == VMAT_INFO:
                                amb, dif, spec, emi = (data[b3 + 4 + 4 * k:b3 + 7 + 4 * k] for k in range(4))
                                emissive |= any(emi)
                                diffuse |= any(dif) or any(amb)
            elif cid in PRELIT:
                prelit = True
        sh = [shaders[i] if i is not None and i < len(shaders) else (1, 0, 0) for i in pass_shader] or \
             [shaders[0] if shaders else (1, 0, 0)]
        base = sh[0]   # the first pass is the base layer; later passes are overlays (paint over env map, glow)
        # see-through only when the base itself is alpha-tested or alpha-blended (fences, nets, foliage)
        self.cutout = bool(base[2]) or base[1] == 5
        # passes that receive the occlusion: everything except additive/modulating glow layers
        self.ao_passes = [i for i, x in enumerate(sh) if x[1] not in (1, 2, 3)]
        geom = self.attrs & GEOM_MASK
        short = self.name.split('.')[-1].upper()
        if short.startswith('HOUSECOLOR'):
            # team colour: W3DAssetManager::Recolor_Mesh sets the material diffuse/ambient, but with a DCG
            # MeshMatDescClass::Post_Load_Process bakes the material into the vertex colours and switches
            # the colour source to the vertices, so the team colour would be lost (grey stripes).
            self.reason = 'house colour mesh'
        elif self.positions is None or self.tris is None or self.normals is None:
            self.reason = 'no geometry'
        elif geom != 0:
            self.reason = 'not a normal mesh'
        elif self.attrs & w3d.FLAG_HIDDEN:
            self.reason = 'hidden'
        elif prelit:
            self.reason = 'prelit'
        elif base[1] in (1, 2, 3) or not self.ao_passes:
            self.reason = 'additive/blended fx'
        elif emissive or not diffuse:
            self.reason = 'emissive/unlit material'


def mesh_bones(data):
    """mesh name (upper) -> bone index, from every HLOD LOD array and aggregate; plus pivots."""
    model = w3d.load(data)
    mats = model.bone_matrices()
    bones, top = {}, set()
    for cid, b, e, _ in w3d._chunks(data, 0, len(data)):
        if cid == w3d.HLOD:
            first = True
            for c2, b2, e2, _ in w3d._chunks(data, b, e):
                if c2 in (w3d.HLOD_LOD_ARRAY, 0x705):  # LOD arrays and aggregate array
                    for c3, b3, e3, _ in w3d._chunks(data, b2, e2):
                        if c3 == w3d.HLOD_SUB_OBJECT:
                            bone, = struct.unpack_from('<I', data, b3)
                            name = w3d._cstr(data[b3 + 4:b3 + 36]).upper()
                            bones.setdefault(name, bone)
                            if first and c2 == w3d.HLOD_LOD_ARRAY:
                                top.add(name)
                    if c2 == w3d.HLOD_LOD_ARRAY:
                        first = False
    return bones, top, mats


class Baker:
    def __init__(self, ctx, dirs=160, res=1024):
        self.ctx, self.res = ctx, res
        self.dirs = sphere_dirs(dirs)
        self.prog = ctx.program(vertex_shader=DEPTH_VS, fragment_shader=DEPTH_FS)
        self.depth = ctx.depth_texture((res, res))
        self.fbo = ctx.framebuffer(depth_attachment=self.depth)

    def occlusion(self, occluders, receivers):
        """occluders: (P,3,3) world triangles. receivers: list of (pos (V,3), normal (V,3)) in world space.
        Returns list of per-vertex visibility in [0,1]."""
        ctx = self.ctx
        tri = occluders.reshape(-1, 3).astype('f4')
        center = (tri.min(0) + tri.max(0)) / 2
        radius = float(np.linalg.norm(tri.max(0) - tri.min(0)) / 2) * 1.02 + 1e-3
        vbo = ctx.buffer(tri.tobytes())
        vao = ctx.vertex_array(self.prog, [(vbo, '3f', 'in_pos')])
        texel = 2 * radius / self.res
        allp = np.concatenate([p for p, _ in receivers])
        alln = np.concatenate([n for _, n in receivers])
        nlen = np.linalg.norm(alln, axis=1, keepdims=True)
        alln = np.where(nlen > 1e-6, alln / np.maximum(nlen, 1e-6), 0)
        ptest = allp + alln * (2.5 * texel)  # normal offset against self-shadowing
        vis = np.zeros(len(allp), np.float64)
        wsum = np.zeros(len(allp), np.float64)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        for d in self.dirs:
            w = alln @ d
            mask = w > 0.0
            if not mask.any():
                continue
            vp = ortho_vp(d, center, radius)
            self.fbo.use(); self.fbo.clear(depth=1.0)
            ctx.viewport = (0, 0, self.res, self.res)
            self.prog['mvp'].write(vp.T.copy().tobytes())
            vao.render()
            dm = np.frombuffer(self.depth.read(alignment=1), 'f4').reshape(self.res, self.res)
            h = np.c_[ptest, np.ones(len(ptest))] @ vp.T
            x = np.clip(((h[:, 0] * 0.5 + 0.5) * self.res).astype(int), 0, self.res - 1)
            y = np.clip(((h[:, 1] * 0.5 + 0.5) * self.res).astype(int), 0, self.res - 1)
            z = h[:, 2] * 0.5 + 0.5
            bias = 1.5 * texel / (3.0 * radius)  # depth range is 3*radius
            # 3x3 PCF on the depth map for smoother results on low-poly meshes
            lit = np.zeros(len(ptest))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    xs, ys = np.clip(x + dx, 0, self.res - 1), np.clip(y + dy, 0, self.res - 1)
                    lit += (z - bias <= dm[ys, xs])
            lit /= 9.0
            vis += np.where(mask, w * lit, 0)
            wsum += np.where(mask, w, 0)
        vao.release(); vbo.release()
        ao = np.where(wsum > 0, vis / np.maximum(wsum, 1e-9), 1.0)
        out, o = [], 0
        for p, _ in receivers:
            out.append(ao[o:o + len(p)]); o += len(p)
        return out


def patch_mesh(data, info, colors):
    """Return new MESH chunk bytes with a DCG (RGBA u8 per vertex) in every material pass that shows
    the surface (base pass and alpha-blended paint over an env-map base); additive glow passes are
    left alone."""
    parts, done, pass_no = [], False, -1
    for cid, cb, ce, sub in w3d._chunks(data, info.b, info.e):
        body = data[cb:ce]
        if cid == MATERIAL_PASS:
            pass_no += 1
        if cid == MATERIAL_PASS and pass_no in getattr(info, 'ao_passes', [0]):
            sub_parts, had = [], False
            for c2, b2, e2, s2 in w3d._chunks(data, cb, ce):
                if c2 == DCG and not had:
                    old = np.frombuffer(data, 'u1', e2 - b2, b2).reshape(-1, 4).astype(np.float32)
                    new = old.copy()
                    new[:, :3] = np.clip(old[:, :3] * colors[:, None], 0, 255)
                    sub_parts.append(chunk(DCG, new.round().astype('u1').tobytes(), False)); had = True
                else:
                    sub_parts.append(chunk(c2, data[b2:e2], s2))
            if not had:
                rgba = np.empty((len(colors), 4), 'u1')
                rgba[:, :3] = np.clip(np.round(colors * 255), 0, 255)[:, None]
                rgba[:, 3] = 255
                # place the DCG right after VERTEX_MATERIAL_IDS / SHADER_IDS (loader order does not matter)
                k = 0
                while k < len(sub_parts) and struct.unpack_from('<I', sub_parts[k])[0] in (0x39, 0x3A):
                    k += 1
                sub_parts.insert(k, chunk(DCG, rgba.tobytes(), False))
            body, sub, done = b''.join(sub_parts), True, True
        parts.append(chunk(cid, body, sub))
    return chunk(MESH, b''.join(parts), True), done


UP_SOFTEN = 0.6   # occlusion strength kept on a surface facing straight up: 40%
UP_FLOOR = 0.7    # darkest value a surface facing straight up can get


def bake_file(baker, data, strength, gamma=1.0, min_light=0.3):
    """Return (new_bytes, stats) or (None, reason)."""
    meshes = [(cb, ce) for cid, cb, ce, _ in w3d._chunks(data, 0, len(data)) if cid == MESH]
    if not meshes:
        return None, 'no meshes'
    infos = [MeshInfo(data, b, e) for b, e in meshes]
    good = [m for m in infos if m.reason is None]
    if not good:
        return None, 'no suitable meshes (' + ', '.join(sorted({m.reason for m in infos})) + ')'
    bones, top, mats = mesh_bones(data)

    def world(m):
        bone = bones.get(m.name.upper(), 0)
        M = mats[bone] if bone < len(mats) else np.eye(4, dtype=np.float32)
        return M

    occl = []
    for m in infos:
        if m.positions is None or m.tris is None or (m.attrs & GEOM_MASK) != 0 or (m.attrs & w3d.FLAG_HIDDEN):
            continue
        if top and m.name.upper() not in top:
            continue
        if m.reason == 'additive/blended fx' or m.cutout:
            continue  # see-through meshes would cast solid occlusion
        M = world(m)
        p = (M[:3, :3] @ m.positions.T).T + M[:3, 3]
        occl.append(p[m.tris])
    if not occl:
        return None, 'no occluders'
    occl = np.concatenate(occl)
    recv = []
    for m in good:
        M = world(m)
        recv.append(((M[:3, :3] @ m.positions.T).T + M[:3, 3], (M[:3, :3] @ m.normals.T).T))
    aos = baker.occlusion(occl, recv)
    out, last, n = [], 0, 0
    patched = {}
    for (_, nrm), m, ao in zip(recv, good, aos):
        # surfaces facing the sky (ground pads, courtyards, flat roofs) get the game's sun from above,
        # so occlusion from the full hemisphere over-darkens them; their large triangles also smear a
        # dark wall-foot corner over the whole face. Soften occlusion and raise the floor with facing.
        up = np.clip(nrm[:, 2] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-6), 0.0, 1.0)
        s = strength * (1.0 - UP_SOFTEN * up)
        floor = min_light + (UP_FLOOR - min_light) * up
        c = 1.0 - s * (1.0 - np.power(ao, gamma))
        patched[m.b] = np.maximum(np.clip(c, 0.0, 1.0), floor).astype(np.float32)
    for cid, cb, ce, sub in w3d._chunks(data, 0, len(data)):
        if cid == MESH and cb in patched:
            info = next(m for m in good if m.b == cb)
            new, ok = patch_mesh(data, info, patched[cb])
            out.append(new); n += ok
        else:
            out.append(data[cb - 8:ce])
    mean = float(np.mean(np.concatenate(list(patched.values()))))
    return b''.join(out), f'{n} meshes, mean light {mean:.2f}'


def model_entries(pattern):
    """(archive, name, offset, size) for every .w3d in the game, first archive wins (ZH before base)."""
    seen = {}
    for a in ARCHIVES:
        path = os.path.join(GAME_DIR, a)
        if not os.path.exists(path):
            continue
        for name, off, size in entries(path):
            low = name.lower()
            if not low.endswith('.w3d'):
                continue
            base = low.replace('\\', '/').rsplit('/', 1)[-1]
            if base in seen or (pattern and not re.search(pattern, base)):
                continue
            seen[base] = (path, name, off, size)
    return list(seen.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='output directory (art/w3d/... tree, pack with bigpack.py)')
    ap.add_argument('--strength', type=float, default=0.85)
    ap.add_argument('--gamma', type=float, default=1.3)
    ap.add_argument('--filter', default=None, help='regex on file name, e.g. "^av|^ub"')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', default='0/1', help='i/n: process every n-th model starting at i (run n in parallel)')
    ap.add_argument('--dirs', type=int, default=96)
    ap.add_argument('--res', type=int, default=512)
    args = ap.parse_args()
    ctx = moderngl.create_standalone_context()
    baker = Baker(ctx, args.dirs, args.res)
    todo = model_entries(args.filter)
    if args.limit:
        todo = todo[:args.limit]
    si, sn = map(int, args.shard.split('/'))
    todo = todo[si::sn]
    t0, ok, skipped = time.time(), 0, {}
    for i, (arch, name, off, size) in enumerate(todo):
        with open(arch, 'rb') as f:
            f.seek(off); data = f.read(size)
        try:
            new, msg = bake_file(baker, data, args.strength, args.gamma)
        except Exception as ex:  # keep going: a broken or odd file must not stop the batch
            new, msg = None, f'error {ex!r}'
        if new is None:
            skipped[msg.split(' (')[0]] = skipped.get(msg.split(' (')[0], 0) + 1
            continue
        rel = name.replace('\\', '/')
        dst = os.path.join(args.out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, 'wb') as f:
            f.write(new)
        ok += 1
        if ok % 100 == 0 or len(todo) < 20:
            print(f'[{i + 1}/{len(todo)}] {rel}: {msg}  ({time.time() - t0:.0f}s)', flush=True)
    print(f'baked {ok} of {len(todo)} models in {time.time() - t0:.0f}s; skipped: {skipped}')


if __name__ == '__main__':
    main()
