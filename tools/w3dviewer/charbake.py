"""Smooth infantry and other skinned characters (W3D skins) with curved PN triangles.

A skin stores every vertex in the space of its one bone (W3D skins are single-bone). Per skin mesh:
  1. put the vertices in the bind pose (skeleton base pose, read from the HLOD's _SKL file),
  2. weld by position, give every position the area-weighted face normal, mark creases
     (dihedral angle above CREASE degrees, open edges) as straight edges,
  3. split each triangle into L x L and lift the new points onto the PN surface (Vlachos 2001)
     by PN_STRENGTH; original corners never move, edge points depend only on the edge, so
     neighbours agree and nothing cracks,
  4. give each new point the bone of its heaviest source corner (ties: the corner with the lower
     welded id, the same on both sides of an edge) and move it back into that bone's space.

    python charbake.py --out DIR --filter REGEX [--level 3] [--strength 1.0]
"""
import argparse
import os
import struct

import numpy as np

import geobake
import w3d
from aobake import model_entries, MeshInfo
from assets import Assets
from geobake import MeshData, subdivide, unit
from smoothbake import pn_controls, pn_eval

INFLUENCES = 0x0E
CREASE = 60.0
SMOOTH_SHADING = True
SKIP_MESH = ('MUZZLE', 'FX', 'PARACHUTE', 'FLAG', 'NET')
geobake.SUPPORTED.add(INFLUENCES)


def skeleton(data, assets):
    """Bind-pose bone matrices of a model (its own pivots, or the _SKL file named by its HLOD)."""
    m = w3d.load(data)
    if not m.pivots and m.hierarchy_name:
        sk = assets.read(m.hierarchy_name.lower() + '.w3d')
        if sk is None:
            return None
        m.use_hierarchy(w3d.load(sk))
    if not m.pivots:
        return None
    return np.array(m.bone_matrices(), np.float64)


def smooth_skin(md, mats, level, strength):
    g = {cid: (cb, ce) for cid, cb, ce, _ in md.chunks}
    cb, ce = g[INFLUENCES]
    infl = np.frombuffer(md.data, '<u2', (ce - cb) // 2, cb).reshape(-1, 4)[:, 0].astype(np.int64)
    infl = np.clip(infl, 0, len(mats) - 1)
    P, N, T = md.P, md.N, md.T
    M = mats[infl]
    X = np.einsum('vij,vj->vi', M[:, :3, :3], P) + M[:, :3, 3]          # bind-pose positions
    NX = unit(np.einsum('vij,vj->vi', M[:, :3, :3], N))
    _, cp = np.unique(np.round(X / 1e-3).astype(np.int64), axis=0, return_inverse=True)
    cp = cp.reshape(-1)
    nT = len(T)
    a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    cr = np.cross(b - a, c - a)
    area = np.linalg.norm(cr, axis=1)
    fn = unit(cr)
    pos_n = np.zeros((cp.max() + 1, 3))
    np.add.at(pos_n, cp[T].reshape(-1), np.repeat(fn * area[:, None], 3, 0))
    pos_n = unit(pos_n)
    edges = {}
    for t in range(nT):
        for k in range(3):
            u, v = cp[T[t, k]], cp[T[t, (k + 1) % 3]]
            edges.setdefault((min(u, v), max(u, v)), []).append(t)
    cos_c = np.cos(np.radians(CREASE))
    # shading normal per corner: faces around the position within CREASE of this face (smoothing groups)
    by_pos = {}
    for t in range(nT):
        for k in range(3):
            by_pos.setdefault(cp[T[t, k]], []).append(t)
    cnorm = np.zeros((nT, 3, 3))
    for t in range(nT):
        for k in range(3):
            fs = np.array(by_pos[cp[T[t, k]]])
            fs = fs[fn[fs] @ fn[t] > cos_c]
            cnorm[t, k] = unit((fn[fs] * area[fs, None]).sum(0)) if SMOOTH_SHADING else NX[T[t, k]]
    curved = {e: len(fs) == 2 and fn[fs[0]] @ fn[fs[1]] > cos_c for e, fs in edges.items()}

    # A vertex follows one bone: a point inside a triangle whose corners follow different bones
    # would leave the triangle when the joint bends. Such triangles keep their corners and only
    # take the points of their single-bone edge (fanned from the opposite corner).
    bone_of = {}
    for v in range(len(P)):
        bone_of.setdefault(cp[v], set()).add(infl[v])
    one_bone = {q: len(bs) == 1 for q, bs in bone_of.items()}
    bary, small = subdivide(np.zeros((1, 3), int), level)
    newX, newN, src, vsrc, vw, tris, parent = [], [], [], [], [], [], []
    for t in range(nT):
        tri = T[t]
        q = cp[tri]
        ek = [(min(q[k], q[(k + 1) % 3]), max(q[k], q[(k + 1) % 3])) for k in range(3)]
        ctrl = pn_controls(X[tri], pos_n[q], [curved[e] for e in ek])
        b = infl[tri]
        same = [b[k] == b[(k + 1) % 3] and one_bone[q[k]] and one_bone[q[(k + 1) % 3]] for k in range(3)]
        if all(same):
            pts, sm = bary, small
        elif any(same):
            k = same.index(True)
            ring = [np.eye(3)[(k + 2) % 3]]          # opposite corner, then along edge k
            for s in range(level + 1):
                w = np.zeros(3); w[k] = 1 - s / level; w[(k + 1) % 3] = s / level
                ring.append(w)
            pts = np.array(ring)
            sm = np.array([(0, i, i + 1) for i in range(1, level + 1)])
        else:
            pts, sm = np.eye(3), np.array([[0, 1, 2]])
        base = len(newX)
        for w in pts:
            p = w @ X[tri]
            if (w > 1e-9).sum() > 1:
                p = p + strength * (pn_eval(ctrl, w) - p)
            newX.append(p)
            newN.append(unit(w @ cnorm[t]))
            top = np.flatnonzero(w > w.max() - 1e-6)
            src.append(tri[top[np.argmin(q[top])]])
            vsrc.append(tri)
            vw.append(w)
        tris.append(sm + base)
        parent += [t] * len(sm)
    newX, newN, src = np.array(newX), np.array(newN), np.array(src)
    Mi = np.linalg.inv(mats[infl[src]])
    loc = np.einsum('vij,vj->vi', Mi[:, :3, :3], newX) + Mi[:, :3, 3]
    nloc = unit(np.einsum('vij,vj->vi', Mi[:, :3, :3], newN))
    return dict(P=loc, N=nloc, T=np.concatenate(tris).astype(np.int64), parent=np.array(parent),
                vsrc=np.array(vsrc), vw=np.array(vw), infl_src=src, shade_P=newX, keep_bbox=True)


def write_skin(md, r):
    """geobake.write_mesh plus the influences chunk (each new vertex copies its source record)."""
    out = geobake.write_mesh(md, r)
    # write_mesh copied the old influences / header bbox / shade indices: patch those chunks
    body = out[8:]
    parts = []
    for cid, cb, ce, sub in w3d._chunks(body, 0, len(body)):
        chunk_body = body[cb:ce]
        if cid == INFLUENCES:
            rows = np.frombuffer(chunk_body, '<u2').reshape(-1, 4)
            g = {c: (b, e) for c, b, e, _ in md.chunks}
            ob, oe = g[INFLUENCES]
            orig = np.frombuffer(md.data, '<u2', (oe - ob) // 2, ob).reshape(-1, 4)
            chunk_body = orig[r['infl_src']].astype('<u2').tobytes()
            del rows
        elif cid == geobake.HEADER3 and r.get('keep_bbox'):
            h = bytearray(chunk_body)
            h[76:116] = md.header[76:116]
            chunk_body = bytes(h)
        elif cid == geobake.SHADE_IDX:
            key = np.round(r['shade_P'] / geobake.QUANT).astype(np.int64)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            chunk_body = first[inv.reshape(-1)].astype('<u4').tobytes()
        parts.append(geobake.chunk(cid, chunk_body, sub))
    return geobake.chunk(0x00, b''.join(parts), True)


def bake(data, assets, level=3, strength=1.0):
    mats = skeleton(data, assets)
    if mats is None:
        return None, []
    out, stats = [], []
    for cid, cb, ce, sub in w3d._chunks(data, 0, len(data)):
        if cid == 0x00:
            md = MeshData(data, cb, ce)
            info = MeshInfo(data, cb, ce)
            short = info.name.split('.')[-1].upper()
            skin = (md.attrs & w3d.GEOMETRY_TYPE_MASK) == w3d.GEOMETRY_TYPE_SKIN
            if (skin and not md.unsupported and len(md.T) and not info.cutout and not short.startswith(SKIP_MESH)
                    and info.reason in (None, 'not a normal mesh', 'house colour mesh')):
                r = smooth_skin(md, mats, level, strength)
                out.append(write_skin(md, r))
                stats.append(f'{short}: {len(md.T)}->{len(r["T"])} tris')
                continue
        out.append(data[cb - 8:ce])
    return (b''.join(out) if stats else None), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--filter', required=True)
    ap.add_argument('--level', type=int, default=3)
    ap.add_argument('--strength', type=float, default=1.0)
    a = ap.parse_args()
    assets = Assets()
    for arch, name, off, size in model_entries(a.filter):
        with open(arch, 'rb') as f:
            f.seek(off)
            data = f.read(size)
        new, stats = bake(data, assets, a.level, a.strength)
        print(name, '; '.join(stats) if stats else 'unchanged', flush=True)
        if new:
            dst = os.path.join(a.out, name.replace('\\', '/'))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, 'wb').write(new)


if __name__ == '__main__':
    main()
