"""Smooth the round and curved parts of W3D models with local refinement (successor of
geobake.rebuild_mesh for the meshes it handles; tracks, wheels and bevels still come from geobake).

Per mesh (survey.analyse_geometry finds the parts):
  cylinder   pushed onto the true circle (geobake.Cylinder), radial normals
  cone       same, with the cone's own axis and ring radii
  dome       pushed onto the fitted sphere, radial normals
  free       curved PN triangles (Vlachos 2001) over region-smoothed normals
Only "candidate" faces (those parts) are subdivided, with L segments per edge (L = 2 or 3 from the
part's size). A neighbouring face that shares a refined edge gets the same edge points and is
fanned from its centroid, so there are no T-junctions or cracks. Points move only:
  - interior points of candidate faces,
  - points on edges of candidate faces (decided per edge, so both sides agree),
original corners never move.

    python smoothbake.py --out DIR --filter REGEX [--bevel 0.012] [--tracks]
"""
import argparse
import os

import numpy as np

import geobake
import w3d
from aobake import model_entries, mesh_bones, MeshInfo
from geobake import Cylinder, subdivide, unit
from survey import analyse_geometry

# meshes left alone (upper-case short mesh name prefixes): flags, decals, glass, fx
PN_STRENGTH = 0.5   # share of the PN bulge kept: 1 = full PN (turret tops grow), 0 = flat
SKIP_MESH = ('FLAG', 'DECAL', 'GLASS', 'FX', 'MUZZLE', 'LIGHT', 'SHADOW')


_CTX = {}   # per model: bones, mats, overlay sample points (world space)


def overlay_samples(data):
    """World-space points of layer meshes that sit on other surfaces (team colour, decals,
    blended overlays): vertices, edge midpoints and centroids."""
    bones, _, mats = mesh_bones(data)
    pts = []
    for cid, cb, ce, _ in w3d._chunks(data, 0, len(data)):
        if cid != 0x00:
            continue
        info = MeshInfo(data, cb, ce)
        short = info.name.split('.')[-1].upper()
        layer = info.reason in ('house colour mesh', 'additive/blended fx') or info.cutout or 'DECAL' in short
        if not layer or 'FX' in short or 'MUZZLE' in short or info.positions is None or info.tris is None:
            continue
        M = mats[bones.get(info.name.upper(), 0)] if mats else np.eye(4)
        X = info.positions.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
        tri = X[info.tris.astype(np.int64)]
        pts += [X, tri.mean(1), (tri[:, 0] + tri[:, 1]) / 2, (tri[:, 1] + tri[:, 2]) / 2, (tri[:, 2] + tri[:, 0]) / 2]
    return bones, mats, (np.concatenate(pts) if pts else np.zeros((0, 3)))


def covered_faces(P, T, faces, samples, tol):
    """Faces (subset) that have a layer sample point lying on them (within tol of the face)."""
    if not len(samples) or not len(faces):
        return np.zeros(0, np.int64)
    a, b, c = P[T[faces, 0]], P[T[faces, 1]], P[T[faces, 2]]
    n = unit(np.cross(b - a, c - a))
    d = samples[None, :, :] - a[:, None, :]                       # (F,S,3)
    near = np.abs(np.einsum('fsc,fc->fs', d, n)) < tol
    v0, v1 = (b - a)[:, None, :], (c - a)[:, None, :]
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (d * v0).sum(-1), (d * v1).sum(-1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-12, 1e-12, d00 * d11 - d01 * d01)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = (v > -0.05) & (w > -0.05) & (v + w < 1.05)
    return faces[(near & inside).any(1)]


def is_thin_shell(P, T, n, faces):
    """True when most faces of the part have an opposite-facing face close behind them
    (a blade, fin or fender modelled as a thin double-sided sheet)."""
    others = np.setdiff1d(np.arange(len(T)), faces)
    if not len(others):
        return False
    C = P[T].mean(1)
    ext = np.ptp(P[T[faces]].reshape(-1, 3), 0).max()
    d = np.linalg.norm(C[faces][:, None] - C[others][None], axis=2)          # (F,O)
    opp = (n[faces] @ n[others].T) < -0.5
    return np.mean((opp & (d < 0.12 * ext)).any(1)) > 0.5


def bake(data, level, bevel, tracks):
    _CTX.clear()
    _CTX['bones'], _CTX['mats'], _CTX['samples'] = overlay_samples(data)
    return geobake.bake_file(data, level, bevel, True, tracks, False, rebuild=rebuild)


def cone_cylinder(P, T, faces):
    """A geobake Cylinder for a cone region (tapered ring radii)."""
    from survey import unit as u
    a, b, c = P[T[faces, 0]], P[T[faces, 1]], P[T[faces, 2]]
    n = u(np.cross(b - a, c - a))
    w = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    Nc = (n - np.average(n, 0, w)) * np.sqrt(w)[:, None]
    axis = np.linalg.svd(Nc, full_matrices=False)[2][-1]
    b0 = u(np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0]))
    b1 = np.cross(axis, b0)
    V = P[np.unique(T[faces].reshape(-1))]
    # axis line: least squares centre of every height ring, averaged (cones: centres all on the axis)
    xy = np.stack([V @ b0, V @ b1], 1)
    z = V @ axis
    zs = np.round(z, 2)
    centres = []
    for zz in np.unique(zs):
        m = zs == zz
        if m.sum() >= 3:
            A = np.c_[2 * xy[m], np.ones(m.sum())]
            sol, *_ = np.linalg.lstsq(A, (xy[m] ** 2).sum(1), rcond=None)
            centres.append(sol[:2])
    if not centres:
        return None
    cxy = np.mean(centres, 0)
    origin = cxy[0] * b0 + cxy[1] * b1 + z.mean() * axis
    cyl = Cylinder(axis, origin, [], (0, 0), (b0, b1))
    th, r, zz = cyl.local(V)
    ths = np.sort(th)
    clusters = [[ths[0]]]
    for x in ths[1:]:
        (clusters[-1].append(x) if x - clusters[-1][-1] < np.radians(2) else clusters.append([x]))
    if len(clusters) > 1 and (ths[0] + 2 * np.pi) - clusters[-1][-1] < np.radians(2):
        clusters[0] = clusters.pop() + clusters[0]
    corners = np.array([np.angle(np.exp(1j * np.array(cl)).mean()) for cl in clusters])
    if len(corners) < 4 or len(corners) > 32:
        return None
    cyl = Cylinder(axis, origin, corners, (zz.min(), zz.max()), (b0, b1))
    zr = {}
    for zi, ri in zip(np.round(zz, 2), r):
        zr.setdefault(zi, []).append(ri)
    cyl.ring_z = np.array(sorted(zr))
    cyl.ring_r = np.array([np.max(zr[k]) for k in cyl.ring_z])
    return cyl


def sphere_fit(V):
    A = np.c_[2 * V, np.ones(len(V))]
    sol, *_ = np.linalg.lstsq(A, (V ** 2).sum(1), rcond=None)
    c = sol[:3]
    return c, float(np.sqrt(max(sol[3] + c @ c, 1e-12)))


def pn_controls(Pc, Nc, curved):
    """PN control points for one triangle: Pc, Nc (3,3), curved[k] for edge k->k+1."""
    def ep(i, j, k):
        w = (Pc[j] - Pc[i]) @ Nc[i] if curved[k] else 0.0
        return (2 * Pc[i] + Pc[j] - w * Nc[i]) / 3.0
    b210, b120 = ep(0, 1, 0), ep(1, 0, 0)
    b021, b012 = ep(1, 2, 1), ep(2, 1, 1)
    b102, b201 = ep(2, 0, 2), ep(0, 2, 2)
    E = (b210 + b120 + b021 + b012 + b102 + b201) / 6.0
    V = Pc.mean(0)
    return np.stack([Pc[0], Pc[1], Pc[2], b210, b120, b021, b012, b102, b201, E + (E - V) / 2.0])


def pn_eval(ctrl, w):
    u, v, s = w
    basis = np.array([u**3, v**3, s**3, 3*u*u*v, 3*u*v*v, 3*v*v*s, 3*v*s*s, 3*u*s*s, 3*u*u*s, 6*u*v*s])
    return basis @ ctrl


def rebuild(md, level=3):
    """geobake.rebuild_mesh replacement: returns (r dict, number of parts) or (None, 0)."""
    P, N, T = md.P, md.N, md.T
    name = w3d._cstr(md.header[8:24]).upper()
    if name.startswith(SKIP_MESH) or not len(T):
        return None, 0
    g = analyse_geometry(P, T, name)
    n, area, cp, edges = g['n'], g['area'], g['cp'], g['edges']
    nT = len(T)
    region = np.full(nT, -1)             # index into parts
    parts = []                           # dicts: kind, faces, + geometry
    cyls, concave = [], []
    for cyl, faces in g['cyls']:
        mid = P[T[faces]].mean(1) - cyl.origin
        rad = mid - np.outer(mid @ cyl.axis, cyl.axis)
        (concave if np.mean(np.sum(rad * n[faces], 1)) < 0 else cyls).append((cyl, faces))
    for cyl, faces in cyls:
        # outer face of a thin curved shell (a concave twin on the same axis): leave both alone
        if any(abs(cyl.axis @ c2.axis) > 0.98 and
               np.linalg.norm(np.cross(c2.origin - cyl.origin, cyl.axis)) < 0.3 * max(cyl.ring_r.max(), 1e-6)
               for c2, _ in concave):
            continue
        region[faces] = len(parts)
        parts.append(dict(kind='cyl', faces=faces, cyl=cyl))
    for kind, faces in g['regions']:
        p = dict(kind=kind, faces=faces)
        if kind == 'cone':
            p['cyl'] = cone_cylinder(P, T, faces)
            if p['cyl'] is None:
                p['kind'] = 'free'
        elif kind == 'dome':
            V = P[np.unique(T[faces].reshape(-1))]
            p['c'], p['R'] = sphere_fit(V)
            # Points on one or two circles fit a sphere exactly even when the surface is nearly flat
            # (rings, frustums): pushing those onto the sphere raises them. Use curved triangles,
            # which only follow the part's own vertex normals.
            p['kind'] = 'free'
        region[faces] = len(parts)
        parts.append(p)
    for pi_, p in enumerate(parts):
        if len(p['faces']) and is_thin_shell(P, T, n, p['faces']):
            region[p['faces']] = -1
            p['faces'] = p['faces'][:0]
    # faces carrying a team-colour/decal layer stay where they are (moving them would hide the layer)
    pinned = set()
    keep_flat = np.zeros(nT, bool)      # covered by a layer: original triangle kept as is
    if _CTX.get('samples') is not None and len(_CTX['samples']) and (region >= 0).any():
        M = geobake._mesh_matrix(md, _CTX['bones'], _CTX['mats'])
        local = (_CTX['samples'] - M[:3, 3]) @ M[:3, :3]
        tol = 0.02 + 0.01 * np.ptp(P, 0).max()
        near = set(np.nonzero(region >= 0)[0].tolist())
        for e, fs in edges.items():
            if any(region[f] >= 0 for f in fs):
                near.update(fs)
        cov = covered_faces(P, T, np.array(sorted(near), np.int64), local, tol)
        region[cov] = -1
        keep_flat[cov] = True
        for t in cov:
            for k in range(3):
                a_, b_ = cp[t, k], cp[t, (k + 1) % 3]
                pinned.add((a_, b_) if a_ < b_ else (b_, a_))
        for p in parts:
            p['faces'] = p['faces'][region[p['faces']] >= 0]
    if not (region >= 0).any():
        return None, 0
    cand = region >= 0
    ext = np.ptp(P[T[cand].reshape(-1)], 0).max()
    L = min(level, 2 if ext < 1.5 else 3)

    # edge classification: refined if it touches a candidate face; owner part if all its faces in one part
    def ekey(t, k):
        a, b = cp[t, k], cp[t, (k + 1) % 3]
        return (a, b) if a < b else (b, a)
    refined, edge_part, interior = set(), {}, set()
    for e, fs in edges.items():
        rs = {region[f] for f in fs}
        if any(region[f] >= 0 for f in fs):
            refined.add(e)
        cands = [r for r in rs if r >= 0]
        if len(cands) == 1 and e not in pinned:
            edge_part[e] = cands[0]          # moves with this part (rim of a dome/cone/cylinder too)
        if len(fs) == 2 and len(rs) == 1 and cands:
            i0, i1 = fs
            if n[i0] @ n[i1] > np.cos(np.radians(40)):
                interior.add(e)              # smooth edge inside one part: PN may curve it

    # region-smoothed corner normals (same for every face of a part at one welded position)
    smooth_n = {}
    for pi, p in enumerate(parts):
        acc = {}
        for t in p['faces']:
            for k in range(3):
                acc.setdefault(cp[t, k], np.zeros(3))
                acc[cp[t, k]] += n[t] * area[t]
        for q, v in acc.items():
            smooth_n[(pi, q)] = unit(v)

    bary_grid, small_grid = subdivide(np.zeros((1, 3), int), L)
    newP, newN, vsrc, vw, parent, tris, nob = [], [], [], [], [], [], []
    for t in range(nT):
        tri = T[t]
        Pc, Nc = P[tri], N[tri]
        pi = region[t]
        ref = [ekey(t, k) in refined for k in range(3)]
        if pi >= 0:
            pts, small = bary_grid, small_grid
        elif keep_flat[t]:
            pts, small = np.eye(3), np.array([[0, 1, 2]])
        elif any(ref):
            ring = []
            for k in range(3):
                wk = np.zeros(3); wk[k] = 1
                ring.append(wk)
                if ref[k]:
                    for s in range(1, L):
                        w = np.zeros(3); w[k] = 1 - s / L; w[(k + 1) % 3] = s / L
                        ring.append(w)
            pts = np.array(ring + [np.full(3, 1 / 3)])
            c = len(ring)
            small = np.array([(c, i, (i + 1) % c) for i in range(c)])
        else:
            pts, small = np.eye(3), np.array([[0, 1, 2]])
        base = len(newP)
        ctrl = None
        if pi >= 0 and parts[pi]['kind'] == 'free':
            Ns = np.array([smooth_n[(pi, cp[t, k])] for k in range(3)])
            ctrl = pn_controls(Pc, Ns, [ekey(t, k) in interior for k in range(3)])
        for w in pts:
            p = w @ Pc
            nn = w @ Nc
            zero = w < 1e-9
            corner = zero.sum() == 2
            move = None
            if not corner:
                if zero.sum() == 1:             # on edge k (between corners k and k+1)
                    k = int(np.nonzero(zero)[0][0])
                    k = (k + 1) % 3             # zero weight is the opposite corner
                    move = edge_part.get(ekey(t, k))
                    on_interior = ekey(t, k) in interior
                else:
                    move = pi if pi >= 0 else None
                    on_interior = True
            if pi >= 0:
                Ns = np.array([smooth_n[(pi, cp[t, k])] for k in range(3)])
                nn = w @ Ns
            if move is not None:
                part = parts[move]
                if part['kind'] in ('cyl', 'cone'):
                    q, inside = part['cyl'].push(p[None], 1e-3 + 1e-3 * np.ptp(P, 0).max())
                    p = q[0]
                elif part['kind'] == 'dome':
                    d = p - part['c']
                    p = part['c'] + d * part['R'] / max(np.linalg.norm(d), 1e-9)
                elif part['kind'] == 'free' and move == pi and on_interior:
                    p = p + PN_STRENGTH * (pn_eval(ctrl, w) - p)
            if pi >= 0:
                part = parts[pi]
                if part['kind'] in ('cyl', 'cone'):
                    cyl = part['cyl']
                    rad = p - cyl.origin - ((p - cyl.origin) @ cyl.axis) * cyl.axis
                    if part['kind'] == 'cyl' or np.linalg.norm(rad) > 1e-6:
                        if part['kind'] == 'cyl':
                            nn = unit(rad)
                elif part['kind'] == 'dome':
                    d = unit(p - part['c'])
                    nn = d if d @ nn >= 0 else -d
            newP.append(p)
            newN.append(unit(nn))
            vsrc.append(tri)
            vw.append(w)
        tris.append(small + base)
        parent += [t] * len(small)
        nob += [pi >= 0 or (len(pts) > 3)] * len(small)
    r = dict(P=np.array(newP), N=np.array(newN), T=np.concatenate(tris).astype(np.int64),
             parent=np.array(parent), vsrc=np.array(vsrc), vw=np.array(vw), no_bevel=np.array(nob))
    return r, len(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--filter', required=True)
    ap.add_argument('--level', type=int, default=3)
    ap.add_argument('--bevel', type=float, default=0.0)
    ap.add_argument('--tracks', action='store_true')
    a = ap.parse_args()
    for arch, name, off, size in model_entries(a.filter):
        with open(arch, 'rb') as f:
            f.seek(off)
            data = f.read(size)
        new, stats = bake(data, a.level, a.bevel, a.tracks)
        print(name, '; '.join(stats) if stats else 'unchanged', flush=True)
        if new:
            dst = os.path.join(a.out, name.replace('\\', '/'))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, 'wb').write(new)


if __name__ == '__main__':
    main()
