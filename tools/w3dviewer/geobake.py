"""Round the cylindrical parts of W3D models (barrels, wheels, drums) with more polygons.

Generals models build round parts as 6-12 sided prisms. This tool finds them and makes them
truly round, leaving the deliberately angular parts (hulls, plates, decals) alone:

1. Faces are grouped into smooth regions (neighbours with a dihedral angle < 50 deg).
2. A region is a cylinder when all its face normals are perpendicular to one axis
   (smallest singular vector of the normals) and they fan out over >= 100 deg around it.
3. Every mesh that contains a cylinder is subdivided (each triangle -> level^2 triangles, all
   attributes interpolated), then every point lying on the polygonal prism (side or cap) is pushed
   radially onto the true circle. The push depends only on the point's position, so triangles
   that share an edge always move it identically: no cracks.
4. Points of cylinder-side triangles get radial (smooth) normals.

Meshes without cylinders are copied unchanged. Run aobake.py on the output afterwards.

    python geobake.py --out DIR --filter '^avcrusader' [--level 4]
"""
import argparse
import os
import re
import struct

import numpy as np

import w3d
from aobake import model_entries, chunk, MeshInfo, mesh_bones

HEADER3, VERTICES, NORMALS, TRIANGLES, SHADE_IDX = 0x1F, 0x02, 0x03, 0x20, 0x22
MATERIAL_PASS, VMAT_IDS, SHADER_IDS, DCG, TEX_STAGE, TEX_IDS, STAGE_UV = 0x38, 0x39, 0x3A, 0x3B, 0x48, 0x49, 0x4A
AABTREE = 0x90  # bounding-box tree for ray picking: dropped on rewrite, the engine then ray-casts brute force
SUPPORTED = {AABTREE, HEADER3, VERTICES, NORMALS, TRIANGLES, SHADE_IDX, 0x28, 0x29, 0x2A, 0x30, MATERIAL_PASS, 0x0C}
QUANT = 1e-3


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class Cylinder:
    def __init__(self, axis, origin, corners_theta, z_range, basis):
        self.axis, self.origin, self.z_range, self.basis = axis, origin, z_range, basis
        self.theta = np.sort(corners_theta)          # angles of the prism's edges
        if len(self.theta):
            gaps = np.diff(np.r_[self.theta, self.theta[0] + 2 * np.pi])
            self.closed = gaps.max() < np.radians(100)    # full ring (no big open gap)

    def local(self, p):
        d = p - self.origin
        z = d @ self.axis
        x, y = d @ self.basis[0], d @ self.basis[1]
        return np.arctan2(y, x), np.hypot(x, y), z

    def scale(self, theta):
        """Factor that moves a point on the polygon at angle theta onto the circumscribed circle
        through the corners, and the facet half-width. NaN where theta is outside an open arc."""
        t = self.theta
        ext = np.r_[t, t[0] + 2 * np.pi] if self.closed else t
        th = np.where(theta < ext[0], theta + 2 * np.pi, theta) if self.closed else theta
        i = np.clip(np.searchsorted(ext, th) - 1, 0, len(ext) - 2)
        a, b = ext[i], ext[i + 1]
        inside = (th >= a - 1e-6) & (th <= b + 1e-6)
        half, mid = (b - a) / 2, (a + b) / 2
        k = np.cos(th - mid) / np.cos(half)
        return np.where(inside & (half < np.radians(50)), k, np.nan)

    def push(self, p, tol):
        """Move points of the prism surface (sides and caps) onto the round shape."""
        theta, r, z = self.local(p)
        k = self.scale(theta)
        ok = ~np.isnan(k) & (z >= self.z_range[0] - tol) & (z <= self.z_range[1] + tol) & (r > tol)
        # radius of the polygon (prism side) at this angle and height: corners lie on radius R(z)
        rpoly = self.r_corner(z) / np.where(np.isnan(k), 1, k)
        inside = ok & (r <= rpoly + tol)
        out = p.copy()
        n = max(len(self.theta), 3)
        c = np.sqrt(n * np.sin(2 * np.pi / n) / (2 * np.pi)) if n < 6 else 1.0  # same area as the polygon
        kk = np.where(np.isnan(k), 1, k) * c
        # full push on the prism side, fading out towards the axis so painted hubs/caps keep their shape
        rel = np.clip(r / np.maximum(rpoly, 1e-9), 0, 1)
        f = np.where(inside, 1 + (kk - 1) * rel ** 6, 1.0)
        radial = p - self.origin - np.outer((p - self.origin) @ self.axis, self.axis)
        out += radial * (f - 1)[:, None]
        return out, inside

    def r_corner(self, z):
        zs, rs = self.ring_z, self.ring_r
        return np.interp(z, zs, rs)


def find_cylinders(P, T, smooth_angle=62.0, min_faces=5, barrel=False):
    """Return list of (Cylinder, face mask) for the mesh."""
    _, pid = np.unique(np.round(P / QUANT).astype(np.int64), axis=0, return_inverse=True)
    pid = pid.reshape(-1)
    cp = pid[T]
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2
    n = unit(cross)
    # face adjacency through shared welded edges with small dihedral angle
    edges = {}
    for t in range(len(T)):
        if area[t] < 1e-9:
            continue
        for k in range(3):
            e = tuple(sorted((cp[t, k], cp[t, (k + 1) % 3])))
            edges.setdefault(e, []).append(t)
    parent = list(range(len(T)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    cosl = np.cos(np.radians(smooth_angle))
    for fs in edges.values():
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                d = n[fs[i]] @ n[fs[j]]
                if d >= cosl:  # smooth or coplanar (flat regions are rejected later by the ring test)
                    parent[find(fs[i])] = find(fs[j])
    groups = {}
    if barrel:
        # gun barrels are often square boxes: take every face parallel to the long axis
        V = P - P.mean(0)
        long_axis = np.linalg.svd(V, full_matrices=False)[2][0]
        groups[0] = [t for t in range(len(T)) if area[t] > 1e-9 and abs(n[t] @ long_axis) < 0.12]
    else:
      for t in range(len(T)):
        groups.setdefault(find(t), []).append(t)
    out = []
    for faces in groups.values():
        faces = np.array(faces)
        if len(faces) < min_faces:
            continue
        N = n[faces] * np.sqrt(area[faces])[:, None]
        _, s, vt = np.linalg.svd(N, full_matrices=False)
        axis = vt[-1]
        if np.abs(n[faces] @ axis).max() > 0.12:
            continue  # not perpendicular to one axis -> not a cylinder (or a cone)
        b0 = unit(np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0]))
        b1 = np.cross(axis, b0)
        ang = np.arctan2(n[faces] @ b1, n[faces] @ b0)
        if not barrel and np.ptp(np.unwrap(np.sort(ang))) < np.radians(100):
            continue  # too little of a ring to be worth rounding
        verts = np.unique(T[faces].reshape(-1))
        V = P[verts]
        # axis position: least-squares centre of the ring in the plane perpendicular to the axis
        xy = np.stack([V @ b0, V @ b1], 1)
        A = np.c_[2 * xy, np.ones(len(xy))]
        sol, *_ = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)
        origin = sol[0] * b0 + sol[1] * b1 + (V @ axis).mean() * axis
        cyl = Cylinder(axis, origin, [], (0, 0), (b0, b1))
        th, r, z = cyl.local(V)
        if not barrel and (r.max() - r.min()) > 0.15 * r.max():
            continue  # points not on one circle (e.g. a track loop): not a cylinder
        # corner angles: cluster vertex angles (prism edges)
        ths = np.sort(th)
        clusters = [[ths[0]]]
        for x in ths[1:]:
            (clusters[-1].append(x) if x - clusters[-1][-1] < np.radians(2) else clusters.append([x]))
        if len(clusters) > 1 and (ths[0] + 2 * np.pi) - clusters[-1][-1] < np.radians(2):
            clusters[0] = clusters.pop() + clusters[0]
        corners = np.array([np.angle(np.exp(1j * np.array(cl)).mean()) for cl in clusters])
        if len(corners) < 4 or len(corners) > 24:
            continue
        cyl = Cylinder(axis, origin, corners, (z.min(), z.max()), (b0, b1))
        # radius per height ring (tapered barrels): corners only, grouped by z
        zr = {}
        for zi, ri in zip(np.round(z, 2), r):
            zr.setdefault(zi, []).append(ri)
        cyl.ring_z = np.array(sorted(zr))
        cyl.ring_r = np.array([np.max(zr[k]) for k in cyl.ring_z])
        out.append((cyl, faces))
    return out


def subdivide(T, level):
    """Barycentric weights (G,3) and local triangles for `level` segments per edge."""
    pts, idx = [], {}
    for i in range(level + 1):
        for j in range(level + 1 - i):
            idx[(i, j)] = len(pts)
            pts.append((level - i - j, i, j))
    small = []
    for i in range(level):
        for j in range(level - i):
            small.append((idx[(i, j)], idx[(i + 1, j)], idx[(i, j + 1)]))
            if i + j < level - 1:
                small.append((idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]))
    return np.array(pts, np.float64) / level, np.array(small)


class MeshData:
    def __init__(self, data, b, e):
        self.chunks = list(w3d._chunks(data, b, e))
        self.data = data
        g = {cid: (cb, ce) for cid, cb, ce, _ in self.chunks}
        cb, ce = g[HEADER3]
        self.header = bytearray(data[cb:ce])
        self.attrs = struct.unpack_from('<I', data, cb + 4)[0]
        self.P = np.frombuffer(data, '<f4', (g[VERTICES][1] - g[VERTICES][0]) // 4, g[VERTICES][0]).reshape(-1, 3).astype(np.float64)
        self.N = np.frombuffer(data, '<f4', (g[NORMALS][1] - g[NORMALS][0]) // 4, g[NORMALS][0]).reshape(-1, 3).astype(np.float64)
        raw = np.frombuffer(data, '<u4', (g[TRIANGLES][1] - g[TRIANGLES][0]) // 4, g[TRIANGLES][0]).reshape(-1, 8)
        self.T, self.tri_attr = raw[:, :3].astype(np.int64), raw[:, 3].copy()
        self.unsupported = [cid for cid, *_ in self.chunks if cid not in SUPPORTED]


def rebuild_mesh(md, level):
    P, N, T = md.P, md.N, md.T
    name = w3d._cstr(md.header[8:24]).upper()
    cyls = find_cylinders(P, T, barrel=name.startswith('BARREL'))
    if not cyls:
        return None, 0
    bary, small = subdivide(T, level)
    G = len(bary)
    # per-vertex attributes found in the material pass (UVs per stage, DCG)
    newP = np.einsum('gk,tkc->tgc', bary, P[T]).reshape(-1, 3)
    newN = np.einsum('gk,tkc->tgc', bary, N[T]).reshape(-1, 3)
    src_tri = np.repeat(np.arange(len(T)), G)
    tol = 1e-3 + 1e-3 * np.ptp(P, 0).max()
    side = np.zeros(len(T), bool)
    for cyl, faces in cyls:
        side[faces] = True
        newP, moved = cyl.push(newP, tol)
        on_side = side[src_tri] & moved
        radial = newP - cyl.origin - np.outer((newP - cyl.origin) @ cyl.axis, cyl.axis)
        newN = np.where(on_side[:, None], unit(radial), newN)
        side[:] = False
    newN = unit(newN)
    newT = (small[None] + (np.arange(len(T)) * G)[:, None, None]).reshape(-1, 3)
    parent = np.repeat(np.arange(len(T)), len(small))
    # weld identical vertices (same pos/normal/uv) to keep the count sane
    vsrc = T[src_tri]
    vw = np.tile(bary, (len(T), 1))
    return dict(P=newP, N=newN, T=newT, parent=parent, vsrc=vsrc, vw=vw), len(cyls)


def identity(md):
    n = len(md.P)
    return dict(P=md.P.copy(), N=md.N.copy(), T=md.T.copy(), parent=np.arange(len(md.T)),
                vsrc=np.repeat(np.arange(n)[:, None], 3, 1), vw=np.tile([1.0, 0, 0], (n, 1)))


def barycentric(q, a, b, c):
    v0, v1, v2 = b - a, c - a, q - a
    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-12:
        return np.array([1.0, 0, 0])
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.array([1 - v - w, v, w])


def add_bevels(r, width, min_angle=30.0, max_angle=120.0, min_len=0.0):
    """Add a thin bevel strip along every convex hard edge.

    The strip lies in the plane through the edge whose normal is the average of the two face
    normals, extending `width` to both sides. That plane only touches the solid along the edge,
    so the strip sits just outside both faces: no z-fighting and no change to the faces themselves.
    Lit with the averaged normal it reads like a chamfer catching the light.
    Returns the number of bevelled edges."""
    P, N, T = r['P'], r['N'], r['T']
    _, pid = np.unique(np.round(P / QUANT).astype(np.int64), axis=0, return_inverse=True)
    pid = pid.reshape(-1)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    fn = unit(cross)
    edges = {}
    for t in range(len(T)):
        if area[t] < 1e-9:
            continue
        for k in range(3):
            i, j = T[t, k], T[t, (k + 1) % 3]
            key = tuple(sorted((pid[i], pid[j])))
            edges.setdefault(key, []).append((t, i, j, T[t, (k + 2) % 3]))
    cmin, cmax = np.cos(np.radians(min_angle)), np.cos(np.radians(max_angle))
    newP, newN, newT, par, vs, vw = [], [], [], [], [], []
    base = len(P)
    for key, uses in edges.items():
        if len(uses) != 2:
            continue
        (tA, iA, jA, kA), (tB, iB, jB, kB) = uses
        nA, nB = fn[tA], fn[tB]
        cosang = nA @ nB
        if not (cmax <= cosang <= cmin):
            continue
        pa, pb = P[iA], P[jA]
        if np.linalg.norm(pb - pa) < max(min_len, 4 * width):
            continue
        if nA @ (P[kB] - pa) > -1e-6 * np.linalg.norm(P[kB] - pa) - 1e-9:
            continue  # concave (or flat) edge
        nb = unit(nA + nB)
        d = unit(pb - pa)
        t = unit(np.cross(d, nb))
        uA = (P[kA] - pa) - ((P[kA] - pa) @ d) * d
        sideA = 1.0 if t @ uA > 0 else -1.0
        # the corners of face B in the same order (B's i/j are swapped relative to A's)
        jB_at_pa = iB if pid[iB] == pid[iA] else jB
        jB_at_pb = jB if jB_at_pa == iB else iB
        if np.allclose(N[iA], N[jB_at_pa], atol=0.05) and np.allclose(N[jA], N[jB_at_pb], atol=0.05):
            continue  # authored as a smooth edge (shared normals): bevelling would facet it
        for sgn, (ia, ib), tri in ((sideA, (iA, jA), tA), (-sideA, (jB_at_pa, jB_at_pb), tB)):
            o = base + len(newP)
            for src in (ia, ib):
                newP.append(P[src]); newN.append(nb); vs.append(r['vsrc'][src]); vw.append(r['vw'][src])
            # inward direction on this face: texture for the strip's outer edge is taken `width`
            # inside the face, so the strip mirrors the neighbouring texture instead of smearing
            # the single texel row along the edge
            fc = T[tri]
            corner3 = fc[[x not in (ia, ib) for x in fc]][0]
            inward = (P[corner3] - P[ia]) - ((P[corner3] - P[ia]) @ d) * d
            inward = unit(inward)
            for src in (ia, ib):
                newP.append(P[src] + sgn * width * t); newN.append(nb)
                q = P[src] + inward * width
                w3 = barycentric(q, P[fc[0]], P[fc[1]], P[fc[2]])
                src_ids = r['vsrc'][fc].reshape(-1)                  # 3 corners x K sources
                src_w = (r['vw'][fc] * w3[:, None]).reshape(-1)
                vs.append(src_ids); vw.append(src_w)
            quad = [(o, o + 1, o + 3), (o, o + 3, o + 2)]
            for q in quad:
                q0, q1, q2 = (np.array(newP[x - base]) for x in q)
                if np.cross(q1 - q0, q2 - q0) @ nb < 0:
                    q = (q[0], q[2], q[1])
                newT.append(q); par.append(r['parent'][tri])
    if not newT:
        return 0
    r['P'] = np.vstack([P, newP]); r['N'] = np.vstack([N, newN]); r['T'] = np.vstack([T, newT])
    r['parent'] = np.r_[r['parent'], par]
    K = max(r['vsrc'].shape[1], max(len(x) for x in vs))
    def pad(rows, fill):
        return np.array([np.r_[x, np.full(K - len(x), fill)] for x in rows])
    r['vsrc'] = np.vstack([pad(list(r['vsrc']), 0).astype(np.int64), pad(vs, 0).astype(np.int64)])
    r['vw'] = np.vstack([pad(list(r['vw']), 0.0), pad(vw, 0.0)])
    return len(newT) // 4


def interp_vertex_array(arr, r):
    """Per-vertex array (V,k) -> per-new-vertex values (weighted sum of up to 3 source vertices)."""
    return np.einsum('vk,vkc->vc', r['vw'], arr[r['vsrc']].astype(np.float64))


def write_mesh(md, r):
    data = md.data
    P, N, T, parent = r['P'], r['N'], r['T'], r['parent']
    nv, nt = len(P), len(T)
    out = []
    for cid, cb, ce, sub in md.chunks:
        if cid == HEADER3:
            h = md.header
            struct.pack_into('<II', h, 40, nt, nv)
            mn, mx = P.min(0), P.max(0)
            c = (mn + mx) / 2
            struct.pack_into('<3f3f3ff', h, 76, *mn, *mx, *c, float(np.linalg.norm(P - c, axis=1).max()))
            out.append(chunk(cid, bytes(h), False))
        elif cid == VERTICES:
            out.append(chunk(cid, P.astype('<f4').tobytes(), False))
        elif cid == NORMALS:
            out.append(chunk(cid, N.astype('<f4').tobytes(), False))
        elif cid == TRIANGLES:
            a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
            fn = unit(np.cross(b - a, c - a))
            dist = (fn * a).sum(1)
            raw = np.zeros((nt, 8), '<u4')
            raw[:, :3] = T
            raw[:, 3] = md.tri_attr[parent]
            raw[:, 4:8] = np.c_[fn, dist].astype('<f4').view('<u4')
            out.append(chunk(cid, raw.tobytes(), False))
        elif cid == SHADE_IDX:
            _, first = np.unique(np.round(P / QUANT).astype(np.int64), axis=0, return_index=True)
            _, inv = np.unique(np.round(P / QUANT).astype(np.int64), axis=0, return_inverse=True)
            out.append(chunk(cid, first[inv.reshape(-1)].astype('<u4').tobytes(), False))
        elif cid == MATERIAL_PASS:
            parts = []
            for c2, b2, e2, s2 in w3d._chunks(data, cb, ce):
                body = data[b2:e2]
                if c2 in (VMAT_IDS,) and len(body) > 4:
                    body = np.frombuffer(body, '<u4')[r['vsrc'][:, 0]].astype('<u4').tobytes()
                elif c2 in (SHADER_IDS,) and len(body) > 4:
                    body = np.frombuffer(body, '<u4')[parent].astype('<u4').tobytes()
                elif c2 == DCG:
                    rgba = np.frombuffer(body, 'u1').reshape(-1, 4)
                    body = np.clip(np.round(interp_vertex_array(rgba, r)), 0, 255).astype('u1').tobytes()
                elif c2 == TEX_STAGE:
                    sp = []
                    for c3, b3, e3, s3 in w3d._chunks(data, b2, e2):
                        b = data[b3:e3]
                        if c3 == TEX_IDS and len(b) > 4:
                            b = np.frombuffer(b, '<u4')[parent].astype('<u4').tobytes()
                        elif c3 == STAGE_UV:
                            uv = np.frombuffer(b, '<f4').reshape(-1, 2)
                            b = interp_vertex_array(uv, r).astype('<f4').tobytes()
                        sp.append(chunk(c3, b, s3))
                    body = b''.join(sp)
                parts.append(chunk(c2, body, s2))
            out.append(chunk(cid, b''.join(parts), True))
        elif cid == AABTREE:
            continue  # its polygon indices no longer match
        else:
            out.append(chunk(cid, data[cb:ce], sub))
    return chunk(0x00, b''.join(out), True)


def model_radius(data):
    pts = []
    bones, _, mats = mesh_bones(data)
    for cid, cb, ce, _ in w3d._chunks(data, 0, len(data)):
        if cid == 0x00:
            m = MeshInfo(data, cb, ce)
            if m.positions is not None and m.reason is None:
                M = mats[bones.get(m.name.upper(), 0)] if mats else np.eye(4)
                pts.append((M[:3, :3] @ m.positions.T).T + M[:3, 3])
    if not pts:
        return 0.0
    p = np.concatenate(pts)
    return float(np.linalg.norm(p.max(0) - p.min(0)) / 2)


def bake_file(data, level, bevel=0.0, cylinders=True):
    """bevel: strip width as a fraction of the model radius (0 = off)."""
    out, stats = [], []
    width = bevel * model_radius(data) if bevel else 0.0
    for cid, cb, ce, sub in w3d._chunks(data, 0, len(data)):
        if cid == 0x00:
            md = MeshData(data, cb, ce)
            info = MeshInfo(data, cb, ce)
            if info.reason is None and not info.cutout and not md.unsupported and len(md.T):
                tread = w3d._cstr(md.header[8:24]).upper().startswith('TREAD')  # scrolling track textures
                r, ncyl = rebuild_mesh(md, level) if cylinders and not tread else (None, 0)
                r = r or identity(md)
                nbev = add_bevels(r, width) if width > 0 and not tread else 0
                if ncyl or nbev:
                    out.append(write_mesh(md, r))
                    name = w3d._cstr(md.header[8:24])
                    stats.append(f'{name}: {ncyl} cyl, {nbev} bevels, {len(md.T)}->{len(r["T"])} tris')
                    continue
        out.append(data[cb - 8:ce])
    return (b''.join(out) if stats else None), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--filter', required=True)
    ap.add_argument('--level', type=int, default=4)
    ap.add_argument('--bevel', type=float, default=0.0, help='bevel width as fraction of model radius, e.g. 0.012')
    ap.add_argument('--no-cylinders', action='store_true')
    args = ap.parse_args()
    for arch, name, off, size in model_entries(args.filter):
        with open(arch, 'rb') as f:
            f.seek(off); data = f.read(size)
        new, stats = bake_file(data, args.level, args.bevel, not args.no_cylinders)
        print(name, '; '.join(stats) if stats else 'no cylinders')
        if new:
            dst = os.path.join(args.out, name.replace('\\', '/'))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, 'wb').write(new)


if __name__ == '__main__':
    main()
