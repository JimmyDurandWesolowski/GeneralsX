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


def _bezier(p0, p1, p2, tau):
    tau = np.asarray(tau)[..., None]
    return (1 - tau) ** 2 * p0 + 2 * tau * (1 - tau) * p1 + tau ** 2 * p2


def track_info(md, samples=6, cut=0.45):
    """Smooth a TREADS* ribbon. Tracks are a strip of flat quads running along the hull; the strip
    bends sharply round the sprockets. The strip has two rails (its long edges, split by Y = width);
    every rail corner is replaced by a quadratic Bezier fillet starting `cut` x the shorter
    neighbouring segment before the corner. Quads are re-cut along their length and attributes are
    interpolated along the original segment, so the scrolling track texture keeps its mapping.
    Works for bent/twisted damaged tracks too. Returns the rebuild dict, or None if not a strip."""
    P, T, N = md.P, md.T, md.N
    if len(T) < 4 or len(T) > 400:
        return None
    _, pid = np.unique(np.round(P / QUANT).astype(np.int64), axis=0, return_inverse=True)
    pid = pid.reshape(-1)
    # width axis: the coordinate whose values split into two well separated groups (the two rails)
    best = None
    for ax in range(3):
        ys = np.sort(np.unique(np.round(P[:, ax], 3)))
        if len(ys) < 2 or np.ptp(P[:, ax]) < 1e-6:
            continue
        g = int(np.argmax(np.diff(ys)))
        ratio = np.diff(ys)[g] / np.ptp(P[:, ax])
        if best is None or ratio > best[0]:
            best = (ratio, ax, (ys[g] + ys[g + 1]) / 2)
    if best is None or best[0] < 0.3:
        return None
    rail = (P[:, best[1]] > best[2]).astype(int)
    # rail chains: consecutive welded points of the same rail joined by a triangle edge
    chains = []
    for r_ in (0, 1):
        adj = {}
        for tri in T:
            for k in range(3):
                a_, b_ = tri[k], tri[(k + 1) % 3]
                if rail[a_] == r_ and rail[b_] == r_ and pid[a_] != pid[b_]:
                    adj.setdefault(pid[a_], set()).add(pid[b_]); adj.setdefault(pid[b_], set()).add(pid[a_])
        if not adj or any(len(v) > 2 for v in adj.values()):
            return None
        ends = [n_ for n_, v in adj.items() if len(v) == 1]
        if len(ends) not in (0, 2):
            return None   # several pieces: leave alone
        chain, prev = [ends[0] if ends else min(adj)], None
        while len(chain) < len(adj):
            nxt = [x for x in adj[chain[-1]] if x != prev]
            if not nxt:
                return None
            prev = chain[-1]; chain.append(nxt[0])
        chains.append(chain)
    if len(chains[0]) != len(chains[1]):
        return None
    closed = all(len(v) == 2 for v in adj.values())
    pos = {}
    for v in range(len(P)):
        pos[pid[v]] = P[v]
    R = [np.array([pos[n_] for n_ in c]) for c in chains]
    m = len(chains[0])
    if closed:   # same start rung and running direction on both rails
        s0 = int(np.argmin(np.linalg.norm(R[1] - R[0][0], axis=1)))
        chains[1], R[1] = chains[1][s0:] + chains[1][:s0], np.roll(R[1], -s0, 0)
        if np.linalg.norm(R[1][1] - R[0][1]) > np.linalg.norm(R[1][-1] - R[0][1]):
            chains[1] = chains[1][:1] + chains[1][1:][::-1]
            R[1] = np.r_[R[1][:1], R[1][1:][::-1]]
    elif np.linalg.norm(R[0][0] - R[1][0]) > np.linalg.norm(R[0][0] - R[1][-1]):
        chains[1], R[1] = chains[1][::-1], R[1][::-1]
    if closed:   # pad with wrap-around rungs so indices k-1, k+1 always exist
        R = [np.r_[Rr[-1:], Rr, Rr[:2]] for Rr in R]
        chains = [c[-1:] + c + c[:2] for c in chains]
        k_range, off = range(1, m + 1), 1
    else:
        k_range, off = range(0, m - 1), 0
    M = len(R[0])
    # cut distance per rung (the same on both rails so the strip stays straight across)
    d = np.zeros(M)
    for k in range(1, M - 1):
        dk = []
        for Rr in R:
            v1, v2 = Rr[k] - Rr[k - 1], Rr[k + 1] - Rr[k]
            l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
            bent = l1 > 1e-6 and l2 > 1e-6 and (v1 @ v2) / (l1 * l2) < np.cos(np.radians(8))
            dk.append(cut * min(l1, l2) if bent else 0.0)
        d[k] = min(dk) if min(dk) > 0 else 0.0

    def mapped(Rr, k, t):
        """Point at parameter t on segment k -> k+1 of a rail (padded index), following the fillets.
        Affine-equivariant, so it can be evaluated on the rail transformed into another mesh's space."""
        L = np.linalg.norm(Rr[k + 1] - Rr[k])
        u = t * L
        if d[k] > 0 and u < d[k]:
            p0 = Rr[k] + d[k] * unit(Rr[k - 1] - Rr[k]); p2 = Rr[k] + d[k] * unit(Rr[k + 1] - Rr[k])
            return _bezier(p0, Rr[k], p2, 0.5 + 0.5 * u / d[k])
        if d[k + 1] > 0 and L - u < d[k + 1]:
            c = k + 1
            p0 = Rr[c] + d[c] * unit(Rr[c - 1] - Rr[c]); p2 = Rr[c] + d[c] * unit(Rr[c + 1] - Rr[c])
            return _bezier(p0, Rr[c], p2, 0.5 - 0.5 * (L - u) / d[c])
        return Rr[k] + t * (Rr[k + 1] - Rr[k])

    rung_of = {}
    for r_ in (0, 1):
        for k, n_ in enumerate(chains[r_][off:off + m]):
            rung_of[n_] = k

    def ts_for(k):
        Lmin = min(np.linalg.norm(Rr[k + 1] - Rr[k]) for Rr in R)
        ts = [0.0, 1.0]
        if d[k] > 0:
            ts += list(d[k] / Lmin * np.arange(1, samples + 1) / samples)
        if d[k + 1] > 0:
            ts += list(1 - d[k + 1] / Lmin * np.arange(1, samples + 1) / samples)
        return np.unique(np.clip(ts, 0, 1))
    return dict(R=R, d=d, m=m, off=off, k_range=k_range, closed=closed, pid=pid, rail=rail,
                rung_of=rung_of, mapped=mapped, ts_for=ts_for)


def round_track(md, info=None):
    """Smooth a TREADS* ribbon (see track_info). Returns the rebuild dict, or None if not a strip."""
    info = info or track_info(md)
    if info is None:
        return None
    P, T, N = md.P, md.T, md.N
    R, m, off, pid, rail, rung_of, mapped = (info[k] for k in ('R', 'm', 'off', 'pid', 'rail', 'rung_of', 'mapped'))
    newP, newN, newT, parent, vsrc, vw = [], [], [], [], [], []
    used = np.zeros(len(T), bool)
    for k in info['k_range']:
        a_rung, b_rung = (k - off) % m, (k + 1 - off) % m
        tris = [t for t in range(len(T)) if {rung_of.get(pid[v], -9) for v in T[t]} == {a_rung, b_rung}]
        if len(tris) != 2:
            return None
        used[tris] = True
        vs = np.unique(T[tris].reshape(-1))
        corner = {}
        for v in vs:
            corner[(rail[v], 0 if rung_of[pid[v]] == a_rung else 1)] = v
        if len(corner) != 4:
            return None
        ts = info['ts_for'](k)
        t0 = T[tris[0]]
        fn = np.cross(P[t0[1]] - P[t0[0]], P[t0[2]] - P[t0[0]])
        base = len(newP)
        for t in ts:
            pts = [mapped(R[r_], k, t) for r_ in (0, 1)]
            eps = 1e-3
            tan = unit(sum(mapped(R[r_], k, min(t + eps, 1)) - mapped(R[r_], k, max(t - eps, 0)) for r_ in (0, 1)))
            across = unit(pts[1] - pts[0])
            for r_ in (0, 1):
                va, vb = corner[(r_, 0)], corner[(r_, 1)]
                n0 = (1 - t) * N[va] + t * N[vb]
                n = unit(np.cross(tan, across))
                newP.append(pts[r_]); newN.append(n if n @ n0 >= 0 else -n)
                vsrc.append([va, vb, vb]); vw.append([1 - t, t, 0.0])
        for q in range(len(ts) - 1):
            i0, i1, j0, j1 = base + 2 * q, base + 2 * q + 1, base + 2 * q + 2, base + 2 * q + 3
            pair = [[i0, j0, j1], [i0, j1, i1]]
            pa, pb, pc = (np.array(newP[x]) for x in pair[0])
            if np.cross(pb - pa, pc - pa) @ fn < 0:
                pair = [[i0, j1, j0], [i0, i1, j1]]
            newT += pair
            parent += [tris[0], tris[1]]
    if not used.all():
        return None
    return dict(P=np.array(newP), N=unit(np.array(newN)), T=np.array(newT, np.int64),
                parent=np.array(parent), vsrc=np.array(vsrc, np.int64), vw=np.array(vw))


def conform_to_tracks(md, tracks):
    """Make another mesh (the hull) follow rounded tracks. `tracks` = list of (info, R_in_this_mesh_space).
    Hull vertices sitting on a track corner move onto the fillet; hull edges lying along a rail are
    cut at the same parameters as the track (so the seam stays closed, no T-junctions) and the
    touching triangles are re-fanned. Returns a rebuild dict, or None when nothing touches a track."""
    P, T = md.P, md.T
    tol = 1e-3 + 2e-4 * np.ptp(P, 0).max()
    node = {}          # vertex -> list of (track idx, rail, padded index)
    for ti, (info, R) in enumerate(tracks):
        for r_ in (0, 1):
            Rr = R[r_][info['off']:info['off'] + info['m']]
            dist = np.linalg.norm(P[:, None, :] - Rr[None, :, :], axis=2)
            vi, ki = np.nonzero(dist < tol)
            for v, k in zip(vi, ki):
                node.setdefault(v, []).append((ti, r_, k + info['off']))
    if not node:
        return None
    newpos = {}
    for v, lst in node.items():
        ti, r_, k = lst[0]
        info, R = tracks[ti]
        newpos[v] = info['mapped'](R[r_], k, 0.0) if k < len(R[r_]) - 1 else info['mapped'](R[r_], k - 1, 1.0)

    def rail_edge(u, v):
        """-> (track, rail, segment k, reversed) when u-v runs along one rail segment."""
        for (ti, r_, a_) in node.get(u, []):
            for (tj, r2, b_) in node.get(v, []):
                if ti != tj or r_ != r2:
                    continue
                info = tracks[ti][0]
                m, off = info['m'], info['off']
                ja, jb = (a_ - off) % m, (b_ - off) % m
                if jb == (ja + 1) % m and (info['closed'] or jb == ja + 1):
                    return ti, r_, ja + off, False
                if ja == (jb + 1) % m and (info['closed'] or ja == jb + 1):
                    return ti, r_, jb + off, True
        return None

    newP, newN, newT, parent, vsrc, vw = [], [], [], [], [], []
    vid = {}

    def shared_vertex(v):
        """Unmoved original vertex, shared by all triangles."""
        if v not in vid:
            vid[v] = len(newP)
            newP.append(P[v]); newN.append(md.N[v]); vsrc.append([v, v, v]); vw.append([1.0, 0, 0])
        return vid[v]

    def projected_vertex(q, tri, fallback):
        """Moved/new point: its attributes come from where it now lies in the ORIGINAL triangle
        (texture stays put, the outline is simply trimmed). Extreme extrapolation falls back to
        interpolating along the edge."""
        w = barycentric(q, P[tri[0]], P[tri[1]], P[tri[2]])
        if np.abs(w).max() > 3:
            src, w = fallback
        else:
            src = list(tri)
        newP.append(q); newN.append(sum(wi * md.N[x] for wi, x in zip(w, src)))
        vsrc.append(list(src)); vw.append(list(w))
        return len(newP) - 1

    changed = False
    for t, tri in enumerate(T):
        touched = any(v in node for v in tri)
        if not touched:
            newT.append([shared_vertex(v) for v in tri]); parent.append(t)
            continue
        poly, corner_ids, on_rail = [], [], [False, False, False]
        for e in range(3):
            u, v = tri[e], tri[(e + 1) % 3]
            cid = projected_vertex(newpos[u], tri, ([u, u, u], [1.0, 0, 0])) if u in newpos else shared_vertex(u)
            poly.append(cid); corner_ids.append(cid)
            re = rail_edge(u, v)
            if re is None:
                continue
            ti, r_, k, rev = re
            info, R = tracks[ti]
            ts = info['ts_for'](k)[1:-1]
            a_, b_ = (v, u) if rev else (u, v)   # a_ = vertex at segment parameter 0
            ids = [projected_vertex(info['mapped'](R[r_], k, tt), tri, ([a_, b_, b_], [1 - tt, tt, 0.0])) for tt in ts]
            poly += ids[::-1] if rev else ids
            on_rail[e] = True
            changed = changed or len(ids) > 0
        if len(poly) == 3:
            newT.append(poly); parent.append(t)
            continue
        # fan from the corner touching the fewest rail edges (the fillet curve bulges away from it)
        n_rail = [on_rail[i] + on_rail[(i - 1) % 3] for i in range(3)]
        start = poly.index(corner_ids[int(np.argmin(n_rail))])
        poly = poly[start:] + poly[:start]
        for i in range(1, len(poly) - 1):
            newT.append([poly[0], poly[i], poly[i + 1]]); parent.append(t)
    if not changed and not any(np.linalg.norm(newpos[v] - P[v]) > 1e-6 for v in newpos):
        return None
    return dict(P=np.array(newP, float), N=unit(np.array(newN, float)), T=np.array(newT, np.int64),
                parent=np.array(parent), vsrc=np.array(vsrc, np.int64), vw=np.array(vw, float))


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
        if 'no_bevel' in r and (r['no_bevel'][tA] or r['no_bevel'][tB]):
            continue  # refined/curved geometry (smoothbake): segment-wise strips would step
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


def _mesh_matrix(md, bones, mats):
    full = (w3d._cstr(md.header[24:40]) + '.' + w3d._cstr(md.header[8:24])).upper()
    return mats[bones.get(full, 0)] if mats else np.eye(4)


def bake_file(data, level, bevel=0.0, cylinders=True, tracks=False, wheels_only=False, rebuild=None):
    """bevel: strip width as a fraction of the model radius (0 = off). tracks: round TREADS* strips
    and make the hull side plates follow. wheels_only: round cylinders only in TIRE*/WHEEL* meshes
    (no bevels elsewhere). rebuild: replacement for rebuild_mesh (e.g. smoothbake.rebuild)."""
    out, stats = [], []
    width = bevel * model_radius(data) if bevel else 0.0
    world_tracks = []      # (info, rails in world space)
    if tracks:
        bones, _, mats = mesh_bones(data)
        for cid, cb, ce, sub in w3d._chunks(data, 0, len(data)):
            if cid == 0x00:
                md = MeshData(data, cb, ce)
                if w3d._cstr(md.header[8:24]).upper().startswith('TREADS') and not md.unsupported:
                    info = track_info(md)
                    if info is not None and round_track(md, info) is not None:
                        M = _mesh_matrix(md, bones, mats)
                        world_tracks.append((info, [Rr @ M[:3, :3].T + M[:3, 3] for Rr in info['R']]))
    for cid, cb, ce, sub in w3d._chunks(data, 0, len(data)):
        if cid == 0x00:
            md = MeshData(data, cb, ce)
            info = MeshInfo(data, cb, ce)
            if info.reason is None and not info.cutout and not md.unsupported and len(md.T):
                mname = w3d._cstr(md.header[8:24]).upper()
                tread = mname.startswith('TREAD')  # scrolling track textures
                wheel = mname.startswith(('TIRE', 'WHEEL'))
                rt = round_track(md) if tracks and mname.startswith('TREADS') else None
                if rt is not None:
                    out.append(write_mesh(md, rt))
                    stats.append(f'{mname}: track rounded, {len(md.T)}->{len(rt["T"])} tris')
                    continue
                rc = None
                if world_tracks and not tread:
                    Minv = np.linalg.inv(_mesh_matrix(md, bones, mats))
                    local = [(info, [Rr @ Minv[:3, :3].T + Minv[:3, 3] for Rr in Rw]) for info, Rw in world_tracks]
                    rc = conform_to_tracks(md, local)
                do_cyl = cylinders and not tread and rc is None and (wheel or not wheels_only)
                r, ncyl = (rebuild or rebuild_mesh)(md, level) if do_cyl else (None, 0)
                r = r or rc or identity(md)
                nbev = add_bevels(r, width) if width > 0 and not tread and not wheels_only else 0
                if rc is not None:
                    stats.append(f'{mname}: follows tracks, {len(md.T)}->{len(rc["T"])} tris')
                if ncyl or nbev or rc is not None:
                    out.append(write_mesh(md, r))
                    name = w3d._cstr(md.header[8:24])
                    if ncyl or nbev:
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
    ap.add_argument('--tracks', action='store_true', help='round TREADS* track strips')
    ap.add_argument('--wheels-only', action='store_true', help='round cylinders only in TIRE*/WHEEL* meshes')
    args = ap.parse_args()
    for arch, name, off, size in model_entries(args.filter):
        with open(arch, 'rb') as f:
            f.seek(off); data = f.read(size)
        new, stats = bake_file(data, args.level, args.bevel, not args.no_cylinders, args.tracks, args.wheels_only)
        print(name, '; '.join(stats) if stats else 'no cylinders')
        if new:
            dst = os.path.join(args.out, name.replace('\\', '/'))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, 'wb').write(new)


if __name__ == '__main__':
    main()
