"""Automatic smoothing + PN-triangle tessellation for W3D meshes.

Generals models are mostly flat-shaded: every vertex normal equals its face normal, so classic
PN triangles (which curve along vertex normals) would change nothing. We therefore:

1. auto_smooth(): weld vertices by position and give each triangle corner a smooth normal made
   from the neighbouring faces whose normals are within `smooth_angle` degrees of this face
   (the classic "auto smooth" / smoothing-groups rule). Box corners (90 deg) stay sharp,
   8-sided barrels (45 deg) become round.
2. pn_tessellate(): Vlachos et al. 2001 curved PN triangles. An edge is only curved when it is
   smooth on both sides (same position and same normals at both ends); hard edges stay straight,
   so neighbouring triangles always agree and no cracks appear.
"""
import numpy as np

QUANT = 1e-3  # position welding tolerance (model units)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def auto_smooth(positions, triangles, smooth_angle=50.0):
    """Return per-corner normals (T,3,3) and per-corner welded position ids (T,3)."""
    P, T = positions, triangles
    _, pos_id = np.unique(np.round(P / QUANT).astype(np.int64), axis=0, return_inverse=True)
    pos_id = pos_id.reshape(-1)
    corner_pid = pos_id[T]                                     # (T,3)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    cross = np.cross(b - a, c - a)
    face_n = _unit(cross)
    face_w = np.linalg.norm(cross, axis=1) * 0.5               # area weights

    # faces around each welded position
    around = {}
    for t, pids in enumerate(corner_pid):
        for pid in pids:
            around.setdefault(int(pid), []).append(t)

    cos_limit = np.cos(np.radians(smooth_angle))
    normals = np.zeros((len(T), 3, 3), np.float32)
    for t, pids in enumerate(corner_pid):
        for k, pid in enumerate(pids):
            faces = np.array(around[int(pid)])
            keep = faces[(face_n[faces] @ face_n[t]) >= cos_limit]
            normals[t, k] = _unit((face_n[keep] * face_w[keep, None]).sum(0))
    return normals, corner_pid


def _barycentric_grid(level):
    """Barycentric sample points (G,3) and the small triangles (S,3) for `level` segments per edge."""
    pts, index = [], {}
    for i in range(level + 1):
        for j in range(level + 1 - i):
            index[(i, j)] = len(pts)
            pts.append((level - i - j, i, j))  # weights for P1, P2, P3
    tris = []
    for i in range(level):
        for j in range(level - i):
            tris.append((index[(i, j)], index[(i + 1, j)], index[(i, j + 1)]))
            if i + j < level - 1:
                tris.append((index[(i + 1, j)], index[(i + 1, j + 1)], index[(i, j + 1)]))
    return np.array(pts, np.float32) / level, np.array(tris, np.uint32)


def pn_tessellate(positions, triangles, uvs, normals, corner_pid, level=3):
    """Return (pos (N,3), normal (N,3), uv (N,2), tris (M,3), stats)."""
    T = triangles
    P = positions[T]                                           # (T,3,3) corner positions
    N = normals                                                # (T,3,3) corner normals
    UV = uvs[T] if uvs is not None else np.zeros((len(T), 3, 2), np.float32)

    # --- which edges may curve: smooth on every triangle that uses them -----------------------
    edge_normals = {}
    for t in range(len(T)):
        for k in range(3):
            k2 = (k + 1) % 3
            p1, p2 = int(corner_pid[t, k]), int(corner_pid[t, k2])
            key = (p1, p2) if p1 < p2 else (p2, p1)
            n1, n2 = (N[t, k], N[t, k2]) if p1 < p2 else (N[t, k2], N[t, k])
            edge_normals.setdefault(key, []).append((n1, n2))
    curved_edge = {key: all(np.allclose(n[0], ns[0][0], atol=1e-3) and np.allclose(n[1], ns[0][1], atol=1e-3)
                            for n in ns)
                   for key, ns in edge_normals.items()}

    # --- control points (Vlachos 2001), straight edges get w = 0 ------------------------------
    def edge_point(i, j, t_idx):
        """b_iij for every triangle: point near corner i towards corner j."""
        Pi, Pj, Ni = P[:, i], P[:, j], N[:, i]
        w = ((Pj - Pi) * Ni).sum(1, keepdims=True)
        pi, pj = corner_pid[:, i], corner_pid[:, j]
        curved = np.array([curved_edge[(min(a, b), max(a, b))] for a, b in zip(pi, pj)])[:, None]
        return (2 * Pi + Pj - np.where(curved, w, 0.0) * Ni) / 3.0

    b300, b030, b003 = P[:, 0], P[:, 1], P[:, 2]
    b210, b120 = edge_point(0, 1, None), edge_point(1, 0, None)
    b021, b012 = edge_point(1, 2, None), edge_point(2, 1, None)
    b102, b201 = edge_point(2, 0, None), edge_point(0, 2, None)
    E = (b210 + b120 + b021 + b012 + b102 + b201) / 6.0
    V = (b300 + b030 + b003) / 3.0
    b111 = E + (E - V) / 2.0

    # --- evaluate on a grid --------------------------------------------------------------------
    bary, small = _barycentric_grid(level)
    u, v, w = bary[:, 0:1], bary[:, 1:2], bary[:, 2:3]          # weights of P1, P2, P3
    basis = np.stack([u**3, v**3, w**3, 3*u*u*v, 3*u*v*v, 3*v*v*w, 3*v*w*w, 3*u*w*w, 3*u*u*w, 6*u*v*w], 1)[..., 0]
    ctrl = np.stack([b300, b030, b003, b210, b120, b021, b012, b102, b201, b111], 1)  # (T,10,3)
    pos = np.einsum('gk,tkc->tgc', basis, ctrl)
    nrm = _unit(np.einsum('gk,tkc->tgc', bary, N))
    uv = np.einsum('gk,tkc->tgc', bary, UV)

    G = len(bary)
    tris = (small[None, :, :] + (np.arange(len(T), dtype=np.uint32) * G)[:, None, None]).reshape(-1, 3)
    stats = {'edges': len(curved_edge), 'curved_edges': int(sum(curved_edge.values()))}
    return pos.reshape(-1, 3), nrm.reshape(-1, 3), uv.reshape(-1, 2), tris, stats


def process(mesh, smooth_angle=50.0, level=3, smooth=True, tessellate=True):
    """Convenience: return (pos, normal, uv, tris, stats) for a w3d.Mesh with the chosen steps."""
    T = mesh.triangles
    if smooth:
        normals, pid = auto_smooth(mesh.positions, T, smooth_angle)
    else:
        normals = mesh.normals[T]
        _, pid = np.unique(np.round(mesh.positions / QUANT).astype(np.int64), axis=0, return_inverse=True)
        pid = pid.reshape(-1)[T]
    if tessellate and level > 1:
        return pn_tessellate(mesh.positions, T, mesh.uvs, normals, pid, level)
    uv = mesh.uvs[T].reshape(-1, 2) if mesh.uvs is not None else np.zeros((len(T) * 3, 2), np.float32)
    flat = np.arange(len(T) * 3, dtype=np.uint32).reshape(-1, 3)
    return mesh.positions[T].reshape(-1, 3), normals.reshape(-1, 3), uv, flat, {'edges': 0, 'curved_edges': 0}
