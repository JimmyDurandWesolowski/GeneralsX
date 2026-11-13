"""Smoothing survey: which vehicle and building models have faceted round/curved parts, and what
rounding them would cost in triangles.

For every model used by a VEHICLE or STRUCTURE object (all condition states: damage, construction,
upgrades) and every solid mesh in it:

- cylinders: geobake.find_cylinders (what geobake.py rounds today: barrels, wheels, drums, pipes)
- curved regions: faces joined through "gentle" edges (dihedral 4..40 deg, i.e. a curve built from
  flat facets), not already cylinders, classified as
    cone  - normals keep a constant angle to one axis (nose cones, turret rings, tapered towers)
    dome  - vertices on a sphere, normals radial (domes, turret tops, radar dishes)
    free  - anything else that is gently faceted (sloped turret casts, fairings)
- flat shading: share of triangle corners whose vertex normal equals the face normal (no smoothing)
- triangle cost: today's rule (a mesh with a cylinder is subdivided 4x4 everywhere) vs an adaptive
  rule (only the candidate faces, 2..4 segments per edge depending on the part's size)
- unsupported: meshes the geometry tools cannot rewrite yet (e.g. skinned)

Ranking score = candidate surface area in world units^2 (bigger parts are more visible in game).

    python survey.py [--jobs 8] [--filter REGEX] [--out ~/GeneralsX/Mods/viewer-output/survey]

Writes survey.json (per model, per mesh detail), survey.csv (one line per object type) and prints
a summary. Pictures: survey_sheets.py.
"""
import argparse
import collections
import csv
import json
import multiprocessing as mp
import os
import re

import numpy as np

import w3d
from aobake import model_entries, MeshInfo, mesh_bones
from geobake import MeshData, find_cylinders, QUANT

GENTLE = (4.0, 40.0)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def n_planes(N, tol=4.0):
    """Number of distinct facet orientations (greedy clustering of the normals)."""
    reps = []
    c = np.cos(np.radians(tol))
    for v in N:
        if not any(v @ r > c for r in reps):
            reps.append(v)
    return len(reps)


def classify(P, T, n, area, faces):
    """cone / dome / free for one curved face region, None when it is not a real curve
    (a few slightly angled panels, e.g. a truck body)."""
    N = n[faces]
    w = area[faces]
    planes = n_planes(N)
    if planes < 6 or np.degrees(np.arccos(np.clip((N @ N.T).min(), -1, 1))) < 30:
        return None
    Nc0 = (N - np.average(N, 0, w)) * np.sqrt(w / w.sum())[:, None]
    sv = np.linalg.svd(Nc0, compute_uv=False)
    two_way = sv[1] > 0.35 * sv[0]           # bends in two directions (dome) vs one (strip)
    V = P[np.unique(T[faces].reshape(-1))]
    # dome: sphere fit, residual small and normals radial
    A = np.c_[2 * V, np.ones(len(V))]
    sol, *_ = np.linalg.lstsq(A, (V ** 2).sum(1), rcond=None)
    c = sol[:3]
    R = np.sqrt(max(sol[3] + c @ c, 1e-12))
    resid = np.abs(np.linalg.norm(V - c, axis=1) - R).max()
    ext = np.ptp(V, 0).max()
    if two_way and resid < 0.06 * R and R < 4 * ext:
        mid = P[T[faces]].mean(1)
        if np.mean(np.abs(np.sum(unit(mid - c) * N, 1))) > 0.9:
            return 'dome'
    # cone: normals at a constant angle to an axis, and fanning out around it
    Nc = (N - np.average(N, 0, w)) * np.sqrt(w)[:, None]
    axis = np.linalg.svd(Nc, full_matrices=False)[2][-1]
    if np.std(N @ axis) < 0.06:
        b0 = unit(np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0]))
        b1 = np.cross(axis, b0)
        ang = np.sort(np.arctan2(N @ b1, N @ b0))
        gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
        if 2 * np.pi - gaps.max() > np.radians(100):
            return 'cone'
    return 'free'


def adaptive_level(extent):
    return 2 if extent < 1.5 else 3 if extent < 5 else 4


def analyse_geometry(P, T, name, cyl_P=None):
    """Shape analysis of one mesh: face normals/areas, welded corner ids, edge -> faces,
    cylinders (geobake) and classified curved regions [(kind, faces)].
    cyl_P: positions for find_cylinders (mesh-local) when P is in another space."""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2
    n = unit(cross)
    ok = area > 1e-9
    _, pid = np.unique(np.round(P / QUANT).astype(np.int64), axis=0, return_inverse=True)
    cp = pid.reshape(-1)[T]
    edges = collections.defaultdict(list)
    for t in np.nonzero(ok)[0]:
        for k in range(3):
            e = (cp[t, k], cp[t, (k + 1) % 3])
            edges[(min(e), max(e))].append(t)
    keys = [e for e, fs in edges.items() if len(fs) == 2]
    pairs = np.array([edges[e] for e in keys], np.int64).reshape(-1, 2)
    dih = np.degrees(np.arccos(np.clip(np.sum(n[pairs[:, 0]] * n[pairs[:, 1]], 1), -1, 1))) if len(pairs) else np.zeros(0)
    gentle = (dih > GENTLE[0]) & (dih < GENTLE[1])

    cyls = find_cylinders(P if cyl_P is None else cyl_P, T, barrel=name.startswith('BARREL'))
    cylmask = np.zeros(len(T), bool)
    for cyl, faces in cyls:
        cylmask[faces] = True

    # curved regions: union through edges below the gentle limit, keep regions with gentle edges
    parent = np.arange(len(T))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (f0, f1), d in zip(pairs, dih):
        if d < GENTLE[1] and not cylmask[f0] and not cylmask[f1]:
            parent[find(f0)] = find(f1)
    root = np.array([find(t) for t in range(len(T))])
    g_count = collections.Counter(root[pairs[gentle, 0]]) if gentle.any() else {}
    groups = collections.defaultdict(list)
    for t in np.nonzero(ok & ~cylmask)[0]:
        if g_count.get(root[t], 0) >= 3:
            groups[root[t]].append(t)
    regions = []
    for faces in groups.values():
        if len(faces) < 6:
            continue
        faces = np.array(faces)
        k = classify(P, T, n, area, faces)
        if k is not None:
            regions.append((k, faces))
    return dict(n=n, area=area, cp=cp, edges=edges, edge_keys=keys, pairs=pairs, dih=dih, gentle=gentle,
                cyls=cyls, cylmask=cylmask, regions=regions)


def analyse_mesh(md, M):
    P = md.P @ M[:3, :3].T + M[:3, 3]           # world space (model units)
    T = md.T
    name = w3d._cstr(md.header[8:24]).upper()
    g = analyse_geometry(P, T, name, cyl_P=md.P)
    area, cyls, cylmask, gentle = g['area'], g['cyls'], g['cylmask'], g['gentle']
    sides = [len(cyl.theta) for cyl, _ in cyls]
    kinds = collections.Counter()
    kind_area = collections.Counter()
    face_kind = collections.defaultdict(list)
    extra_adaptive = 0
    for k, faces in g['regions']:
        kinds[k] += 1
        kind_area[k] += float(area[faces].sum())
        face_kind[k] += faces.tolist()
        ext = np.ptp(P[T[faces].reshape(-1)], 0).max()
        extra_adaptive += len(faces) * (adaptive_level(ext) ** 2 - 1)
    for cyl, faces in cyls:
        ext = np.ptp(P[T[faces].reshape(-1)], 0).max()
        extra_adaptive += len(faces) * (adaptive_level(ext) ** 2 - 1)

    flat = float(np.mean(np.sum(md.N[T] * unit(np.cross(md.P[T[:, 1]] - md.P[T[:, 0]], md.P[T[:, 2]] - md.P[T[:, 0]]))[:, None, :], 2) > 0.999)) if len(T) else 0
    return dict(
        mesh=name, tris=int(len(T)), area=float(area.sum()),
        cyl=len(cyls), cyl_sides=sides, cyl_area=float(area[cylmask].sum()),
        cone=kinds['cone'], dome=kinds['dome'], free=kinds['free'],
        cone_area=kind_area['cone'], dome_area=kind_area['dome'], free_area=kind_area['free'],
        gentle_edges=int(gentle.sum()), flat_shaded=round(flat, 3),
        tris_today=int(len(T) * 16 if cyls else len(T)),
        tris_adaptive=int(len(T) + extra_adaptive),
        faces=dict(face_kind, cyl=np.nonzero(cylmask)[0].tolist()),
    )


def analyse_model(entry):
    arch, name, off, size = entry
    with open(arch, 'rb') as f:
        f.seek(off)
        data = f.read(size)
    res = dict(file=name.replace('\\', '/').rsplit('/', 1)[-1].lower(), meshes=[], skipped=[], unsupported=[])
    try:
        bones, _, mats = mesh_bones(data)
    except Exception as ex:  # noqa: BLE001
        res['error'] = f'{type(ex).__name__}: {ex}'
        return res
    for cid, cb, ce, _ in w3d._chunks(data, 0, len(data)):
        if cid != 0x00:
            continue
        info = MeshInfo(data, cb, ce)
        if info.reason not in (None, 'house colour mesh', 'prelit') or info.cutout:
            res['skipped'].append(f'{info.name}: {info.reason or "alpha cutout"}')
            continue
        try:
            md = MeshData(data, cb, ce)
        except Exception as ex:  # noqa: BLE001
            res['skipped'].append(f'{info.name}: unreadable ({type(ex).__name__})')
            continue
        if not len(md.T):
            continue
        M = mats[bones.get(info.name.upper(), 0)] if mats else np.eye(4)
        r = analyse_mesh(md, M)
        r['full'] = info.name
        if md.unsupported:
            r['unsupported'] = [hex(c) for c in md.unsupported]
            res['unsupported'].append(info.name)
        res['meshes'].append(r)
    return res


def summarize(m):
    ms = m['meshes']
    s = {k: sum(x[k] for x in ms) for k in ('tris', 'area', 'cyl', 'cyl_area', 'cone', 'dome', 'free',
                                              'cone_area', 'dome_area', 'free_area', 'tris_today', 'tris_adaptive')}
    s['score'] = s['cyl_area'] + s['cone_area'] + s['dome_area'] + s['free_area']
    s['cand_share'] = s['score'] / s['area'] if s['area'] else 0
    s['flat_shaded'] = float(np.average([x['flat_shaded'] for x in ms], weights=[x['tris'] for x in ms])) if ms else 0
    s['unsupported'] = len(m['unsupported'])
    return s


def main():
    import unitdb
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--filter', default=None, help='only object names matching this regex')
    ap.add_argument('--out', default=os.path.expanduser('~/GeneralsX/Mods/viewer-output/survey'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    units = unitdb.load_units()
    objs = {}          # object -> dict(category, side, main model, all models)
    for u in units.values():
        if u.category not in ('VEHICLE', 'STRUCTURE') or (a.filter and not re.search(a.filter, u.name, re.I)):
            continue
        d = u.main_draw()
        if not d:
            continue
        main_model = (d.pick(set()) or d.states[0]).model
        models = sorted({s.model.lower() for dd in u.draws for s in dd.states if s.model})
        objs[u.name] = dict(category=u.category, side=u.side, main=(main_model or models[0]).lower(), models=models)
    wanted = {m for o in objs.values() for m in o['models']}
    entries = [e for e in model_entries(None) if e[1].replace('\\', '/').rsplit('/', 1)[-1].lower()[:-4] in wanted]
    print(f'{len(objs)} objects, {len(wanted)} models wanted, {len(entries)} found in the archives', flush=True)

    results = {}
    with mp.Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(analyse_model, entries, chunksize=4)):
            results[r['file'][:-4]] = r
            if (i + 1) % 250 == 0:
                print(f'{i + 1}/{len(entries)}', flush=True)
    for r in results.values():
        r['summary'] = summarize(r)
    json.dump(dict(objects=objs, models=results), open(os.path.join(a.out, 'survey.json'), 'w'))

    rows = []
    for name, o in objs.items():
        r = results.get(o['main'])
        if not r:
            continue
        s = r['summary']
        variants = [results[m]['summary'] for m in o['models'] if m in results]
        rows.append(dict(object=name, category=o['category'], side=o['side'], model=o['main'],
                         n_models=len(o['models']), tris=s['tris'],
                         cylinders=s['cyl'], cones=s['cone'], domes=s['dome'], freeform=s['free'],
                         candidate_area=round(s['score'], 1), candidate_share=round(s['cand_share'], 3),
                         flat_shaded=round(s['flat_shaded'], 2),
                         tris_today=s['tris_today'], tris_adaptive=s['tris_adaptive'],
                         all_states_tris=sum(v['tris'] for v in variants),
                         all_states_tris_adaptive=sum(v['tris_adaptive'] for v in variants),
                         unsupported_meshes=s['unsupported']))
    rows.sort(key=lambda x: -x['candidate_area'])
    with open(os.path.join(a.out, 'survey.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(os.path.join(a.out, 'survey.csv'))


if __name__ == '__main__':
    main()
