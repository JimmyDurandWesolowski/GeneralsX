"""Minimal W3D model reader (C&C Generals / Zero Hour).

Reads what a static (rigid) model needs to be drawn: the hierarchy (pivots), the meshes
(vertices, normals, triangles, UVs, first texture) and the HLOD table that attaches meshes
to pivots. Chunk IDs and struct layouts come from WW3D2/w3d_file.h in the game source.
"""
import struct
from dataclasses import dataclass, field

import numpy as np

# Chunk IDs (w3d_file.h)
MESH, VERTICES, VERTEX_NORMALS, MESH_HEADER3, TRIANGLES = 0x00, 0x02, 0x03, 0x1F, 0x20
VERTEX_INFLUENCES = 0x0E
ANIMATION, ANIMATION_HEADER, ANIMATION_CHANNEL, BIT_CHANNEL = 0x200, 0x201, 0x202, 0x203
COMPRESSED_ANIMATION, COMPRESSED_ANIMATION_HEADER, COMPRESSED_ANIMATION_CHANNEL, COMPRESSED_BIT_CHANNEL = 0x280, 0x281, 0x282, 0x283
TEXTURES, TEXTURE, TEXTURE_NAME = 0x30, 0x31, 0x32
SHADERS = 0x29
MATERIAL_PASS, TEXTURE_STAGE, TEXTURE_IDS, STAGE_TEXCOORDS = 0x38, 0x48, 0x49, 0x4A
HIERARCHY, HIERARCHY_HEADER, PIVOTS = 0x100, 0x101, 0x102
HLOD, HLOD_HEADER, HLOD_LOD_ARRAY, HLOD_SUB_OBJECT = 0x700, 0x701, 0x702, 0x704

FLAG_HIDDEN = 0x00001000
GEOMETRY_TYPE_MASK, GEOMETRY_TYPE_SKIN = 0x00FF0000, 0x00020000


def _cstr(b):
    return b.split(b'\0', 1)[0].decode('latin-1')


def _chunks(data, start, end):
    """Yield (chunk_id, body_start, body_end, has_subchunks)."""
    o = start
    while o + 8 <= end:
        cid, size = struct.unpack_from('<II', data, o)
        sub, size = bool(size & 0x80000000), size & 0x7FFFFFFF
        yield cid, o + 8, o + 8 + size, sub
        o += 8 + size


@dataclass
class Mesh:
    name: str                 # "CONTAINER.MESH" like the HLOD table uses
    attributes: int
    positions: np.ndarray     # (V,3) float32, in bone space
    normals: np.ndarray       # (V,3)
    uvs: np.ndarray           # (V,2) or None
    triangles: np.ndarray     # (T,3) uint32
    texture: str = None       # first texture of the first pass/stage
    colors: np.ndarray = None  # (V,3) float per-vertex colour (DCG of the first pass), None if absent
    influences: np.ndarray = None  # (V,) bone index per vertex for skins (vertices are in that bone's space)

    @property
    def hidden(self):
        return bool(self.attributes & FLAG_HIDDEN)

    @property
    def skin(self):
        return (self.attributes & GEOMETRY_TYPE_MASK) == GEOMETRY_TYPE_SKIN


@dataclass
class Pivot:
    name: str
    parent: int
    translation: np.ndarray
    rotation: np.ndarray      # quaternion x, y, z, w


@dataclass
class Model:
    name: str
    meshes: dict = field(default_factory=dict)     # name.upper() -> Mesh
    pivots: list = field(default_factory=list)
    bindings: list = field(default_factory=list)   # (bone_index, mesh name) from the top LOD
    hierarchy_name: str = None                     # skeleton named by the HLOD (may live in another file)
    animations: dict = field(default_factory=dict)  # name.upper() -> Animation found in the same file

    def use_hierarchy(self, other):
        """Take the pivots of a skeleton loaded from a separate file (infantry: X_SKN uses X_SKL)."""
        if other is not None and other.pivots:
            self.pivots = other.pivots

    def bone_matrices(self, anim=None, frame=0.0, extra=None):
        """World matrix of every pivot (4x4), parent first, like HTreeClass::Anim_Update:
        parent * base * translate(anim) * rotate(anim) * extra[i] (extra = procedural wheel/turret spin)."""
        mats = []
        for i, p in enumerate(self.pivots):
            local = np.eye(4, dtype=np.float32)
            local[:3, :3] = _quat_to_matrix(p.rotation)
            local[:3, 3] = p.translation
            if anim is not None and i > 0:
                t, q = anim.sample(i, frame)
                m = np.eye(4, dtype=np.float32)
                m[:3, :3] = _quat_to_matrix(q)
                m[:3, 3] = t
                local = local @ m
            if extra and i in extra:
                local = local @ extra[i]
            mats.append(local if p.parent >= len(mats) or p.parent == 0xFFFFFFFF else mats[p.parent] @ local)
        return mats

    def bone_index(self, name):
        name = name.upper()
        for i, p in enumerate(self.pivots):
            if p.name.upper() == name:
                return i
        return -1

    def parts(self):
        """Yield (Mesh, 4x4 world matrix) for every visible rigid mesh of the top LOD."""
        mats = self.bone_matrices()
        bound = self.bindings or [(0, n) for n in self.meshes]
        for bone, name in bound:
            mesh = self.meshes.get(name.upper())
            if mesh is None or mesh.hidden:
                continue
            yield mesh, (mats[bone] if bone < len(mats) else np.eye(4, dtype=np.float32))


def _quat_to_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def _read_mesh(data, start, end):
    """Geometry plus the material pass the player actually sees.

    Multi-pass meshes are common: (opaque env map 'LAKEDUSK' + paint alpha-blended over it) or
    (paint + additive glow/night pass). The visible paint is the alpha-blended pass in the first case
    (overlay=True: its alpha shows the shiny base through) and the first pass otherwise. Texture ids
    may be per triangle (several textures in one mesh): face_textures then holds a name per triangle.
    """
    attrs, name, positions, normals, tris, tex_names = 0, '?', None, None, None, []
    influences, shaders, passes = None, [], []
    for cid, b, e, sub in _chunks(data, start, end):
        if cid == MESH_HEADER3:
            attrs = struct.unpack_from('<I', data, b + 4)[0]
            mesh, container = _cstr(data[b + 8:b + 24]), _cstr(data[b + 24:b + 40])
            name = f"{container}.{mesh}" if container else mesh
        elif cid == VERTICES:
            positions = np.frombuffer(data, '<f4', (e - b) // 4, b).reshape(-1, 3)
        elif cid == VERTEX_INFLUENCES:
            influences = np.frombuffer(data, '<u2', (e - b) // 2, b).reshape(-1, 4)[:, 0].astype(np.int32)
        elif cid == VERTEX_NORMALS:
            normals = np.frombuffer(data, '<f4', (e - b) // 4, b).reshape(-1, 3)
        elif cid == TRIANGLES:
            raw = np.frombuffer(data, '<u4', (e - b) // 4, b).reshape(-1, 8)  # Vindex[3], attr, normal[3], dist
            tris = raw[:, :3].copy()
        elif cid == SHADERS:
            shaders = [(data[o + 7], data[o + 3]) for o in range(b, e, 16)]   # (SrcBlend, DestBlend)
        elif cid == TEXTURES:
            for c2, b2, e2, _ in _chunks(data, b, e):
                if c2 == TEXTURE:
                    for c3, b3, e3, _ in _chunks(data, b2, e2):
                        if c3 == TEXTURE_NAME:
                            tex_names.append(_cstr(data[b3:e3]))
        elif cid == MATERIAL_PASS:
            p = dict(shader=None, tex_ids=None, uvs=None, colors=None)
            for c2, b2, e2, _ in _chunks(data, b, e):
                if c2 == 0x3A:
                    ids = np.frombuffer(data, '<u4', (e2 - b2) // 4, b2)
                    p['shader'] = int(ids[0]) if len(ids) else None
                elif c2 == 0x3B and p['colors'] is None:  # DCG: RGBA u8 per vertex
                    p['colors'] = np.frombuffer(data, 'u1', e2 - b2, b2).reshape(-1, 4)[:, :3].astype(np.float32) / 255
                elif c2 == TEXTURE_STAGE and p['tex_ids'] is None:   # first stage only
                    for c3, b3, e3, _ in _chunks(data, b2, e2):
                        if c3 == TEXTURE_IDS:
                            p['tex_ids'] = np.frombuffer(data, '<u4', (e3 - b3) // 4, b3)
                        elif c3 == STAGE_TEXCOORDS:
                            p['uvs'] = np.frombuffer(data, '<f4', (e3 - b3) // 4, b3).reshape(-1, 2)
            passes.append(p)
    if positions is None or tris is None:
        return None
    if normals is None:
        normals = np.zeros_like(positions)

    def blend(p):
        return shaders[p['shader']] if p['shader'] is not None and p['shader'] < len(shaders) else (1, 0)
    textured = [p for p in passes if p['tex_ids'] is not None and len(p['tex_ids'])]
    chosen, overlay = (textured[0] if textured else (passes[0] if passes else None)), False
    for p in textured[1:]:
        if blend(p) == (2, 5) and blend(textured[0])[1] == 0:   # SRC_ALPHA / INV_SRC_ALPHA over an opaque base
            chosen, overlay = p, True
    texture, face_tex, uvs, colors = None, None, None, None
    if chosen is not None:
        uvs, colors = chosen['uvs'], chosen['colors']
        if uvs is None:   # stage without its own UVs: borrow any pass's
            uvs = next((p['uvs'] for p in passes if p['uvs'] is not None), None)
        if colors is None:
            colors = next((p['colors'] for p in passes if p['colors'] is not None), None)
        ids = chosen['tex_ids']
        if ids is not None and len(ids) and tex_names:
            names = [tex_names[k] if k < len(tex_names) else tex_names[0] for k in ids.tolist()]
            texture = names[0]
            if len(ids) == len(tris) and len(set(names)) > 1:
                face_tex = names
    if uvs is not None and len(uvs) != len(positions):
        uvs = None
    m = Mesh(name, attrs, positions.astype(np.float32), normals.astype(np.float32),
             None if uvs is None else uvs.astype(np.float32), tris, texture, colors,
             influences if influences is not None and len(influences) == len(positions) else None)
    m.face_textures, m.overlay = face_tex, overlay
    return m


def load(data, name='model'):
    model = Model(name)
    for cid, b, e, sub in _chunks(data, 0, len(data)):
        if cid == MESH:
            mesh = _read_mesh(data, b, e)
            if mesh:
                model.meshes[mesh.name.upper()] = mesh
        elif cid == HIERARCHY:
            for c2, b2, e2, _ in _chunks(data, b, e):
                if c2 == PIVOTS:
                    for o in range(b2, e2, 60):  # name[16] parent u32 t[3] euler[3] q[4]
                        pname = _cstr(data[o:o + 16])
                        parent, = struct.unpack_from('<I', data, o + 16)
                        t = np.array(struct.unpack_from('<3f', data, o + 20), np.float32)
                        q = np.array(struct.unpack_from('<4f', data, o + 44), np.float32)
                        model.pivots.append(Pivot(pname, parent, t, q))
        elif cid in (ANIMATION, COMPRESSED_ANIMATION):
            anim = Animation.parse(data, b, e, cid == COMPRESSED_ANIMATION)
            if anim:
                model.animations[anim.name.upper()] = anim
        elif cid == HLOD:
            for c2, b2, e2, _ in _chunks(data, b, e):
                if c2 == HLOD_HEADER:
                    model.hierarchy_name = _cstr(data[b2 + 24:b2 + 40]) or None
                if c2 == HLOD_LOD_ARRAY and not model.bindings:  # first array = highest LOD
                    for c3, b3, e3, _ in _chunks(data, b2, e2):
                        if c3 == HLOD_SUB_OBJECT:
                            bone, = struct.unpack_from('<I', data, b3)
                            model.bindings.append((bone, _cstr(data[b3 + 4:b3 + 36])))
    return model


# Animation channel types (w3d_file.h): X, Y, Z translation, XR, YR, ZR (unused), Q quaternion
CH_X, CH_Y, CH_Z, CH_Q = 0, 1, 2, 6
TIMECODED_BINARY = 0x80000000


class Animation:
    """Hierarchy animation (W3D_CHUNK_ANIMATION or timecoded W3D_CHUNK_COMPRESSED_ANIMATION).

    Channels are resolved per frame into dense arrays: trans[frame, pivot, 3], quat[frame, pivot, 4],
    vis[frame, pivot]; missing data = identity / visible, like MotionChannelClass::set_identity.
    """

    def __init__(self, name, hierarchy, frames, rate, pivots):
        self.name, self.hierarchy, self.frames, self.rate = name, hierarchy, max(frames, 1), max(rate, 1)
        self.trans = np.zeros((self.frames, pivots, 3), np.float32)
        self.quat = np.zeros((self.frames, pivots, 4), np.float32)
        self.quat[..., 3] = 1
        self.vis = np.ones((self.frames, pivots), bool)

    @property
    def duration(self):
        return self.frames / self.rate

    def sample(self, pivot, frame):
        f = int(frame) % self.frames
        if pivot >= self.trans.shape[1]:
            return np.zeros(3, np.float32), np.array([0, 0, 0, 1], np.float32)
        return self.trans[f, pivot], self.quat[f, pivot]

    def visible(self, pivot, frame):
        return pivot >= self.vis.shape[1] or bool(self.vis[int(frame) % self.frames, pivot])

    @staticmethod
    def parse(data, start, end, compressed):
        chans = list(_chunks(data, start, end))
        hdr = [c for c in chans if c[0] in (ANIMATION_HEADER, COMPRESSED_ANIMATION_HEADER)]
        if not hdr:
            return None
        hb = hdr[0][1]
        name, hname = _cstr(data[hb + 4:hb + 20]), _cstr(data[hb + 20:hb + 36])
        frames, = struct.unpack_from('<I', data, hb + 36)
        if compressed:
            rate, flavor = struct.unpack_from('<HH', data, hb + 40)
            if flavor != 0:
                return None   # adaptive-delta flavour is not used by the Zero Hour assets
        else:
            rate, = struct.unpack_from('<I', data, hb + 40)
        pivots = 1
        for cid, b, e, _ in chans:
            if cid == ANIMATION_CHANNEL or cid == BIT_CHANNEL:
                pivots = max(pivots, struct.unpack_from('<H', data, b + (8 if cid == ANIMATION_CHANNEL else 6))[0] + 1)
            elif cid in (COMPRESSED_ANIMATION_CHANNEL, COMPRESSED_BIT_CHANNEL):
                pivots = max(pivots, struct.unpack_from('<H', data, b + 4)[0] + 1)
        anim = Animation(name, hname, frames, rate, pivots)
        all_f = np.arange(anim.frames)
        for cid, b, e, _ in chans:
            if cid == ANIMATION_CHANNEL:
                first, last, vlen, kind, piv = struct.unpack_from('<5H', data, b)
                n = (last - first + 1) * vlen
                vals = np.frombuffer(data, '<f4', min(n, (e - b - 12) // 4), b + 12).reshape(-1, vlen)
                fr = np.arange(first, first + len(vals))
                ok = fr < anim.frames
                anim._set(kind, piv, fr[ok], vals[ok])
            elif cid == BIT_CHANNEL:
                first, last, kind, piv = struct.unpack_from('<4H', data, b)
                default = data[b + 8]
                anim.vis[:, piv] = bool(default)
                if kind == 0:
                    nbits = last - first + 1
                    bits = np.unpackbits(np.frombuffer(data, 'u1', (nbits + 7) // 8, b + 9), bitorder='little')[:nbits]
                    fr = np.arange(first, first + nbits)
                    ok = fr < anim.frames
                    anim.vis[fr[ok], piv] = bits[ok].astype(bool)
            elif cid == COMPRESSED_ANIMATION_CHANNEL:
                ntc, piv, vlen, kind = struct.unpack_from('<IHBB', data, b)
                raw = np.frombuffer(data, '<u4', ntc * (vlen + 1), b + 8).reshape(ntc, vlen + 1)
                times = (raw[:, 0] & ~np.uint32(TIMECODED_BINARY)).astype(np.int64)
                binary = (raw[:, 0] & TIMECODED_BINARY) != 0
                vals = raw[:, 1:].copy().view('<f4')
                # TimeCodedMotionChannelClass::Get_Vector: key before the frame, lerp/slerp to the next unless it is binary
                idx = np.clip(np.searchsorted(times, all_f, 'right') - 1, 0, ntc - 1)
                nxt = np.minimum(idx + 1, ntc - 1)
                span = np.maximum(times[nxt] - times[idx], 1)
                t = np.clip((all_f - times[idx]) / span, 0, 1)
                t[(nxt == idx) | binary[nxt]] = 0
                if kind == CH_Q:
                    out = _slerp(vals[idx], vals[nxt], t)
                else:
                    out = vals[idx] * (1 - t[:, None]) + vals[nxt] * t[:, None]
                anim._set(kind, piv, all_f, out)
            elif cid == COMPRESSED_BIT_CHANNEL:
                ntc, piv, kind, default = struct.unpack_from('<IHBB', data, b)
                raw = np.frombuffer(data, '<u4', ntc, b + 8)
                times = (raw & ~np.uint32(TIMECODED_BINARY)).astype(np.int64)
                state = (raw & TIMECODED_BINARY) != 0
                idx = np.searchsorted(times, all_f, 'right') - 1
                anim.vis[:, piv] = np.where(idx >= 0, state[np.maximum(idx, 0)], bool(default))
        return anim

    def _set(self, kind, piv, frames, vals):
        if kind in (CH_X, CH_Y, CH_Z):
            self.trans[frames, piv, kind] = vals[:, 0]
        elif kind == CH_Q and vals.shape[1] == 4:
            self.quat[frames, piv] = vals


def _slerp(a, b, t):
    d = np.sum(a * b, 1)
    b = np.where(d[:, None] < 0, -b, b)
    d = np.abs(d)
    out = a * (1 - t[:, None]) + b * t[:, None]   # nlerp: indistinguishable at 30 fps key spacing
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
