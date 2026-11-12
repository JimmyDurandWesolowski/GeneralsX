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
TEXTURES, TEXTURE, TEXTURE_NAME = 0x30, 0x31, 0x32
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

    def bone_matrices(self):
        """World matrix of every pivot (4x4), parent first."""
        mats = []
        for p in self.pivots:
            local = np.eye(4, dtype=np.float32)
            local[:3, :3] = _quat_to_matrix(p.rotation)
            local[:3, 3] = p.translation
            mats.append(local if p.parent >= len(mats) or p.parent == 0xFFFFFFFF else mats[p.parent] @ local)
        return mats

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
    attrs, name, positions, normals, tris, uvs, tex_names, tex_ids, colors = 0, '?', None, None, None, None, [], None, None
    for cid, b, e, sub in _chunks(data, start, end):
        if cid == MESH_HEADER3:
            attrs = struct.unpack_from('<I', data, b + 4)[0]
            mesh, container = _cstr(data[b + 8:b + 24]), _cstr(data[b + 24:b + 40])
            name = f"{container}.{mesh}" if container else mesh
        elif cid == VERTICES:
            positions = np.frombuffer(data, '<f4', (e - b) // 4, b).reshape(-1, 3)
        elif cid == VERTEX_NORMALS:
            normals = np.frombuffer(data, '<f4', (e - b) // 4, b).reshape(-1, 3)
        elif cid == TRIANGLES:
            raw = np.frombuffer(data, '<u4', (e - b) // 4, b).reshape(-1, 8)  # Vindex[3], attr, normal[3], dist
            tris = raw[:, :3].copy()
        elif cid == TEXTURES:
            for c2, b2, e2, _ in _chunks(data, b, e):
                if c2 == TEXTURE:
                    for c3, b3, e3, _ in _chunks(data, b2, e2):
                        if c3 == TEXTURE_NAME:
                            tex_names.append(_cstr(data[b3:e3]))
        elif cid == MATERIAL_PASS and uvs is None:
            for c2, b2, e2, _ in _chunks(data, b, e):
                if c2 == 0x3B and colors is None:  # DCG: RGBA u8 per vertex
                    colors = np.frombuffer(data, 'u1', e2 - b2, b2).reshape(-1, 4)[:, :3].astype(np.float32) / 255
                if c2 == TEXTURE_STAGE:
                    for c3, b3, e3, _ in _chunks(data, b2, e2):
                        if c3 == TEXTURE_IDS and tex_ids is None:
                            tex_ids = np.frombuffer(data, '<u4', (e3 - b3) // 4, b3)
                        elif c3 == STAGE_TEXCOORDS and uvs is None:
                            uvs = np.frombuffer(data, '<f4', (e3 - b3) // 4, b3).reshape(-1, 2)
    texture = None
    if tex_names:
        idx = int(tex_ids[0]) if tex_ids is not None and len(tex_ids) else 0
        texture = tex_names[idx] if idx < len(tex_names) else tex_names[0]
    if positions is None or tris is None:
        return None
    if normals is None:
        normals = np.zeros_like(positions)
    return Mesh(name, attrs, positions.astype(np.float32), normals.astype(np.float32),
                None if uvs is None else uvs.astype(np.float32), tris, texture, colors)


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
        elif cid == HLOD:
            for c2, b2, e2, _ in _chunks(data, b, e):
                if c2 == HLOD_LOD_ARRAY and not model.bindings:  # first array = highest LOD
                    for c3, b3, e3, _ in _chunks(data, b2, e2):
                        if c3 == HLOD_SUB_OBJECT:
                            bone, = struct.unpack_from('<I', data, b3)
                            model.bindings.append((bone, _cstr(data[b3 + 4:b3 + 36])))
    return model
