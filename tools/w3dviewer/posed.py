"""Animated (posed) W3D models on the GPU: rigid parts follow their bone, skins (infantry) are
deformed on the CPU each frame, wheels/turrets get procedural spins and treads scroll their UVs
like W3DTruckDraw / W3DTankDraw / W3DModelDraw do in the game.
"""
import numpy as np

import render
import w3d


def _rot(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    m = np.eye(4, dtype=np.float32)
    if axis == 'z':
        m[:2, :2] = [[c, -s], [s, c]]
    elif axis == 'x':
        m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    else:  # y
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


class ModelCache:
    """Loads models, separate skeletons and animations by their INI names (shared per Assets)."""

    def __init__(self, assets):
        self.assets, self._models, self._anims = assets, {}, {}

    def _file(self, name):
        key = name.lower()
        if key not in self._models:
            data = self.assets.read(key + '.w3d')
            self._models[key] = w3d.load(data, name) if data else None
        return self._models[key]

    def model(self, name):
        m = self._file(name)
        if m is None:
            return None
        if not m.pivots and m.hierarchy_name and m.hierarchy_name.lower() != name.lower():
            m.use_hierarchy(self._file(m.hierarchy_name))
        return m

    def animation(self, full_name):
        """'HIERARCHY.ANIM' -> w3d.Animation. The engine looks for ANIM.w3d, then the hierarchy file."""
        key = full_name.upper()
        if key not in self._anims:
            hier, _, anim = key.partition('.')
            anim = anim or hier
            found = None
            for fname in (anim, hier):
                m = self._file(fname)
                if m is not None and anim in m.animations:
                    found = m.animations[anim]
                    break
            self._anims[key] = found
        return self._anims[key]


class PosedPart:
    def __init__(self, ctx, mesh, bone, tex, tint, tris=None, nospin=False, tex_name=None):
        T = mesh.triangles if tris is None else tris
        self.mesh, self.bone, self.tint, self.nospin = mesh, bone, tint, nospin
        self.short = mesh.name.split('.')[-1].upper()
        self.tread = 1 if self.short.startswith('TREADS') else 0
        self.pos = mesh.positions[T].reshape(-1, 3)
        self.nrm = mesh.normals[T].reshape(-1, 3)
        uv = mesh.uvs[T].reshape(-1, 2) if mesh.uvs is not None else np.zeros((len(self.pos), 2), np.float32)
        col = mesh.colors[T].reshape(-1, 3) if mesh.colors is not None else np.ones((len(self.pos), 3), np.float32)
        self.infl = mesh.influences[T].reshape(-1) if mesh.skin and mesh.influences is not None else None
        self.static = np.hstack([uv, col]).astype('f4')
        data = np.hstack([self.pos, self.nrm, self.static]).astype('f4')
        vbo = ctx.buffer(data.tobytes(), dynamic=self.infl is not None)
        ibo = ctx.buffer(np.arange(len(self.pos), dtype='u4').tobytes())
        self.gpu = render.Part(vbo, ibo, tex, np.eye(4, dtype='f4'), tint)
        self.zhca = (tex_name or mesh.texture or '').upper().startswith('ZHCA')
        self.overlay = bool(getattr(mesh, 'overlay', False))

    def skin(self, mats):
        """Deform a skin on the CPU: every vertex follows its single bone (W3D skins are 1-bone)."""
        M = mats[np.clip(self.infl, 0, len(mats) - 1)]
        p = np.einsum('vij,vj->vi', M[:, :3, :3], self.pos) + M[:, :3, 3]
        n = np.einsum('vij,vj->vi', M[:, :3, :3], self.nrm)
        self.gpu.vbo.write(np.hstack([p, n, self.static]).astype('f4').tobytes())


class PosedModel:
    def __init__(self, ctx, model, assets, show_fx=False, textures=None, spin_bones=()):
        self.model, self.parts = model, []
        spin = {model.bone_index(n) for n in spin_bones} - {-1}
        textures = {} if textures is None else textures
        bound = model.bindings or [(0, n) for n in model.meshes]
        for bone, name in bound:
            mesh = model.meshes.get(name.upper())
            if mesh is None or mesh.hidden:
                continue
            short = mesh.name.split('.')[-1].upper()
            if not show_fx and ('FX' in short or 'MUZZLE' in short):
                continue
            tint = render.TEAM_COLOR if render.is_house_color(mesh) else (1, 1, 1)
            stray = _stray_triangles(mesh) if bone in spin and mesh.influences is None else None
            groups = [(mesh.triangles, False)]
            if stray is not None and stray.any():
                groups = [(mesh.triangles[~stray], False), (mesh.triangles[stray], True)]
            face_tex = getattr(mesh, 'face_textures', None)
            for tris, nospin in groups:
                if face_tex is None:
                    by_tex = {mesh.texture: tris}
                else:   # several textures in one mesh: one GPU part per texture
                    rows = {tuple(t): i for i, t in enumerate(mesh.triangles.tolist())}
                    by_tex = {}
                    for t in tris.tolist():
                        by_tex.setdefault(face_tex[rows[tuple(t)]], []).append(t)
                for tname, tt in by_tex.items():
                    key = (tname or '').lower()
                    if key not in textures:
                        textures[key] = render.upload_texture(ctx, assets, tname)
                    self.parts.append(PosedPart(ctx, mesh, bone, textures[key], tint, np.asarray(tt, mesh.triangles.dtype),
                                                nospin=nospin, tex_name=tname))
        self.triangles = sum(len(p.pos) // 3 for p in self.parts)
        # spin axle per tire bone: the game always uses the bone's Y; a few assets model the wheel
        # around another axis (Battle Bus HighDef, some damaged civilians), so use the wheel's thin axis.
        self.spin_axes = {}
        for b in spin:
            pts = [p.pos for p in self.parts if p.bone == b and p.infl is None and not p.nospin]
            if not pts:
                continue
            ext = np.ptp(np.vstack(pts), 0)
            k = int(np.argmin(ext))
            self.spin_axes[b] = 'xyz'[k] if ext[k] < 0.8 * ext[1] else 'y'
        mats = self.matrices()
        pts = np.vstack([self.world_points(p, mats) for p in self.parts]) if self.parts else np.zeros((1, 3))
        self.min, self.max = pts.min(0), pts.max(0)
        self.center = (self.min + self.max) / 2
        self.radius = max(float(np.linalg.norm(self.max - self.min) / 2), 1.0)

    def matrices(self, anim=None, frame=0.0, extra=None):
        if not self.model.pivots:
            return np.eye(4, dtype=np.float32)[None]
        return np.array(self.model.bone_matrices(anim, frame, extra), np.float32)

    @staticmethod
    def world_points(part, mats):
        if part.infl is not None:
            M = mats[np.clip(part.infl, 0, len(mats) - 1)]
            return np.einsum('vij,vj->vi', M[:, :3, :3], part.pos) + M[:, :3, 3]
        M = mats[part.bone] if part.bone < len(mats) else np.eye(4, dtype=np.float32)
        return part.pos @ M[:3, :3].T + M[:3, 3]

    def draw(self, ctx, prog, view_proj, mats, anim=None, frame=0.0, hideshow=(), tread_uv=0.0,
             wire=False, instance=None, use_colors=True, static_mats=None):
        hidden = {}
        for name, vis in hideshow:
            hidden[name] = not vis
        prog['vertex_lighting'].value = False
        prog['use_colors'].value = use_colors
        inst = np.eye(4, dtype='f4') if instance is None else instance
        for part in self.parts:
            if hidden.get(part.short):
                continue
            if anim is not None and part.infl is None and not anim.visible(part.bone, frame):
                continue
            if part.infl is not None:
                part.skin(mats)
                M = inst
            else:
                src = static_mats if part.nospin and static_mats is not None else mats
                M = inst @ (src[part.bone] if part.bone < len(src) else np.eye(4, dtype='f4'))
            vao = part.gpu.vao(ctx, prog)
            prog['mvp'].write((view_proj @ M).T.astype('f4').copy().tobytes())
            prog['model'].write(M.T.astype('f4').copy().tobytes())
            prog['tint'].value = part.tint
            prog['has_tex'].value = part.gpu.tex is not None
            prog['uv_offset'].value = (tread_uv if part.tread else 0.0, 0.0)   # driving straight: all treads alike
            prog['house_alpha'].value = part.zhca
            prog['overlay_alpha'].value = part.overlay
            prog['house_color'].value = tuple(render.TEAM_COLOR)
            if part.gpu.tex is not None:
                part.gpu.tex.use(0)
            prog['flat_color'].value = (0, 0, 0, 0)
            prog['z_bias'].value = 0.0
            vao.render()
            if wire:
                ctx.wireframe = True
                prog['flat_color'].value = (0.05, 0.05, 0.05, 1.0)
                prog['z_bias'].value = 0.0005
                vao.render()
                ctx.wireframe = False
        prog['uv_offset'].value = (0.0, 0.0)
        prog['house_alpha'].value = False
        prog['overlay_alpha'].value = False


def _stray_triangles(mesh):
    """Triangles of a wheel mesh that lie wholly outside the wheel (asset slips, e.g. three roof
    triangles in the Avenger's TIRE02). The wheel spins about the bone's Y axis, so the radius is
    measured in X/Z; the wheel itself is taken as the inner 85% of vertices. Returns a bool mask."""
    P, T = mesh.positions, mesh.triangles
    r = np.linalg.norm(P[:, [0, 2]], axis=1)
    if len(r) < 8:
        return None
    wheel = np.percentile(r, 85) * 1.25
    return (r[T] > wheel).all(1)


def anim_frame(anim, mode, t, speed=1.0):
    """Frame number for time t (s) in a W3DModelDraw AnimationMode. ONCE modes hold the end
    for a moment and then restart, so a viewer keeps showing them."""
    if anim is None:
        return 0.0
    n, rate = anim.frames, anim.rate * speed
    f = t * rate
    if mode in ('MANUAL',):
        return 0.0
    if mode in ('ONCE', 'ONCE_BACKWARDS'):
        cycle = n + rate * 1.0          # one second hold on the last frame
        f = min(f % cycle, n - 1)
    elif mode == 'PING_PONG':
        f = f % (2 * n - 2) if n > 1 else 0
        f = f if f < n else 2 * n - 2 - f
    else:
        f = f % n
    if mode.endswith('BACKWARDS'):
        f = n - 1 - f
    return float(f)


def procedural(model, draw_module, state, t, moving, turret_sweep, wheel_speed=6.0, axes=None):
    """Extra per-bone rotations: spinning tires (Rotate_Y like W3DTruckDraw) and a sweeping turret
    (Rotate_Z on the turret bone, like W3DModelDraw's turret handling)."""
    extra = {}
    if moving and draw_module is not None:
        for name in draw_module.tires:
            i = model.bone_index(name)
            if i >= 0:
                extra[i] = _rot((axes or {}).get(i, 'y'), t * wheel_speed)
    if turret_sweep and state is not None:
        if state.turret:
            i = model.bone_index(state.turret)
            if i >= 0:
                extra[i] = _rot('z', np.radians(70) * np.sin(t * 0.8))
        if state.turret_pitch:
            i = model.bone_index(state.turret_pitch)
            if i >= 0:
                extra[i] = _rot('y', -np.radians(12) * (0.5 + 0.5 * np.sin(t * 1.3)))
    return extra
