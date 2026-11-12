"""OpenGL (moderngl) renderer for W3D models: textured, lit, optional wireframe overlay."""
import numpy as np
from PIL import Image

import pn

VERT = """
#version 330
uniform mat4 mvp;
uniform mat4 model;
uniform vec3 light_dir;
uniform bool vertex_lighting;
uniform float z_bias;
uniform bool use_colors;
uniform vec2 uv_offset;
in vec3 in_pos; in vec3 in_normal; in vec2 in_uv; in vec3 in_color;
out vec3 v_normal; out vec2 v_uv; out float v_light; out vec3 v_color;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    gl_Position.z -= z_bias * gl_Position.w;
    v_normal = mat3(model) * in_normal;
    v_uv = in_uv + uv_offset;
    v_color = use_colors ? in_color : vec3(1.0);
    v_light = max(dot(normalize(v_normal), -light_dir), 0.0);   // used for per-vertex (game-like) mode
}
"""
FRAG = """
#version 330
uniform sampler2D tex;
uniform bool has_tex;
uniform bool vertex_lighting;
uniform vec3 light_dir;
uniform vec3 tint;
uniform vec4 flat_color;
uniform bool overlay_alpha;  // paint alpha-blended over an opaque shiny env pass (e.g. LAKEDUSK)
uniform vec3 shine_color;
uniform bool house_alpha;   // ZHCA_ textures: team colour shows through (1 - alpha), W3DAssetManager remapAlphaTexture32Bit
uniform vec3 house_color;
in vec3 v_normal; in vec2 v_uv; in float v_light; in vec3 v_color;
out vec4 color;
void main() {
    if (flat_color.a > 0.0) { color = flat_color; return; }
    vec4 base = has_tex ? texture(tex, v_uv) : vec4(0.7, 0.7, 0.7, 1.0);
    if (overlay_alpha) { base.rgb = mix(shine_color, base.rgb, base.a); base.a = 1.0; }
    if (house_alpha) { base.rgb = mix(base.rgb, house_color, 1.0 - base.a); base.a = 1.0; }
    if (base.a < 0.4) discard;
    float diffuse = vertex_lighting ? v_light : max(dot(normalize(v_normal), -light_dir), 0.0);
    vec3 lit = base.rgb * tint * v_color * (0.35 + 0.85 * diffuse);   // vertex colour scales ambient+diffuse like D3DMCS_COLOR1
    color = vec4(lit, 1.0);
}
"""

TEAM_COLOR = (0.25, 0.45, 1.0)   # blue team, like a USA player


def is_house_color(mesh):
    return 'HOUSECOLOR' in mesh.name.split('.')[-1].upper() or (mesh.texture or '').lower().startswith('housecolor')


def upload_texture(ctx, assets, name):
    """GPU texture for a W3D texture name (None if missing), with the game's own mip chain when it has one."""
    img = assets.texture(name)
    if img is None:
        return None
    # W3D stores v with 0 at the image bottom (OpenGL style), so the first uploaded row must be the bottom one
    tex = ctx.texture(img.size, 4, img.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes())
    tex.build_mipmaps(); tex.anisotropy = 16.0
    levels = assets.texture_levels(name)
    if levels and levels[0].shape[:2] == (img.size[1], img.size[0]):
        for i, lv in enumerate(levels[1:], 1):
            tex.write(np.ascontiguousarray(lv[::-1]).tobytes(), level=i)
    return tex


def look_at(eye, target, up=(0, 0, 1)):
    f = target - eye; f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov_deg, aspect, near, far):
    f = 1 / np.tan(np.radians(fov_deg) / 2)
    m = np.zeros((4, 4), np.float32)
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2], m[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


class Part:
    """One mesh on the GPU. Vertex arrays are created per shader program on first use."""

    def __init__(self, vbo, ibo, tex, matrix, tint):
        self.vbo, self.ibo, self.tex, self.matrix, self.tint, self._vaos = vbo, ibo, tex, matrix, tint, {}

    def vao(self, ctx, prog):
        if prog.glo not in self._vaos:
            attrs = ('in_pos', 'in_normal', 'in_uv', 'in_color')
            names = [n for n in attrs if n in prog]
            fmt = ' '.join(('3f' if n != 'in_uv' else '2f') if n in names else ('3x4' if n != 'in_uv' else '2x4')
                           for n in attrs)
            self._vaos[prog.glo] = ctx.vertex_array(prog, [(self.vbo, fmt, *names)], self.ibo)
        return self._vaos[prog.glo]


class GpuModel:
    """A model uploaded to the GPU in one processing variant."""

    def __init__(self, ctx, prog, model, assets, variant='original', level=3, smooth_angle=50.0, show_fx=False):
        self.parts, self.triangles, self.stats = [], 0, {'edges': 0, 'curved_edges': 0}
        mins, maxs = [], []
        for mesh, M in model.parts():
            short = mesh.name.split('.')[-1].upper()
            if not show_fx and ('FX' in short or 'MUZZLE' in short):
                continue
            if mesh.skin:
                continue  # skinned (infantry) meshes not supported yet
            pos, nrm, uv, tris, st = pn.process(mesh, smooth_angle, level,
                                                smooth=variant != 'original', tessellate=variant == 'pn')
            for k in self.stats:
                self.stats[k] += st[k]
            self.triangles += len(tris)
            world = (M[:3, :3] @ pos.T).T + M[:3, 3]
            mins.append(world.min(0)); maxs.append(world.max(0))
            if mesh.colors is not None and variant != 'pn':
                col = mesh.colors[mesh.triangles].reshape(-1, 3)
            else:
                col = np.ones((len(pos), 3), np.float32)
            data = np.hstack([pos, nrm, uv, col]).astype('f4')
            vbo = ctx.buffer(data.tobytes())
            ibo = ctx.buffer(tris.astype('u4').tobytes())
            tex = upload_texture(ctx, assets, mesh.texture)
            tint = TEAM_COLOR if is_house_color(mesh) else (1, 1, 1)
            self.parts.append(Part(vbo, ibo, tex, M.astype('f4'), tint))
        self.min, self.max = np.min(mins, 0), np.max(maxs, 0)
        self.center = (self.min + self.max) / 2
        self.radius = float(np.linalg.norm(self.max - self.min) / 2)

    def draw(self, ctx, prog, view_proj, wire=False, vertex_lighting=False, instance=None, use_colors=True):
        prog['vertex_lighting'].value = vertex_lighting
        if 'use_colors' in prog:
            prog['use_colors'].value = use_colors
        inst = np.eye(4, dtype='f4') if instance is None else instance
        for part in self.parts:
            vao, tex, tint, M = part.vao(ctx, prog), part.tex, part.tint, inst @ part.matrix
            prog['mvp'].write((view_proj @ M).T.copy().tobytes())
            prog['model'].write(M.T.copy().tobytes())
            prog['tint'].value = tint
            prog['has_tex'].value = tex is not None
            if 'house_alpha' in prog:
                prog['house_alpha'].value = False
            if 'overlay_alpha' in prog:
                prog['overlay_alpha'].value = False
            if tex is not None:
                tex.use(0)
            prog['flat_color'].value = (0, 0, 0, 0)
            prog['z_bias'].value = 0.0
            vao.render()
            if wire:
                ctx.wireframe = True
                prog['flat_color'].value = (0.05, 0.05, 0.05, 1.0)
                prog['z_bias'].value = 0.0005
                vao.render()
                ctx.wireframe = False


class Renderer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.prog['tex'].value = 0
        if 'shine_color' in self.prog:
            self.prog["shine_color"].value = (0.51, 0.47, 0.48)   # average colour of the LAKEDUSK env map
        light = np.array([-0.5, -0.6, -0.65], np.float32)
        self.prog['light_dir'].value = tuple(light / np.linalg.norm(light))

    def view_proj(self, gpu_model, yaw_deg, pitch_deg, zoom, aspect):
        yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
        dist = gpu_model.radius * 3.2 / zoom
        eye = gpu_model.center + dist * np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], np.float32)
        return perspective(30, aspect, dist * 0.05, dist * 4) @ look_at(eye.astype(np.float32), gpu_model.center.astype(np.float32))
