"""Lighting prototypes for the Generals look, rendered offscreen.

Compares, on a small scene (units on textured ground):
  * Game-like:  per-vertex Lambert sun + flat ambient + hard shadows (like the 2003 DX8 engine
                with stencil shadow volumes)
  * Enhanced:   per-pixel lighting in linear space, hemisphere sky/ground ambient, sky occlusion
                (ambient occlusion incl. contact shadows on the ground), soft sun shadows (PCF),
                a little specular, ACES tone mapping
  * Enhanced + auto-smoothed normals (from pn.py)

Sky occlusion technique: render the scene's depth from N directions spread over the sky
hemisphere into one depth atlas; each pixel counts from how many directions it is visible,
weighted by its normal. It is the same test as a shadow map, done N times, so it runs on
anything that can do shadow maps (also DX9-class hardware) and can be precomputed for static
objects or updated a few directions per frame.
"""
import numpy as np

import render

DEPTH_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
void main() { gl_Position = mvp * vec4(in_pos, 1.0); }
"""
DEPTH_FS = """
#version 330
void main() {}
"""

LIT_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 model;
uniform vec3 sun_dir;          // direction the light travels (pointing down)
uniform bool vertex_lighting;
in vec3 in_pos; in vec3 in_normal; in vec2 in_uv;
out vec3 v_world; out vec3 v_normal; out vec2 v_uv; out float v_lambert;
void main() {
    vec4 w = model * vec4(in_pos, 1.0);
    v_world = w.xyz;
    v_normal = normalize(mat3(model) * in_normal);
    v_uv = in_uv;
    v_lambert = max(dot(v_normal, -sun_dir), 0.0);
    gl_Position = mvp * vec4(in_pos, 1.0);
}
"""
LIT_FS = """
#version 330
#define MAX_AO 64
uniform sampler2D tex;      uniform bool has_tex;   uniform vec3 tint;
uniform sampler2D sun_map;  uniform mat4 sun_vp;    uniform vec3 sun_dir;   uniform float sun_texel;
uniform sampler2D ao_atlas; uniform mat4 ao_vp[MAX_AO]; uniform vec3 ao_dir[MAX_AO];
uniform int ao_count;       uniform vec2 ao_grid;   uniform float ao_bias;
uniform int mode;           // 0 = game-like, 1 = enhanced
uniform float normal_offset;
in vec3 v_world; in vec3 v_normal; in vec2 v_uv; in float v_lambert;
out vec4 color;

const vec2 POISSON[12] = vec2[](vec2(-0.326,-0.406), vec2(-0.840,-0.074), vec2(-0.696, 0.457),
    vec2(-0.203, 0.621), vec2( 0.962,-0.195), vec2( 0.473,-0.480), vec2( 0.519, 0.767),
    vec2( 0.185,-0.893), vec2( 0.507, 0.064), vec2( 0.896, 0.412), vec2(-0.322,-0.933), vec2(-0.792,-0.598));

vec3 to_map(mat4 vp, vec3 p) { vec4 c = vp * vec4(p, 1.0); return c.xyz / c.w * 0.5 + 0.5; }

float sun_visibility(vec3 p, bool soft) {
    vec3 s = to_map(sun_vp, p);
    if (any(lessThan(s.xy, vec2(0.0))) || any(greaterThan(s.xy, vec2(1.0)))) return 1.0;
    float bias = 0.0005;
    if (!soft) return s.z - bias <= texture(sun_map, s.xy).r ? 1.0 : 0.0;
    float lit = 0.0;
    for (int i = 0; i < 12; i++)
        lit += s.z - bias <= texture(sun_map, s.xy + POISSON[i] * sun_texel * 2.5).r ? 1.0 : 0.0;
    return lit / 12.0;
}

float sky_visibility(vec3 p, vec3 n) {
    float vis = 0.0, total = 0.0;
    for (int i = 0; i < ao_count; i++) {
        float w = max(dot(n, -ao_dir[i]), 0.0);     // cosine weight: light arriving from that direction
        if (w <= 0.0) continue;
        vec3 s = to_map(ao_vp[i], p);
        vec2 tile = vec2(mod(float(i), ao_grid.x), floor(float(i) / ao_grid.x));
        vec2 uv = (tile + clamp(s.xy, 0.001, 0.999)) / ao_grid;
        vis += w * (s.z - ao_bias <= texture(ao_atlas, uv).r ? 1.0 : 0.0);
        total += w;
    }
    return total > 0.0 ? vis / total : 1.0;
}

vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }

void main() {
    vec4 t = has_tex ? texture(tex, v_uv) : vec4(0.6, 0.6, 0.6, 1.0);
    if (t.a < 0.4) discard;
    vec3 n = normalize(v_normal);
    if (!gl_FrontFacing) n = -n;
    vec3 p = v_world + n * normal_offset;                       // normal offset against shadow acne

    if (mode == 0) {                                            // game-like
        vec3 albedo = t.rgb * tint;
        float sun = v_lambert * sun_visibility(p, false);
        color = vec4(albedo * (vec3(0.42) + vec3(0.78) * sun), 1.0);
        return;
    }
    vec3 albedo = pow(t.rgb * tint, vec3(2.2));                  // linear space
    vec3 L = -sun_dir;
    float sun = max(dot(n, L), 0.0) * sun_visibility(p, true);
    vec3 sky = mix(vec3(0.28, 0.24, 0.20), vec3(0.55, 0.65, 0.85), n.z * 0.5 + 0.5);   // ground bounce .. sky
    float occl = pow(sky_visibility(p, n), 1.6);
    if (mode == 2) { color = vec4(vec3(occl), 1.0); return; }                    // debug: sky occlusion only
    if (mode == 3) { color = vec4(vec3(sun_visibility(p, true)), 1.0); return; } // debug: sun shadow only
    vec3 view = normalize(vec3(0.0, 0.0, 1.0) - L * 0.0);     // spec uses a fixed high camera-ish vector
    vec3 h = normalize(L + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(dot(n, h), 0.0), 40.0) * 0.18 * sun;
    vec3 c = albedo * (sky * occl * 1.1 + vec3(1.0, 0.93, 0.80) * 2.2 * sun) + vec3(spec);
    color = vec4(pow(aces(c * 0.62), vec3(1.0 / 2.2)), 1.0);
}
"""


def ortho(half_w, half_h, near, far):
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 1] = 1 / half_w, 1 / half_h
    m[2, 2], m[2, 3] = -2 / (far - near), -(far + near) / (far - near)
    return m


def light_view_proj(direction, center, radius):
    d = direction / np.linalg.norm(direction)
    up = (0, 0, 1) if abs(d[2]) < 0.99 else (0, 1, 0)
    eye = center - d * radius * 3
    return ortho(radius, radius, radius * 0.5, radius * 6) @ render.look_at(eye.astype('f4'), center.astype('f4'), up)


def hemisphere_dirs(count):
    """Directions light travels (pointing down) spread over the sky, Fibonacci spiral."""
    dirs, golden = [], np.pi * (3 - np.sqrt(5))
    for i in range(count):
        z = 0.08 + 0.92 * (1 - (i + 0.5) / count)      # elevation from ~5 deg to zenith
        r = np.sqrt(1 - z * z)
        a = i * golden
        dirs.append((-r * np.cos(a), -r * np.sin(a), -z))
    return np.array(dirs, np.float32)


class Ground:
    def __init__(self, ctx, assets, half_size, texture='TLSand01a.tga', tile=40.0):
        s = half_size
        pos = np.array([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]], np.float32)
        nrm = np.tile([0, 0, 1], (4, 1)).astype(np.float32)
        uv = pos[:, :2] / tile
        img = assets.texture(texture)
        tex = ctx.texture(img.size, 4, img.tobytes()); tex.build_mipmaps(); tex.anisotropy = 16.0
        tex.repeat_x = tex.repeat_y = True
        vbo = ctx.buffer(np.hstack([pos, nrm, uv]).astype('f4').tobytes())
        ibo = ctx.buffer(np.array([0, 1, 2, 0, 2, 3], 'u4').tobytes())
        self.parts = [render.Part(vbo, ibo, tex, np.eye(4, dtype='f4'), (1, 1, 1))]


class Scene:
    """Units (GpuModel + instance matrices) standing on a ground plane."""

    def __init__(self, ctx, assets, units, ground_half=60.0):
        self.ctx, self.units = ctx, units           # units: list of (GpuModel, 4x4 instance matrix)
        self.ground = Ground(ctx, assets, ground_half)
        self.depth_prog = ctx.program(vertex_shader=DEPTH_VS, fragment_shader=DEPTH_FS)
        self.prog = ctx.program(vertex_shader=LIT_VS, fragment_shader=LIT_FS)
        for name, unit in (('tex', 0), ('sun_map', 1), ('ao_atlas', 2)):
            self.prog[name].value = unit
        pts = []
        for gm, inst in units:
            for c in (gm.min, gm.max):
                pts.append((inst @ np.append(c, 1))[:3])
        pts = np.array(pts)
        self.center = ((pts.min(0) + pts.max(0)) / 2).astype('f4')
        self.radius = float(np.linalg.norm(pts.max(0) - pts.min(0)) / 2) * 1.15
        sun = np.array([-0.5, -0.6, -0.65], np.float32)
        self.sun_dir = sun / np.linalg.norm(sun)

    def _draw_all(self, prog, view_proj, depth_only=False):
        for gm, inst in self.units + [(self.ground, np.eye(4, dtype='f4'))]:
            for part in gm.parts:
                M = inst @ part.matrix
                prog['mvp'].write((view_proj @ M).T.copy().tobytes())
                if not depth_only:
                    prog['model'].write(M.T.copy().tobytes())
                    prog['tint'].value = part.tint
                    prog['has_tex'].value = part.tex is not None
                    if part.tex is not None:
                        part.tex.use(0)
                part.vao(self.ctx, prog).render()

    def bake(self, sun_size=2048, ao_count=48, ao_tile=256):
        ctx = self.ctx
        # sun shadow map
        self.sun_vp = light_view_proj(self.sun_dir, self.center, self.radius * 1.6)
        self.sun_map = ctx.depth_texture((sun_size, sun_size))
        fbo = ctx.framebuffer(depth_attachment=self.sun_map)
        fbo.use(); fbo.clear(depth=1.0)
        self._draw_all(self.depth_prog, self.sun_vp, depth_only=True)
        # sky occlusion atlas
        cols = int(np.ceil(np.sqrt(ao_count)))
        rows = int(np.ceil(ao_count / cols))
        self.ao_grid = (cols, rows)
        self.ao_dirs = hemisphere_dirs(ao_count)
        self.ao_vps = [light_view_proj(d, self.center, self.radius) for d in self.ao_dirs]
        self.ao_atlas = ctx.depth_texture((cols * ao_tile, rows * ao_tile))
        afbo = ctx.framebuffer(depth_attachment=self.ao_atlas)
        afbo.use(); afbo.clear(depth=1.0)
        for i, vp in enumerate(self.ao_vps):
            afbo.viewport = ((i % cols) * ao_tile, (i // cols) * ao_tile, ao_tile, ao_tile)
            self._draw_all(self.depth_prog, vp, depth_only=True)
        for t in (self.sun_map, self.ao_atlas):
            t.compare_func = ''   # read raw depth in the shader
            t.repeat_x = t.repeat_y = False

    def render(self, fbo, view_proj, mode, vertex_lighting):
        p = self.prog
        p['mode'].value = mode
        p['sun_dir'].value = tuple(self.sun_dir)
        p['sun_vp'].write(self.sun_vp.T.copy().tobytes())
        p['sun_texel'].value = 1.0 / self.sun_map.size[0]
        p['ao_count'].value = len(self.ao_vps)
        p['ao_grid'].value = self.ao_grid
        p['ao_bias'].value = 0.0012
        p['normal_offset'].value = self.radius * 0.004
        max_ao = p['ao_vp'].array_length            # uniform arrays must be written in full
        vps = np.zeros((max_ao, 4, 4), 'f4'); vps[:len(self.ao_vps)] = [m.T for m in self.ao_vps]
        dirs = np.zeros((max_ao, 3), 'f4'); dirs[:len(self.ao_dirs)] = self.ao_dirs
        p['ao_vp'].write(vps.tobytes())
        p['ao_dir'].write(dirs.tobytes())
        self.sun_map.use(1); self.ao_atlas.use(2)
        fbo.use(); fbo.clear(0.42, 0.45, 0.40, 1.0, depth=1.0)
        self._draw_all(p, view_proj)
