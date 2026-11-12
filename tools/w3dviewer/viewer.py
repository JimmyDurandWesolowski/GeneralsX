#!/usr/bin/env python3
"""W3D before/after viewer for C&C Generals Zero Hour models.

Batch comparison sheet (offscreen):
    viewer.py render avcrusader [--level 3] [--smooth-angle 50] [--out DIR] [--mod X.big]
Interactive side-by-side window:
    viewer.py view avcrusader [same options]

Variants: original | auto-smooth (normals only) | smooth + PN (normals + curved geometry)
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assets as assets_mod  # noqa: E402
import render  # noqa: E402
import w3d  # noqa: E402

VARIANTS = [('original', 'Original'), ('smooth', 'Auto-smooth normals'), ('pn', 'Smooth + PN geometry')]
ANGLES = [(-60, 35, 'front-left'), (0, 12, 'side, low'), (150, 50, 'rear-right, RTS height')]


def load(args):
    a = assets_mod.Assets(mods=args.mod or [])
    return a, w3d.load(a.model_bytes(args.model), args.model)


def render_sheet(args):
    import moderngl
    a, model = load(args)
    ctx = moderngl.create_standalone_context()
    ctx.enable(moderngl.DEPTH_TEST)
    r = render.Renderer(ctx)
    size = args.size
    fbo = ctx.framebuffer(ctx.renderbuffer((size, size), samples=0), ctx.depth_renderbuffer((size, size)))
    gpus = {v: render.GpuModel(ctx, r.prog, model, a, v, args.level, args.smooth_angle, args.show_fx) for v, _ in VARIANTS}
    ref = gpus['original']

    os.makedirs(args.out, exist_ok=True)
    for wire in (False, True):
        sheet = Image.new('RGB', (size * 3, (size + 28) * len(ANGLES) + 34), (30, 30, 30))
        draw = ImageDraw.Draw(sheet)
        for col, (v, label) in enumerate(VARIANTS):
            draw.text((col * size + 8, 8), f"{label}  ({gpus[v].triangles} tris)", fill='white')
        for row, (yaw, pitch, aname) in enumerate(ANGLES):
            for col, (v, _) in enumerate(VARIANTS):
                fbo.use(); ctx.clear(0.42, 0.45, 0.40)
                gpus[v].draw(ctx, r.prog, r.view_proj(ref, yaw, pitch, args.zoom, 1.0), wire, args.vertex_lighting)
                img = Image.frombytes('RGB', (size, size), fbo.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                y = 34 + row * (size + 28)
                sheet.paste(img, (col * size, y + 28))
                draw.text((col * size + 8, y + 8), aname, fill=(200, 200, 200))
        name = f"{args.model}-{'wire' if wire else 'shaded'}.png"
        sheet.save(os.path.join(args.out, name))
        print(os.path.join(os.path.abspath(args.out), name))

    # how big the unit really is in game: a ~80 px tall render, enlarged without smoothing
    small = 96
    sfbo = ctx.framebuffer(ctx.renderbuffer((small, small), samples=0), ctx.depth_renderbuffer((small, small)))
    strip = Image.new('RGB', (small * 4 * 3, small * 4 + 30), (30, 30, 30))
    for col, (v, label) in enumerate(VARIANTS):
        sfbo.use(); ctx.clear(0.42, 0.45, 0.40)
        gpus[v].draw(ctx, r.prog, r.view_proj(ref, 150, 50, 1.0, 1.0), False, args.vertex_lighting)
        img = Image.frombytes('RGB', (small, small), sfbo.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        strip.paste(img.resize((small * 4, small * 4), Image.NEAREST), (col * small * 4, 30))
        ImageDraw.Draw(strip).text((col * small * 4 + 8, 8), f"{label} - actual in-game size x4", fill='white')
    name = f"{args.model}-ingame-scale.png"
    strip.save(os.path.join(args.out, name))
    print(os.path.join(os.path.abspath(args.out), name))
    st = gpus['pn'].stats
    print(f"edges: {st['edges']}, curved by PN: {st['curved_edges']}; triangles: "
          + ", ".join(f"{v} {g.triangles}" for v, g in gpus.items()))


def _rot_z(deg, x, y):
    a = np.radians(deg)
    m = np.eye(4, dtype='f4')
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    m[0, 3], m[1, 3] = x, y
    return m


def lighting_sheet(args):
    """Game-like vs enhanced lighting on a small scene: close-up, RTS view, real in-game pixel size."""
    import moderngl
    import lighting
    a, model = load(args)
    ctx = moderngl.create_standalone_context()
    ctx.enable(moderngl.DEPTH_TEST)
    r = render.Renderer(ctx)
    layout = [(0, 0, 0), (-50, 34, 35), (46, -30, -60)]           # three units: x, y, yaw
    scenes = {}
    for variant in ('original', 'smooth'):
        gm = render.GpuModel(ctx, r.prog, model, a, variant, smooth_angle=args.smooth_angle, show_fx=args.show_fx)
        lift = -float(gm.min[2])                                   # stand on the ground
        units = [(gm, _rot_z(yaw, x, y) @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, lift], [0, 0, 0, 1]], 'f4'))
                 for x, y, yaw in layout]
        scenes[variant] = lighting.Scene(ctx, a, units)
        scenes[variant].bake()
    columns = [('Game-like (2003 engine)', 'original', 0, True),
               ('Enhanced lighting', 'original', 1, False),
               ('Enhanced + smooth normals', 'smooth', 1, False)]
    size = args.size
    ms = ctx.framebuffer(ctx.renderbuffer((size, size), samples=4), ctx.depth_renderbuffer((size, size), samples=4))
    out = ctx.framebuffer(ctx.renderbuffer((size, size)), ctx.depth_renderbuffer((size, size)))
    small = size // 3
    ms_s = ctx.framebuffer(ctx.renderbuffer((small, small), samples=4), ctx.depth_renderbuffer((small, small), samples=4))
    out_s = ctx.framebuffer(ctx.renderbuffer((small, small)), ctx.depth_renderbuffer((small, small)))

    def shot(scene, mode, vlight, yaw, pitch, zoom, target, big=True):
        fb_ms, fb = (ms, out) if big else (ms_s, out_s)
        n = size if big else small
        vp = _unit_view(r, scene, yaw, pitch, zoom) if target == 'unit' else _scene_view(scene, yaw, pitch, zoom)
        scene.render(fb_ms, vp, mode, vlight)
        ctx.copy_framebuffer(fb, fb_ms)
        return Image.frombytes('RGB', (n, n), fb.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    rows = [('close-up', lambda s, m, v: shot(s, m, v, -55, 28, 1.0, 'unit')),
            ('RTS camera', lambda s, m, v: shot(s, m, v, 135, 52, 1.0, 'scene')),
            ('RTS camera at real in-game pixel size (x3)',
             lambda s, m, v: shot(s, m, v, 135, 52, 1.0, 'scene', big=False).resize((small * 3, small * 3), Image.NEAREST))]
    sheet = Image.new('RGB', (size * 3, 34 + len(rows) * (size + 28)), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    for col, (label, variant, mode, vlight) in enumerate(columns):
        draw.text((col * size + 8, 8), label, fill='white')
        for row, (rname, fn) in enumerate(rows):
            y = 34 + row * (size + 28)
            draw.text((col * size + 8, y + 8), rname, fill=(200, 200, 200))
            sheet.paste(fn(scenes[variant], mode, vlight), (col * size, y + 28))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(os.path.abspath(args.out), f"{args.model}-lighting.png")
    sheet.save(path)
    print(path)


def _unit_view(r, scene, yaw, pitch, zoom):
    gm, inst = scene.units[0]
    center = (inst @ np.append(gm.center, 1))[:3].astype('f4')
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    dist = gm.radius * 3.2 / zoom
    eye = center + dist * np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], 'f4')
    return render.perspective(30, 1.0, dist * 0.05, dist * 4) @ render.look_at(eye.astype('f4'), center)


def _scene_view(scene, yaw, pitch, zoom):
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    dist = scene.radius * 3.0 / zoom
    eye = scene.center + dist * np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], 'f4')
    return render.perspective(30, 1.0, dist * 0.05, dist * 4) @ render.look_at(eye.astype('f4'), scene.center)


def interactive(args):
    import glfw
    import moderngl
    a, model = load(args)
    if not glfw.init():
        raise SystemExit('glfw init failed')
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3); glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.SAMPLES, 4)
    win = glfw.create_window(1600, 800, f'W3D viewer - {args.model}', None, None)
    glfw.make_context_current(win); glfw.swap_interval(1)
    ctx = moderngl.create_context()
    ctx.enable(moderngl.DEPTH_TEST)
    r = render.Renderer(ctx)
    state = dict(yaw=-60.0, pitch=35.0, zoom=1.0, wire=False, vlight=args.vertex_lighting,
                 variant='pn', level=args.level, angle=args.smooth_angle, drag=None, dirty=True)
    gpus = {}

    def rebuild():
        gpus['original'] = render.GpuModel(ctx, r.prog, model, a, 'original', show_fx=args.show_fx)
        gpus['right'] = render.GpuModel(ctx, r.prog, model, a, state['variant'], state['level'], state['angle'], args.show_fx)
        label = dict(VARIANTS)[state['variant']]
        glfw.set_window_title(win, f"{args.model}: Original ({gpus['original'].triangles} tris)  |  {label}, "
                                   f"level {state['level']}, smooth angle {state['angle']:.0f} ({gpus['right'].triangles} tris)"
                                   f"   [M]ode [+/-]level [[/]]angle [W]ire [V]ertex-light [S]creenshot [Q]uit")
        state['dirty'] = False

    def on_key(w, key, sc, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key in (glfw.KEY_Q, glfw.KEY_ESCAPE): glfw.set_window_should_close(w, True)
        elif key == glfw.KEY_W: state['wire'] = not state['wire']
        elif key == glfw.KEY_V: state['vlight'] = not state['vlight']
        elif key == glfw.KEY_M: state['variant'] = 'smooth' if state['variant'] == 'pn' else 'pn'; state['dirty'] = True
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD): state['level'] = min(state['level'] + 1, 8); state['dirty'] = True
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT): state['level'] = max(state['level'] - 1, 2); state['dirty'] = True
        elif key == glfw.KEY_RIGHT_BRACKET: state['angle'] = min(state['angle'] + 5, 90); state['dirty'] = True
        elif key == glfw.KEY_LEFT_BRACKET: state['angle'] = max(state['angle'] - 5, 5); state['dirty'] = True
        elif key == glfw.KEY_S:
            w_, h_ = glfw.get_framebuffer_size(win)
            img = Image.frombytes('RGB', (w_, h_), ctx.screen.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            path = os.path.abspath(f"{args.model}-screenshot.png"); img.save(path); print('saved', path)

    def on_button(w, button, action, mods):
        state['drag'] = glfw.get_cursor_pos(w) if action == glfw.PRESS else None

    def on_move(w, x, y):
        if state['drag']:
            px, py = state['drag']
            state['yaw'] -= (x - px) * 0.4
            state['pitch'] = float(np.clip(state['pitch'] + (y - py) * 0.3, -10, 89))
            state['drag'] = (x, y)

    def on_scroll(w, dx, dy):
        state['zoom'] = float(np.clip(state['zoom'] * (1.1 ** dy), 0.3, 6))

    glfw.set_key_callback(win, on_key); glfw.set_mouse_button_callback(win, on_button)
    glfw.set_cursor_pos_callback(win, on_move); glfw.set_scroll_callback(win, on_scroll)
    while not glfw.window_should_close(win):
        if state['dirty']:
            rebuild()
        w_, h_ = glfw.get_framebuffer_size(win)
        ctx.screen.use(); ctx.viewport = (0, 0, w_, h_); ctx.clear(0.42, 0.45, 0.40)
        half = w_ // 2
        vp = r.view_proj(gpus['original'], state['yaw'], state['pitch'], state['zoom'], half / max(h_, 1))
        for i, key in enumerate(('original', 'right')):
            ctx.viewport = (i * half, 0, half, h_)
            gpus[key].draw(ctx, r.prog, vp, state['wire'], state['vlight'])
        glfw.swap_buffers(win); glfw.poll_events()
    glfw.terminate()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['render', 'view', 'lighting'])
    ap.add_argument('model', help='model name without extension, e.g. avcrusader')
    ap.add_argument('--level', type=int, default=3, help='PN segments per edge (2-8)')
    ap.add_argument('--smooth-angle', type=float, default=50.0, help='faces closer than this (degrees) are smoothed together')
    ap.add_argument('--vertex-lighting', action='store_true', help='light per vertex like the 2003 engine')
    ap.add_argument('--mod', action='append', help='extra .big archive(s) to load first, e.g. an HD texture mod')
    ap.add_argument('--show-fx', action='store_true', help='also draw effect cards (muzzle flashes etc.)')
    ap.add_argument('--zoom', type=float, default=1.0)
    ap.add_argument('--size', type=int, default=512, help='tile size in pixels (render mode)')
    ap.add_argument('--out', default=os.path.expanduser('~/GeneralsX/Mods/viewer-output'))
    args = ap.parse_args()
    {'render': render_sheet, 'view': interactive, 'lighting': lighting_sheet}[args.mode](args)


if __name__ == '__main__':
    main()
