#!/usr/bin/env python3
"""Unit viewer: browse every unit of Zero Hour by its INI name, switch health (full / damaged /
badly damaged / rubble), activity (moving, attacking, ... any condition the unit defines) and
play its animations, with procedural wheels, treads and turret like in the game.

    unitviewer.py                                  # interactive browser
    unitviewer.py --unit AmericaTankCrusader       # start on a unit
    unitviewer.py shot AmericaInfantryRanger --health REALLYDAMAGED --flags MOVING --time 0.4
    unitviewer.py sheet GLAVehicleScudLauncher AmericaInfantryRanger    # health x activity grid PNG
Options: --mods (load ~/GeneralsX/Mods/enhanced archives: ModelAOGeo + SharpMips), --mod X.big
"""
import argparse
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assets as assets_mod  # noqa: E402
import posed  # noqa: E402
import render  # noqa: E402
import unitdb  # noqa: E402

ENHANCED = [os.path.expanduser('~/GeneralsX/Mods/enhanced/' + f) for f in ('ModelAOGeo.big', 'SharpMips.big')]
CATEGORIES = [('Vehicles & aircraft', {'VEHICLE'}), ('Infantry', {'INFANTRY'}), ('Buildings', {'STRUCTURE'}),
              ('Props & other', None), ('Everything', 'ALL')]
TEAM_COLORS = [('Blue', (0.25, 0.45, 1.0)), ('Red', (0.9, 0.15, 0.1)), ('Green', (0.2, 0.75, 0.2)),
               ('Yellow', (0.95, 0.85, 0.15)), ('Orange', (1.0, 0.5, 0.1)), ('Purple', (0.6, 0.25, 0.85)),
               ('Cyan', (0.2, 0.85, 0.9)), ('Pink', (1.0, 0.5, 0.75))]
MOVE_SPEED = 20.0   # world units/s of the scrolling ground when "Moving"


class Stage:
    """One unit in one condition: every model draw module resolved to a posed model + animation."""

    def __init__(self, ctx, assets, cache, unit, flags, show_fx=False, gpu_cache=None, textures=None):
        self.unit, self.flags, self.items = unit, set(flags), []
        gpu_cache = {} if gpu_cache is None else gpu_cache
        for d in unit.draws:
            st = d.pick(self.flags)
            if st is None or not st.model:
                continue
            key = (st.model.lower(), show_fx, tuple(d.tires))
            if key not in gpu_cache:
                m = cache.model(st.model)
                gpu_cache[key] = posed.PosedModel(ctx, m, assets, show_fx, textures, d.tires) if m is not None else None
            pm = gpu_cache[key]
            if pm is None:
                continue
            anims = [(n, cache.animation(n)) for n in st.animations]
            anims = [(n, a) for n, a in anims if a is not None]
            self.items.append(dict(draw=d, state=st, model=pm, anims=anims, anim_idx=0))
        self.main = self.items[0] if self.items else None

    @property
    def triangles(self):
        return sum(it['model'].triangles for it in self.items)

    def bounds(self):
        if not self.main:
            return np.zeros(3), 10.0
        return self.main['model'].center, self.main['model'].radius

    def draw(self, ctx, prog, view_proj, t, speed=1.0, frame=None, moving=False, turret=False, wire=False,
             use_colors=True):
        for it in self.items:
            anim = it['anims'][it['anim_idx']][1] if it['anims'] else None
            f = frame if frame is not None and it is self.main else posed.anim_frame(anim, it['state'].mode, t, speed)
            pm = it['model']
            extra = posed.procedural(pm.model, it['draw'], it['state'], t, moving, turret, axes=pm.spin_axes)
            mats = pm.matrices(anim, f, extra)
            static = pm.matrices(anim, f, posed.procedural(pm.model, it['draw'], it['state'], t, False, turret)) if extra else mats
            # W3DTankDraw: every tread's U offset -= TreadAnimationRate (per second) while driving straight
            tread = (-t * it['draw'].tread_rate) % 1.0 if moving and it['draw'].tread_rate else 0.0
            pm.draw(ctx, prog, view_proj, mats, anim, f, it['state'].hideshow, tread, wire, use_colors=use_colors,
                    static_mats=static)

    def current_anim(self):
        if not self.main or not self.main['anims']:
            return None, None
        return self.main['anims'][self.main['anim_idx']]


class Ground:
    """Line grid on z=0 that scrolls backwards under a moving unit."""

    def __init__(self, ctx, prog, half=200.0, step=10.0):
        self.step = step
        n = int(half / step)
        lines = []
        for i in range(-n, n + 1):
            lines += [(-half, i * step), (half, i * step), (i * step, -half), (i * step, half)]
        xy = np.array(lines, 'f4')
        data = np.zeros((len(xy), 11), 'f4')
        data[:, :2] = xy
        data[:, 5] = 1
        self.vbo = ctx.buffer(data.tobytes())
        self.vao = ctx.vertex_array(prog, [(self.vbo, '3f 3f 2f 3f', 'in_pos', 'in_normal', 'in_uv', 'in_color')])

    def draw(self, ctx, prog, view_proj, offset_x):
        import moderngl
        M = np.eye(4, dtype='f4')
        M[0, 3] = -(offset_x % self.step)
        prog['mvp'].write((view_proj @ M).T.copy().tobytes())
        prog['model'].write(M.T.copy().tobytes())
        prog['flat_color'].value = (0.22, 0.25, 0.21, 1.0)
        prog['z_bias'].value = 0.0
        self.vao.render(moderngl.LINES)
        prog['flat_color'].value = (0, 0, 0, 0)


def view_proj(center, radius, yaw, pitch, zoom, aspect):
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    dist = radius * 3.2 / zoom
    eye = center + dist * np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    return render.perspective(30, aspect, dist * 0.05, dist * 6) @ render.look_at(
        eye.astype('f4'), np.asarray(center, 'f4'))


def make_assets(args):
    mods = list(args.mod or [])
    if args.mods:
        mods = [m for m in ENHANCED if os.path.exists(m)] + mods
    return assets_mod.Assets(mods=mods)


def health_flags(name):
    name = (name or '').upper()
    return set() if name in ('', 'FULL', 'NONE') else {name}


# ---------------------------------------------------------------- offscreen (shot / sheet)

def _offscreen(size):
    import moderngl
    ctx = moderngl.create_standalone_context()
    ctx.enable(moderngl.DEPTH_TEST)
    r = render.Renderer(ctx)
    ms = ctx.framebuffer(ctx.renderbuffer((size, size), samples=4), ctx.depth_renderbuffer((size, size), samples=4))
    out = ctx.framebuffer(ctx.renderbuffer((size, size)), ctx.depth_renderbuffer((size, size)))
    return ctx, r, ms, out


def _render_tile(ctx, r, ms, out, ground, stage, size, t, moving, turret, yaw, pitch, zoom):
    ms.use(); ctx.clear(0.42, 0.45, 0.40)
    c, rad = stage.bounds()
    vp = view_proj(c, rad, yaw, pitch, zoom, 1.0)
    ground.draw(ctx, r.prog, vp, t * MOVE_SPEED if moving else 0)
    stage.draw(ctx, r.prog, vp, t, moving=moving, turret=turret)
    ctx.copy_framebuffer(out, ms)
    return Image.frombytes('RGB', (size, size), out.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def shot(args):
    units = unitdb.load_units()
    ctx, r, ms, out = _offscreen(args.size)
    a = make_assets(args)
    cache, ground = posed.ModelCache(a), Ground(ctx, r.prog)
    flags = health_flags(args.health) | {f.upper() for f in (args.flags or '').split(',') if f}
    for name in args.units:
        stage = Stage(ctx, a, cache, units[name], flags, args.show_fx)
        img = _render_tile(ctx, r, ms, out, ground, stage, args.size, args.time, 'MOVING' in flags, args.turret,
                           args.yaw, args.pitch, args.zoom)
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, f"{name}-{'-'.join(sorted(flags)) or 'FULL'}-t{args.time:g}.png")
        img.save(path)
        n, anim = stage.current_anim()
        print(path, f'{stage.triangles} tris', n, anim.frames if anim else '')


def sheet(args):
    """Rows = health levels the unit defines, columns = idle / moving / attacking at a few times."""
    units = unitdb.load_units()
    size = args.size
    ctx, r, ms, out = _offscreen(size)
    a = make_assets(args)
    cache, ground = posed.ModelCache(a), Ground(ctx, r.prog)
    for name in args.units:
        u = units[name]
        d = u.main_draw()
        flags = set(d.all_flags())
        healths = [(lbl, f) for lbl, f in unitdb.HEALTH if not f or f & flags]
        attack = next((f for f in ('USING_WEAPON_A', 'FIRING_A', 'ATTACKING') if f in flags), None)
        cols = [('idle', set(), 0.0), ('idle', set(), 0.7), ('moving', {'MOVING'}, 0.3), ('moving', {'MOVING'}, 0.6)]
        if attack:
            cols += [(attack.lower(), {attack}, 0.2), (attack.lower(), {attack}, 0.5)]
        img = Image.new('RGB', (size * len(cols), (size + 22) * len(healths) + 26), (30, 30, 30))
        dr = ImageDraw.Draw(img)
        dr.text((8, 6), u.name, fill='white')
        for row, (hl, hf) in enumerate(healths):
            for col, (cl, cf, t) in enumerate(cols):
                stage = Stage(ctx, a, cache, u, hf | cf, args.show_fx)
                tile = _render_tile(ctx, r, ms, out, ground, stage, size, t, 'MOVING' in cf, bool(attack and attack in cf),
                                    args.yaw, args.pitch, args.zoom)
                y = 26 + row * (size + 22)
                img.paste(tile, (col * size, y + 22))
                an, anim = stage.current_anim()
                dr.text((col * size + 6, y + 4), f"{hl} / {cl} t={t:g}s  {an.split('.')[-1] if an else ''}", fill=(210, 210, 210))
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, f'{name}-states.png')
        img.save(path)
        print(path)


# ---------------------------------------------------------------- interactive

def interactive(args):
    import glfw
    import imgui
    import moderngl
    from imgui.integrations.glfw import GlfwRenderer

    units = unitdb.load_units()
    names = sorted(units)
    sides = ['All sides'] + sorted({u.side for u in units.values() if u.side})
    if not glfw.init():
        raise SystemExit('glfw init failed')
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3); glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    glfw.window_hint(glfw.SAMPLES, 4)
    win = glfw.create_window(1600, 900, 'Zero Hour unit viewer', None, None)
    glfw.make_context_current(win); glfw.swap_interval(0 if args.autoshot else 1)
    ctx = moderngl.create_context()
    imgui.create_context()
    gui = GlfwRenderer(win)
    r = render.Renderer(ctx)
    ground = Ground(ctx, r.prog)

    S = dict(filter='', cat=0, side=0, unit=args.unit if args.unit in units else 'AmericaTankCrusader',
             health=0, flags=set(), playing=True, speed=1.0, t=0.0, frame=None, turret=False,
             wire=False, ao=True, mods=args.mods, team=0, yaw=-60.0, pitch=30.0, zoom=1.0, drag=None,
             show_fx=args.show_fx, stage=None, dirty=True, assets_dirty=True)
    S['flags'] = {f.upper() for f in (args.flags or '').split(',') if f}
    S['health'] = next((i for i, (_, hf) in enumerate(unitdb.HEALTH) if hf == health_flags(args.health)), 0)
    S['turret'] = args.turret
    start_cat = units[S['unit']].category
    S['cat'] = next((i for i, (_, c) in enumerate(CATEGORIES) if isinstance(c, set) and start_cat in c), 3)
    S['scroll_to'] = True
    frames = 0
    holder = {}

    def rebuild():
        if S['assets_dirty']:
            args.mods = S['mods']
            holder['assets'] = make_assets(args)
            holder['cache'] = posed.ModelCache(holder['assets'])
            holder['gpu'], holder['tex'] = {}, {}
            S['assets_dirty'] = False
        u = units[S['unit']]
        flags = set(unitdb.HEALTH[S['health']][1]) | S['flags']
        S['stage'] = Stage(ctx, holder['assets'], holder['cache'], u, flags, S['show_fx'], holder['gpu'], holder['tex'])
        S['t'], S['frame'], S['dirty'] = 0.0, None, False

    def visible_names():
        f = S['filter'].lower()
        cat = CATEGORIES[S['cat']][1]
        side = sides[S['side']]
        out = []
        for n in names:
            u = units[n]
            if f and f not in n.lower():
                continue
            if side != 'All sides' and u.side != side:
                continue
            c = u.category
            if cat == 'ALL' or (cat is None and c not in ('VEHICLE', 'INFANTRY', 'STRUCTURE')) or (cat and cat != 'ALL' and c in cat):
                out.append(n)
        return out

    last = time.time()
    while not glfw.window_should_close(win):
        glfw.poll_events()
        gui.process_inputs()
        now = time.time(); dt = now - last; last = now
        if S['dirty'] or S['assets_dirty']:
            rebuild()
        stage = S['stage']
        if S['playing']:
            S['t'] += dt * S['speed']

        imgui.new_frame()
        w_, h_ = glfw.get_framebuffer_size(win)
        io = imgui.get_io()

        # ---- unit list
        imgui.set_next_window_position(0, 0); imgui.set_next_window_size(330, h_)
        imgui.begin('Units', flags=imgui.WINDOW_NO_MOVE | imgui.WINDOW_NO_RESIZE | imgui.WINDOW_NO_COLLAPSE)
        ch, S['filter'] = imgui.input_text('search', S['filter'], 64)
        if ch:
            S['scroll_to'] = True
        ch, S['cat'] = imgui.combo('type', S['cat'], [c[0] for c in CATEGORIES])
        ch2, S['side'] = imgui.combo('side', S['side'], sides)
        vis = visible_names()
        imgui.text(f'{len(vis)} units')
        imgui.begin_child('list', 0, 0, border=True)
        for n in vis:
            clicked, _ = imgui.selectable(n, n == S['unit'])
            if n == S['unit'] and S['scroll_to']:
                imgui.set_scroll_here_y(0.3)
                S['scroll_to'] = False
            if clicked and n != S['unit']:
                S['unit'], S['flags'], S['health'], S['dirty'] = n, set(), 0, True
        imgui.end_child()
        imgui.end()

        # ---- controls
        u = units[S['unit']]
        d = u.main_draw()
        all_flags = d.all_flags() if d else []
        imgui.set_next_window_position(w_ - 360, 0); imgui.set_next_window_size(360, h_)
        imgui.begin('State', flags=imgui.WINDOW_NO_MOVE | imgui.WINDOW_NO_RESIZE | imgui.WINDOW_NO_COLLAPSE)
        imgui.text(u.name)
        imgui.text_disabled(f'{u.side or "-"}  {u.category}  {stage.triangles if stage else 0} triangles')
        if stage:
            for it in stage.items:
                imgui.text_disabled(f"  {it['draw'].kind}: {it['state'].model}")
        imgui.separator()
        imgui.text('Health')
        for i, (label, hf) in enumerate(unitdb.HEALTH):
            defined = not hf or bool(hf & set(all_flags))
            if imgui.radio_button(label + ('' if defined else ' (same look)'), S['health'] == i):
                S['health'], S['dirty'] = i, True
        imgui.separator()
        imgui.text('Activity / conditions')
        other = [f for f in all_flags if f not in unitdb.HEALTH_FLAGS and f != 'MOVING']
        if not other:
            imgui.text_disabled('  (no other states defined)')
        imgui.begin_child('flags', 0, min(260, 24 * len(other) + 8), border=False)
        for f in other:
            ch, on = imgui.checkbox(f, f in S['flags'])
            if ch:
                S['flags'] = (S['flags'] | {f}) if on else (S['flags'] - {f})
                S['dirty'] = True
        imgui.end_child()
        imgui.separator()
        imgui.text('Movement')
        ch, on = imgui.checkbox('Moving (wheels, treads, walk/fly cycle)', 'MOVING' in S['flags'])
        if ch:
            S['flags'] = (S['flags'] | {'MOVING'}) if on else (S['flags'] - {'MOVING'})
            S['dirty'] = True
        _, S['turret'] = imgui.checkbox('Turret sweep', S['turret'])
        imgui.separator()
        imgui.text('Animation')
        if stage and stage.main and stage.main['anims']:
            m = stage.main
            labels = [n.split('.')[-1] + f" ({a.frames} f)" for n, a in m['anims']]
            ch, m['anim_idx'] = imgui.combo('clip', m['anim_idx'], labels)
            if ch:
                S['t'] = 0.0
            name, anim = m['anims'][m['anim_idx']]
            imgui.text_disabled(f"mode {m['state'].mode}, {anim.rate} fps, {anim.duration:.2f} s")
            if imgui.button('Pause' if S['playing'] else 'Play'):
                S['playing'] = not S['playing']
                S['frame'] = None
            imgui.same_line()
            if imgui.button('Restart'):
                S['t'], S['frame'] = 0.0, None
            cur = posed.anim_frame(anim, m['state'].mode, S['t'], 1.0) if S['frame'] is None else S['frame']
            ch, val = imgui.slider_float('frame', cur, 0, max(anim.frames - 1, 1), '%.0f')
            if ch:
                S['frame'], S['playing'] = val, False
        else:
            imgui.text_disabled('  (no animation in this state)')
            if imgui.button('Pause' if S['playing'] else 'Play'):
                S['playing'] = not S['playing']
        _, S['speed'] = imgui.slider_float('speed', S['speed'], 0.1, 3.0, '%.1fx')
        imgui.separator()
        imgui.text('Display')
        ch, S['mods'] = imgui.checkbox('Visual mods (AO + geometry + sharp mips)', S['mods'])
        if ch:
            S['assets_dirty'] = True
        _, S['ao'] = imgui.checkbox('Show baked vertex colours', S['ao'])
        _, S['wire'] = imgui.checkbox('Wireframe', S['wire'])
        ch, S['team'] = imgui.combo('team colour', S['team'], [c[0] for c in TEAM_COLORS])
        ch, S['show_fx'] = imgui.checkbox('Effect meshes (muzzle flashes...)', S['show_fx'])
        if ch:
            S['dirty'] = True
        imgui.separator()
        imgui.text_disabled('drag = orbit, wheel = zoom, S = screenshot')
        imgui.end()

        # ---- camera input outside the panels
        if not io.want_capture_mouse:
            if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
                x, y = glfw.get_cursor_pos(win)
                if S['drag']:
                    px, py = S['drag']
                    S['yaw'] -= (x - px) * 0.4
                    S['pitch'] = float(np.clip(S['pitch'] + (y - py) * 0.3, -10, 89))
                S['drag'] = (x, y)
            else:
                S['drag'] = None
            if io.mouse_wheel:
                S['zoom'] = float(np.clip(S['zoom'] * (1.1 ** io.mouse_wheel), 0.2, 8))
        if not io.want_capture_keyboard and imgui.is_key_pressed(glfw.KEY_S):
            img = Image.frombytes('RGB', (w_, h_), ctx.screen.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            path = os.path.join(args.out, f"{S['unit']}-screenshot.png")
            os.makedirs(args.out, exist_ok=True); img.save(path); print('saved', path)

        # ---- 3D view between the panels
        if S['dirty']:
            rebuild(); stage = S['stage']
        ctx.screen.use()
        ctx.viewport = (0, 0, w_, h_)
        ctx.clear(0.42, 0.45, 0.40)
        ctx.enable(moderngl.DEPTH_TEST)
        vx, vw = 330, max(w_ - 330 - 360, 50)
        ctx.viewport = (vx, 0, vw, h_)
        render.TEAM_COLOR = TEAM_COLORS[S['team']][1]
        for part_owner in (stage.items if stage else []):
            for p in part_owner['model'].parts:
                if p.tint != (1, 1, 1):
                    p.tint = p.gpu.tint = render.TEAM_COLOR
        c, rad = stage.bounds() if stage else (np.zeros(3), 10)
        vp = view_proj(c, rad, S['yaw'], S['pitch'], S['zoom'], vw / max(h_, 1))
        moving = 'MOVING' in S['flags']
        ground.draw(ctx, r.prog, vp, S['t'] * MOVE_SPEED if moving else 0)
        if stage:
            stage.draw(ctx, r.prog, vp, S['t'], 1.0, S['frame'], moving, S['turret'], S['wire'], S['ao'])
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.viewport = (0, 0, w_, h_)
        imgui.render()
        gui.render(imgui.get_draw_data())
        frames += 1
        if args.autoshot and frames == int(os.environ.get("GX_SHOT_FRAME", 90)):   # test hook: save the whole window and quit
            img = Image.frombytes('RGB', (w_, h_), ctx.screen.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            img.save(args.autoshot); print('saved', args.autoshot)
            glfw.set_window_should_close(win, True)
        glfw.swap_buffers(win)
    try:
        gui.shutdown()   # PyOpenGL can lose its function pointers at exit; nothing to clean up then
    except Exception:
        pass
    glfw.terminate()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', nargs='?', default='view', choices=['view', 'shot', 'sheet'])
    ap.add_argument('units', nargs='*', help='INI object names, e.g. AmericaTankCrusader')
    ap.add_argument('--unit', help='unit to show first (view mode)')
    ap.add_argument('--health', default='FULL', help='FULL, DAMAGED, REALLYDAMAGED or RUBBLE')
    ap.add_argument('--flags', default='', help='comma separated condition flags, e.g. MOVING,USING_WEAPON_A')
    ap.add_argument('--time', type=float, default=0.0, help='seconds into the animation (shot)')
    ap.add_argument('--turret', action='store_true', help='sweep the turret')
    ap.add_argument('--mods', action='store_true', help='load the enhanced visual mod archives')
    ap.add_argument('--mod', action='append', help='extra .big archive(s) to load first')
    ap.add_argument('--show-fx', action='store_true')
    ap.add_argument('--autoshot', help=argparse.SUPPRESS)
    ap.add_argument('--yaw', type=float, default=-60); ap.add_argument('--pitch', type=float, default=30)
    ap.add_argument('--zoom', type=float, default=1.0)
    ap.add_argument('--size', type=int, default=384)
    ap.add_argument('--out', default=os.path.expanduser('~/GeneralsX/Mods/viewer-output/units'))
    args = ap.parse_args()
    if args.mode == 'view' and args.units and not args.unit:
        args.unit = args.units[0]
    {'view': interactive, 'shot': shot, 'sheet': sheet}[args.mode](args)


if __name__ == '__main__':
    main()
