# W3D before/after viewer

Reads models and textures straight from the Zero Hour Steam archives (read-only) and compares
Original | Auto-smooth normals | Smooth + PN-triangle geometry.

    cd ~/GeneralsX/tools/w3dviewer
    .venv/bin/python viewer.py render avcrusader      # comparison sheets -> ~/GeneralsX/Mods/viewer-output/
    .venv/bin/python viewer.py view avcrusader        # interactive window
    .venv/bin/python viewer.py lighting avcrusader    # game-like vs enhanced lighting on a small scene

Options: `--level N` (PN segments per edge), `--smooth-angle DEG`, `--vertex-lighting` (light per
vertex like the 2003 engine), `--mod file.big` (e.g. an HD texture mod), `--show-fx`.

Interactive keys: mouse drag = orbit, wheel = zoom, M = smooth-only / smooth+PN, +/- = level,
[ ] = smooth angle, W = wireframe, V = per-vertex lighting, S = screenshot, Q = quit.

Files: `w3d.py` (W3D reader), `assets.py` (.big lookup), `pn.py` (auto-smooth + PN), `render.py`
(OpenGL), `lighting.py` (shadow maps, sky occlusion, tone mapping), `viewer.py` (CLI). This comparison viewer
skips skinned meshes and animations; the unit viewer below handles both.

## Unit viewer (any unit, health states, animations)

    .venv/bin/pip install imgui==2.0.0 PyOpenGL                      # once (already done here)
    .venv/bin/python unitviewer.py                                   # browser window
    .venv/bin/python unitviewer.py --unit AmericaInfantryRanger --health REALLYDAMAGED --flags MOVING
    .venv/bin/python unitviewer.py sheet GLAVehicleScudLauncher      # PNG grid: health x idle/moving/attacking
    .venv/bin/python unitviewer.py shot AmericaTankCrusader --flags MOVING --time 0.5 --turret

Lists all 1,682 objects of INIZH.big by INI name, filtered by type/side/search. Per unit: health (full,
damaged, badly damaged, rubble), any condition the INI defines (attacking, firing, dying, cheering...),
an always-available Moving toggle, turret sweep, animation clip/frame/speed, team colour, wireframe and
a "Visual mods" switch that loads ModelAOGeo.big + SharpMips.big. Mouse drag orbits, wheel zooms,
S saves a screenshot to ~/GeneralsX/Mods/viewer-output/units/.

What follows the engine source: condition-state parsing and inheritance (W3DModelDraw), state choice
(SparseMatchFinder: most matching flags, then fewest extra), ordered Hide/ShowSubObject, animation
channels incl. timecoded compressed ones and visibility bits (HTreeClass::Anim_Update), tire bones spun
with Rotate_Y (W3DTruckDraw), TREADSL/R UV scrolling (W3DTankDraw), ZHCA_ team colour through
texture alpha (W3DAssetManager). Skins are deformed on the CPU. Not done: particle effects, transition
animations between states, aircraft/projectile special draws, upgrade sub-objects added by other modules.
Files: `unitdb.py` (INI catalogue), `posed.py` (bones, skins, procedural motion), `unitviewer.py` (UI,
imgui + glfw); `w3d.py` reads skins (VERTEX_INFLUENCES), HLOD skeleton names and animations.

## Game mods built from these tools (2026-11-12)

    .venv/bin/python aobake.py --out ~/GeneralsX/Mods/build/ao --shard 0/4   # x4 in parallel, ~5 min
    .venv/bin/python sharpmips.py --out ~/GeneralsX/Mods/build/mips          # ~4 min
    .venv/bin/python ../bigtools/bigpack.py ~/GeneralsX/Mods/build/ao   ~/GeneralsX/Mods/enhanced/ModelAO.big
    .venv/bin/python ../bigtools/bigpack.py ~/GeneralsX/Mods/build/mips ~/GeneralsX/Mods/enhanced/SharpMips.big
    .venv/bin/python compare.py --mod ~/GeneralsX/Mods/enhanced/ModelAO.big avcrusader abbtcmdhqa

- `aobake.py`: ambient occlusion per vertex, stored as W3D DCG vertex colours in every visible pass
  (base + paint blended over an env map; additive glow passes untouched) (engine multiplies
  ambient+diffuse by them, see MeshMatDescClass::Post_Load_Process). Skips skins, hidden, prelit,
  additive and emissive meshes; see-through (alpha-test/blend) meshes don't occlude.
  Surfaces facing up (ground pads, courtyards, roofs) keep only 40% of the occlusion and never go
  below 0.7: the game lights them mostly from the sun above, and their big triangles would smear a
  dark wall-foot corner over the whole face (`UP_SOFTEN`, `UP_FLOOR`).
- `sharpmips.py`: keeps DDS level 0 byte-identical, rebuilds mips 1..n with linear-light Lanczos +
  unsharp mask (what you see at RTS zoom). `dxt.py` = DXT1/3/5 decoder + Pillow encoder.
- `compare.py`: stock vs mod sheet, close-up and in-game pixel size; uses the game's real mip chain.
- Toggle in game: `GX_MODS="ao mips"` (default) / `"ao"` / `"mips"` / `none` with ~/GeneralsX/play-zh.sh.
- `geobake.py` (pilot, 24 vehicles + variants): rounds cylindrical parts (barrels, wheels, missiles;
  hexagon-aware, rejects track loops via radius check, keeps painted hubs) and adds thin bevel
  strips on convex edges the artist made hard (smooth-shaded edges and TREAD meshes are skipped).
  Output is re-baked with aobake and merged into ModelAOGeo.big (`GX_MODS="geo mips"`).
      .venv/bin/python geobake.py --out ~/GeneralsX/Mods/build/geo --filter '^(avcrusader|nvbtmstr)' --bevel 0.012

- Tracks and wheels (`geobake.py --tracks [--wheels-only]`): TREADS* strips get Bezier fillets at
  every bend (6 cuts per bend, texture mapping kept, also closed loops and twisted damaged tracks),
  and the hull follows: hull vertices on a track corner move onto the curve and hull edges along the
  track are cut at the same points (sealed seam). `--wheels-only` rounds only TIRE*/WHEEL* meshes.
  Full rebuild of ModelAOGeo.big (pilot = full geometry, every other vehicle = tracks + wheels, AO
  re-baked): `~/GeneralsX/tools/modbuild/build_geo.sh` (~10 min). Note: the in-game Crusader is
  AVLeopard and the Scorpion UVLiteTank (AVCrusader is an unused file); both are in the pilot now.
