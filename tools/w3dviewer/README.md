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
(OpenGL), `lighting.py` (shadow maps, sky occlusion, tone mapping), `viewer.py` (CLI). Limitations: skinned meshes (infantry) and animations are skipped.

## Game mods built from these tools (2026-11-12)

    .venv/bin/python aobake.py --out ~/GeneralsX/Mods/build/ao --shard 0/4   # x4 in parallel, ~5 min
    .venv/bin/python sharpmips.py --out ~/GeneralsX/Mods/build/mips          # ~4 min
    .venv/bin/python ../bigtools/bigpack.py ~/GeneralsX/Mods/build/ao   ~/GeneralsX/Mods/enhanced/ModelAO.big
    .venv/bin/python ../bigtools/bigpack.py ~/GeneralsX/Mods/build/mips ~/GeneralsX/Mods/enhanced/SharpMips.big
    .venv/bin/python compare.py --mod ~/GeneralsX/Mods/enhanced/ModelAO.big avcrusader abbtcmdhqa

- `aobake.py`: ambient occlusion per vertex, stored as W3D DCG vertex colours (engine multiplies
  ambient+diffuse by them, see MeshMatDescClass::Post_Load_Process). Skips skins, hidden, prelit,
  additive and emissive meshes; see-through (alpha-test/blend) meshes don't occlude.
- `sharpmips.py`: keeps DDS level 0 byte-identical, rebuilds mips 1..n with linear-light Lanczos +
  unsharp mask (what you see at RTS zoom). `dxt.py` = DXT1/3/5 decoder + Pillow encoder.
- `compare.py`: stock vs mod sheet, close-up and in-game pixel size; uses the game's real mip chain.
- Toggle in game: `GX_MODS="ao mips"` (default) / `"ao"` / `"mips"` / `none` with ~/GeneralsX/play-zh.sh.
- `geobake.py` (pilot, 24 vehicles + variants): rounds cylindrical parts (barrels, wheels, missiles;
  hexagon-aware, rejects track loops via radius check, keeps painted hubs) and adds thin bevel
  strips on convex edges the artist made hard (smooth-shaded edges and TREAD meshes are skipped).
  Output is re-baked with aobake and merged into ModelAOGeo.big (`GX_MODS="geo mips"`).
      .venv/bin/python geobake.py --out ~/GeneralsX/Mods/build/geo --filter '^(avcrusader|nvbtmstr)' --bevel 0.012
