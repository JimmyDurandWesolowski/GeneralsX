# Plan: visual upgrade and multithreading for Generals Zero Hour

Based on TheSuperHackers/GeneralsGameCode at `8aaa4f73` (2026-11-11), cloned to `./GeneralsGameCode`.
Nothing has been built or profiled yet. Effort figures are estimates.

---

## 1. Findings in the code

### Rendering
- The renderer lives in `Core/Libraries/Source/WWVegas/WW3D2`: 173 files, about 73k lines. `dx8wrapper.cpp/.h` alone is 5.8k lines.
- **Upstream is already building a backend abstraction.** `WW3D2/Renderer.h` is a static `Renderer` class. Device queries, Clear, Viewport, Gamma and Transforms already go through it (#3453, #3417, #3418, #3419; the latest landed on 2026-11-07).
- More PRs are open: lights/fog (#3420), shader/material state (#3421), textures (#3422), buffers and draw calls (#3423), render targets (#3424) and 32-bit draw arguments (#3425). The DX9 migration is discussed in Discussion #1575.
- **The work left after that series is direct device access outside the wrapper.** About 200 call sites outside `dx8wrapper.cpp` call `_Get_D3D_Device8()`. Most are in:

  | File | Call sites | Notes |
  |---|---|---|
  | `W3DShaderManager.cpp` | 99 | Hand-written DX8 vertex/pixel shaders and texture-stage setups |
  | `Water/W3DWater.cpp` | 37 | Also creates shaders |
  | `W3DTreeBuffer.cpp` | 14 | |
  | `Shadow/W3DVolumetricShadow.cpp`, `W3DProjectedShadow.cpp` | 12 | Stencil shadows |
  | `HeightMap.cpp`, `W3DSmudge.cpp`, `W3DSnow.cpp`, `W3DMouse.cpp`, others | ~35 | |

  69 files reference raw D3D types in total.

### Threading
- The engine loop (`GeneralsMD/.../GameEngine.cpp:878`) runs on one thread in this order: Radar, Audio, GameClient, MessageStream, Network, then GameLogic and `GameClient::step`.
- These parts already use threads: the texture loader (`textureloader.cpp`), screenshots (#1785), GameSpy networking and audio. `WWLib/thread.h` provides `ThreadClass` and `mutex.h`.
- **Hard constraint: determinism.** Game logic must produce bit-identical results, or multiplayer desyncs and retail replays break. CI checks this with the replays in `GeneralsReplays/`, which need a VC6 optimized build. Logic code therefore must still compile on **VC6** (so no `std::thread`) and must keep the same evaluation order.
- The logic and client hot spots are big files: `AIPathfind.cpp` (7.5k lines), `PartitionManager.cpp` (5.9k), `Drawable.cpp` (5.7k) and `ParticleSys.cpp` (3.8k).
- Tracy profiling exists (the `win32-profile` and `mingw-w64-i686-profile` presets), with about 120 instrumented zones.

### Project rules (`AI_POLICY.md`), which shape how we work
- A human must author, understand and defend every PR. AI-generated code must be disclosed, and the PR description must be written by the human.
- Autonomous agents may not open PRs or comment. Large AI-assisted PRs from new contributors are discouraged, and design should be agreed first in a Discussion, Issue or Discord.
- **So my role is to analyze, prototype and help you understand the code. You submit small PRs you can explain.**

---

## 2. Guiding decisions

1. **Visual changes affect only the client, so they're safe.** Rendering never feeds game logic, so visual upgrades keep retail and multiplayer compatibility.
2. **Follow upstream's `Renderer` path; don't fork the renderer.** A private Vulkan rewrite would conflict with every upstream rendering PR.
3. **Measure before threading.** Profile a large battle first. The hot spot decides which threading work pays off.
4. **Thread in order of risk:** client side first, then a render thread, and game logic last.

---

## 3. Phases

### Phase 0: Baseline (≈1 week)
- Build with `scripts/docker-build.sh` (VC6 under Wine in Docker; Docker is installed). Also try the `mingw-w64-i686` preset for a faster development loop.
- Run under Wine with DXVK on your Quadro M4000 (Xorg plus the NVIDIA proprietary driver; Vulkan driver present).
- Run the replay compatibility check (`-jobs 4 -headless -replay`) as a regression gate.
- Profile with Tracy: an 8-player skirmish late in the game, plus a heavy replay. **Output: a breakdown of frame time across logic, client update and rendering, and the top 10 hot spots.**

### Phase 1: Agree with upstream (in parallel, ongoing)
- Read Discussion #1575 and PRs #3420–#3425. Join Discord.
- Post your intentions: which backend comes next (DX9, bgfx or Vulkan) and which threading areas maintainers would accept.
- Make sure every later step is a small PR that fits their roadmap.

### Phase 2: Finish the backend abstraction (≈1–2 months, many small PRs)
- Help land #3420–#3425 by testing, reviewing and rebasing.
- Then move the ~200 direct `_Get_D3D_Device8()` call sites behind `Renderer`, one subsystem per PR, from easiest to hardest: Mouse, Snow, Smudge, HeightMap, TreeBuffer, Shadows, Water, then ShaderManager.
- `W3DShaderManager` is the hard part. Its DX8 assembly shaders and texture-stage combiners need a backend-neutral "material/effect" description.
- **Done when:** nothing outside `dx8wrapper`/backend code includes `d3d8.h`.

### Phase 3: A second render backend (≈2–4 months)
- **Use whichever backend upstream chooses.** DX9 is the stated first step and the least risky.
- For Linux, keep using DXVK (DX8/DX9 to Vulkan). No native Vulkan backend is needed to run well on your machine.
- If you want native Vulkan or cross-platform support later, **bgfx** gives Vulkan, Metal and DX11 from one backend. Writing a Vulkan backend by hand means doing yourself everything DXVK does now (pipeline caching, barriers, memory).
- Replace the fixed-function pipeline with shaders. This is required for every backend after DX9.

### Phase 4: Visual upgrades (client only; some can start now)

| Upgrade | Needs Phase 3? | Effort |
|---|---|---|
| Anisotropic filtering, MSAA | No, DX8 supports both | Small |
| Widescreen/high-DPI UI scaling (check what upstream has already) | No | Medium |
| Higher-resolution textures and models | No; asset work in TheSuperHackers/GeneralsGamePatch | Art effort |
| Post-processing: tone mapping, bloom, colour grading, FXAA/SMAA | Yes, needs render-to-texture plus shaders | Medium |
| Shadow maps (soft, filtered) replacing volumetric/projected shadows | Yes | Medium–large |
| Better water: reflections, normal maps | Yes | Medium |
| Better terrain lighting: normal maps, per-pixel lighting | Yes, needs a shader pipeline | Large |

Every upgrade needs an option toggle, so players can keep the original look and low-end machines still work.

### Phase 5: Threading (a separate track; can start right after Phase 0)

**T1: Client-side parallelism (low risk, retail-safe)**
- Particle system update and vertex generation (`ParticleSys.cpp`)
- Drawable and client updates: animation, interpolation, visibility/culling (`Drawable.cpp`, `W3DScene.cpp`)
- Building sort and render lists, terrain and tree buffer updates
- More asynchronous asset loading (the texture loader thread is the existing pattern)
- Method: a small job system on `ThreadClass`. Split the data per frame, with no shared mutable state. Watch for uses of `GameClientRandomValue`, which must stay out of logic.

**T2: Render thread (medium risk, needs Phase 2–3)**
- Once `Renderer` is the only gateway, record draw commands on the main thread and submit them on a render thread. That overlaps the next logic/client frame with GPU submission.

**T3: Game logic (high risk; probably wait until retail compatibility may be broken)**
- Candidates: pathfinding queries, partition-manager spatial queries, and AI evaluations computed in parallel then **applied in a fixed, deterministic order**.
- Must compile on VC6 and keep x87 floating-point results identical.
- Each change is gated by replay CI. One desync means the change is reverted.

---

## 4. Effort and order (summary)

```
Phase 0 Baseline+profile ─┐
Phase 1 Upstream alignment ┼─ ongoing
                           ├─ Phase 4a quick visuals (AF/MSAA/UI) ─────────────┐
                           ├─ Phase 5 T1 client threading ────────────────────┤
                           └─ Phase 2 abstraction ─ Phase 3 backend ─┬─ Phase 4b shader visuals
                                                                     └─ Phase 5 T2 render thread
                                                       (later) Phase 5 T3 logic threading
```

Realistic total for one part-time contributor with my help: **6–12 months** for Phases 0–4 plus T1/T2. The upstream review pace will matter more than coding speed.

## 5. Main risks
- **Upstream picks a different direction.** Mitigation: Phase 1 first; work in small PRs.
- **Rendering differences that are hard to spot by eye** (terrain blending, water, shadows). Mitigation: screenshot-diff tests against DX8 output on fixed replays and camera positions.
- **The VC6 constraint limits modern C++ in shared code.** Mitigation: keep new backends and job-system internals in files that only build with modern compilers, where upstream allows that.
- **Threading logic causes desyncs.** Mitigation: defer it; replay CI on every change.

## 6. Immediate next steps
1. Build with Docker and run under Wine with DXVK (Phase 0).
2. Run a Tracy profile of a large battle, then revisit this plan with real numbers.
3. Read Discussion #1575 and PRs #3420–#3425, then introduce yourself on Discord with a short proposal.
4. A good first PR: route `W3DMouse` or `W3DSnow` device calls through `Renderer`. It's small and teaches the pattern.
