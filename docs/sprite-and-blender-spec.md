# Vehicle Sprites, Blender Rig & Procedural Audio Specification

## 1. 8-Directional Isometric Vehicles (`vehicles/generate_haulers.py`)

Both `ore_truck.png` (6-wheeled rover) and `ore_walker.png` (6-legged hexapod walker with alternating tripod gait) are rendered via a pure-Python orthographic box/strut painter supersampled at `4x` (`160x128` downscaled via Lanczos to `40x32`).

- **Atlas dimensions:** `160 x 512` RGBA (`4` cols × `16` rows of `40 x 32` px).
- **Indexing:** `col = animFrame (0..3)`, `row = (0 if loaded else 8) + dirIndex`.
- **Headings (`dirIndex 0..7`):** `E, SE, S, SW, W, NW, N, NE`.
- **Exact road axis alignment:** OutpostHD's tile footprint is `128 x 55`, so diagonal screen angles use:
  ```python
  ISO_Y_SCALE = 55.0 / 128.0       # ~0.4297
  ISO_ANG = math.atan2(27.5, 64.0) # ~23.25 deg
  ```
  World yaw is pre-compensated (`atan2(sin(a) / ISO_Y_SCALE, cos(a))`) so vehicles track straight down isometric roads without crabbing.
- **Lighting:** Upper-left directional light `(-0.52, -0.45, 0.72)` normalized, matching existing OutpostHD structure sprites.

## 2. Blender 4.x Cycles Isometric Rig (`blender/`)

Both Blender scripts run headless (`blender -b -P ...`) with zero local path dependencies and share a matched dimetric setup:

- **Camera:** Orthographic, Euler rotation `(60 deg, 0 deg, 45 deg)` (`XYZ`), positioned along `-forward * dist` from target.
- **Structures (`render_structure.py`):**
  - Renders `hero_full.png` (with 4-way corrugated tube airlocks, ideal for guide plates) and `hero_upper.png` (superstructure only, for compositing onto native 4-way tube bases).
  - 3-point lighting: warm upper-left key sun (`3.6`), cool upper-right fill sun (`1.05`), subtle warm ground bounce (`0.42`).
  - Color management: `Standard` view transform with `Medium High Contrast` look and `exposure = 0.15` so metallic gunmetal plates keep crisp industrial contrast without washed-out Filmic highlights.
- **Isometric Micro-Props (`render_isometric_props.py`):**
  - Uses a flat-shaded `bmesh` workflow (`use_smooth = False`) with a `shadow_catcher` ground plane so sprites ground naturally on transparent RGBA alpha.
  - Renders each slot at `256x256` inside a temporary directory, downscales to `64x64` via Lanczos, applies a subtle `UnsharpMask(radius=0.8, percent=115, threshold=2)` to match 1990s pre-rendered sprite crispness, and packs all 10 variants into `isometric_props.png` (`640x64`).

## 3. Procedural Audio Synthesis (`audio/generate_audio.py`)

Zero external sample libraries or DAW projects required — every sound is synthesized deterministically in pure Python stdlib and mastered through `ffmpeg` (`libvorbis`):

- **5 ambient music tracks (`music/*.ogg`, 56–60 s each):**
  - `game_frontier` (D Dorian), `game_subterranean` (A Minor), `game_horizon` (C Lydian), `game_deep_orbit` (F# Minor), `game_starlight_forge` (E Minor).
  - Architecture: detuned sub-bass drone + fifth, cross-fading 4-voice chord pads modulated by slow breathing LFOs, seeded crystalline shimmer bells, followed by `ffmpeg` high/low-pass filtering, warm EQ tilt, multi-tap `aecho` reverb, and `3.5–4.5 s` boundary fades.
- **17 tactile gameplay SFX (`sfx/*.ogg`):**
  - Clean tonal envelopes (no harsh white noise) covering UI click/hover, structure/tube placement, robot deploy, bulldoze rumble, turn advance, research complete, warning/critical alerts, lander descent beacon, invalid action, depth switch, Mass Driver electromagnetic charge + launch, colony event pulse, discovery chime, and C-Lydian victory fanfare.
