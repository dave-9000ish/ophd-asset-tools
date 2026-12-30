# ophd-asset-tools

A standalone, **100% procedural** asset-generation toolkit for [OutpostHD](https://github.com/OutpostUniverse/OPHD) (and compatible `128x55` isometric colony builders).

Every generator produces deterministic game assets directly from math and code — **no AI-generated images, no baked binary blobs, and no upstream `OPHD-data` assets bundled**. Licensed under BSD 3-Clause to match OutpostHD.

---

## What's Inside

| Module | Tool | Dependencies | Outputs |
| --- | --- | --- | --- |
| **Seamless Planetary Terrain** | [`terrain/generate_terrain.py`](terrain/generate_terrain.py) | Python 3 + Pillow | `2048x1024` (`16x16`) toroidal terrain atlases for `mars`, `mercury`, and `ganymede` + offline map previews |
| **8-Dir Isometric Vehicles** | [`vehicles/generate_haulers.py`](vehicles/generate_haulers.py) | Python 3 + Pillow | `160x512` (`4x16`) animated spritesheets: `ore_truck.png` (6-wheel rover) & `ore_walker.png` (tripod-gait hexapod) |
| **Ambient Music & SFX** | [`audio/generate_audio.py`](audio/generate_audio.py) | Python 3 stdlib + `ffmpeg` | 5 stereo Ogg Vorbis ambient tracks (`56–60 s`) + 17 tactile gameplay SFX |
| **Blender Structure Rig** | [`blender/render_structure.py`](blender/render_structure.py) | Blender 4.x (Cycles) + Pillow | Orthographic `2:1` structure template (`hero_full.png` & `hero_upper.png`) demonstrated on an Atmosphere Processor |
| **Blender Isometric Props** | [`blender/render_isometric_props.py`](blender/render_isometric_props.py) | Blender 4.x (Cycles) + Pillow | `640x64` (`10x1`) micro-prop sheet: sedge, basalt outcrops, conifers, taiga clusters, & hydro-telemetry buoys |

### Technical Specifications
- **[Terrain Atlas Spec](docs/terrain-atlas-spec.md)** — `16x16` layout, exact `128x55` diamond mask, toroidal sampling, seam-safe interior lift, 4-bitmask edge-blending, `4px` RGB edge-bleed (`GL_LINEAR` anti-halo), and reference C++ draw loop.
- **[Vehicle, Blender & Audio Spec](docs/sprite-and-blender-spec.md)** — isometric road-axis math (`atan2(27.5, 64.0)`), Cycles camera/lighting calibration, and synth/mastering pipeline.

---

## Previews

### Seamless Planetary Terrain (`terrain/generate_terrain.py`)

![Terrain Overview](docs/previews/terrain_overview.png)

| Mars (*Iani Chaos*) | Ganymede (*Uruk Sulcus / Galileo Regio*) | Mercury (*Ray Crater Plains*) |
| :---: | :---: | :---: |
| ![Mars Close-Up](docs/previews/terrain_mars_close.png) | ![Ganymede Close-Up](docs/previews/terrain_ganymede_close.png) | ![Mercury Close-Up](docs/previews/terrain_mercury_close.png) |

### 8-Directional Isometric Haulers (`vehicles/generate_haulers.py`)

| Ore Haul Truck (`ore_truck.png`) | Hexapod Ore Walker (`ore_walker.png`) |
| :---: | :---: |
| ![Ore Truck Preview](docs/previews/ore_truck_preview.png) | ![Ore Walker Preview](docs/previews/ore_walker_preview.png) |

### Blender 4.x Cycles Isometric Rig (`blender/`)

![Atmosphere Processor Rig Preview](docs/previews/blender_structure.png)

![Isometric Micro-Props Preview](docs/previews/blender_props.png)

---

## Quickstart

```bash
python3 -m pip install -r requirements.txt
```

### Generate Individual Asset Suites

```bash
# Seamless terrain atlases + previews (optionally pass --maps-dir /path/to/OPHD/data/maps)
python3 terrain/generate_terrain.py \
  --out-dir out/tsets_hd \
  --preview out/terrain_overview.png \
  --closeups-dir out/closeups

# 8-directional haul truck & hexapod walker spritesheets
python3 vehicles/generate_haulers.py \
  --out-dir out/robots \
  --preview-dir out/vehicle_previews

# Procedural ambient music + SFX (requires ffmpeg with libvorbis)
python3 audio/generate_audio.py --out-dir out/audio
# or SFX only (~1-2 seconds):
python3 audio/generate_audio.py --out-dir out/audio --sfx-only

# Blender 4.x Cycles headless renders
blender -b -P blender/render_structure.py -- \
  --out-dir out/blender_structure --samples 64
blender -b -P blender/render_isometric_props.py -- \
  --out-dir out/blender_props --samples 48
```

Or use the included `Makefile` shortcuts (`make terrain`, `make vehicles`, `make audio`, `make audio-sfx`, `make blender`, `make previews`, `make all`).

---

## Upstream Attribution & License

Inspired by and designed for **[OutpostHD](https://github.com/OutpostUniverse/OPHD)** by Leeor Dicker and the Outpost Universe contributors.

Released under the [BSD 3-Clause License](LICENSE.md).
