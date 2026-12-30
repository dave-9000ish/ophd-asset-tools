# Seamless Toroidal Terrain Atlas Specification

This document describes the `2048x1024` RGBA terrain atlas produced by [`terrain/generate_terrain.py`](../terrain/generate_terrain.py) and how to integrate it into OutpostHD (or any compatible `128x55` isometric tile renderer).

## 1. Atlas Layout (`16 x 16` cells of `128 x 64` px)

| Rows | Layer | Columns (`0..15`) | Notes |
| --- | --- | --- | --- |
| `0` | Surface — `Dozed` | `4x4` toroidal (`col = (y & 3) * 4 + (x & 3)`) | Crisp soil plates, fine grit, subtle grader tracks |
| `1` | Surface — `Clear` | `4x4` toroidal | Plains, channels, tectonic sulci, or ray ejecta |
| `2` | Surface — `Rough` | `4x4` toroidal | Fractured cellular knobs or dense crater blankets |
| `3` | Surface — `Difficult` | `4x4` toroidal | Stratified mesas, ridges, or thrust scarps |
| `4` | Surface — `Impassable` | `4x4` toroidal | Massifs with seam-safe `20px` interior vertical lift |
| `5..9` | Underground — Tiers `0..4` | `4x4` toroidal | Darker palettes, `6px` interior lift on row `9` |
| `10` | Surface — Blend `Clear` | 4-bit cardinal mask (`0..15`) | Dust-drift tongues onto adjacent non-`Clear` tiles |
| `11` | Surface — Blend `Rough` | 4-bit cardinal mask (`0..15`) | Talus/scree apron spilling onto `Clear` / cliff skirts |
| `12` | Surface — Blend `Dozed` | 4-bit cardinal mask (`0..15`) | Compacted soil feathering onto neighboring tiles |
| `13..15` | Underground — Blends | 4-bit cardinal mask (`0..15`) | Same 3 blend layers sampled from underground textures |

## 2. Exact `128 x 55` Diamond Footprint & Inverse Mapping

OutpostHD renders surface and underground tiles with a `128x55` diamond step inside a `128x64` sprite cell (leaving `9px` at the top for slight elevation/relief). Each cell uses:

- **Mask:** `|x - 63.5| / 64.0 + |y - 36.0| / 27.5 <= 1.032` (for `y >= 9`; the `3.2%` margin eliminates sub-pixel pinholes between neighbors).
- **Inverse UV (`screen_to_uv`):**
  ```python
  a = (px - 63.5) / 64.0
  b = (py - 36.0) / 27.5
  u = 0.5 + 0.5 * (a + b)
  v = 0.5 + 0.5 * (b - a)
  ```
- **Toroidal sampling:** Adjacent tiles share texels from the same continuous periodic `[0, 4.0) x [0, 4.0)` `256x256` heightfield and shaded RGBA buffer:
  ```python
  sx = int(((tx + u) % 4.0) / 4.0 * 256) % 256
  sy = int(((ty + v) % 4.0) / 4.0 * 256) % 256
  ```
- **Seam-safe vertical lift (`Impassable`):**
  Interior pixels extrude upward by `lift = round(clamp(h, 0, 1.1) * max_lift * smoothstep(0.0, 0.22, edge_dist))` where `edge_dist = min(u, 1 - u, v, 1 - v)`. At every tile border `edge_dist == 0`, so adjacent tiles remain flush while peaks break the diamond silhouette in 3D.

## 3. Cardinal 4-Bitmask Edge-Blending

A set bit marks a cardinal neighbor terrain type to blend **from** (alpha is highest at that shared edge and decays organically inward using 3-octave periodic fBm domain warping):

| Bit | Value | Neighbor Offset | Shared Edge |
| --- | --- | --- | --- |
| `0` | `1` | `(x + 1, y)` | `u = 1` |
| `1` | `2` | `(x - 1, y)` | `u = 0` |
| `2` | `4` | `(x, y + 1)` | `v = 1` |
| `3` | `8` | `(x, y - 1)` | `v = 0` |

Blend RGB pixels are sampled from the exact same `256x256` toroidal source texture as the neighbor tile so color and micro-texture stay consistent across transitions.

## 4. Essential Anti-Halo Pass (`4px` RGB Edge-Bleed)

When OpenGL or WebGL samples a sprite atlas with `GL_LINEAR` filtering (especially when zoomed), opaque border pixels interpolate with adjacent transparent `(0, 0, 0, 0)` pixels, creating dark diagonal halos across tile seams.

Every one of the `256` cells runs a `4px` RGB dilation pass (`apply_rgb_edge_bleed`) that copies border RGB values outward into transparent neighbors while keeping **`alpha = 0`**. This preserves crisp silhouette transparency with zero dark halos.

## 5. Minimal Runtime Draw Order (C++ Reference)

```cpp
const int rowBase   = (currentDepth > 0) ? 5 : 0;
const int blendBase = (currentDepth > 0) ? 13 : 10;
const int tx = ((tilePos.x % 4) + 4) % 4;
const int ty = ((tilePos.y % 4) + 4) % 4;
const int t  = static_cast<int>(tile.index()); // 0..4

// 1. Base toroidal tile
drawCell((ty * 4 + tx), rowBase + t);

// 2. Organic cross-tier edge blends (computeMask checks 4 cardinal neighbors)
if (t != 1) { if (int m = computeMask([](int i) { return i == 1; })) drawCell(m, blendBase + 0); }
if (t == 1) { if (int m = computeMask([](int i) { return i >= 2; })) drawCell(m, blendBase + 1); }
if (t >= 3) { if (int m = computeMask([](int i) { return i == 2; })) drawCell(m, blendBase + 1); }
if (t >= 1) { if (int m = computeMask([](int i) { return i == 0; })) drawCell(m, blendBase + 2); }
```

### Hover Tile Outline

Because seamless terrain removes visual grid lines, draw a subtle diamond outline over the hovered excavated tile:
- Outer `1px` dark contrast shadow: `rgba(12, 18, 26, 70)` (keeps the diamond legible over bright ice or ochre).
- Primary diamond outline: `rgba(210, 238, 255, 165)`.
- Continuation ticks extending `(±14, ±6)` px from the four diamond vertices: `rgba(210, 238, 255, 52)`.

## 6. Design Lessons

- **Independent tiles always read as tiled:** Sharing a continuous `4x4` toroidal field removes both internal seams and visible repetition.
- **Avoid low-frequency noise for `Dozed` ground:** Early smooth Dozed noise looked smudged; adding `64`–`256` period pixel-scale gravel grit and sharp soil plates makes bulldozed pads crisp and grounded.
- **Match planet geology to real spacecraft imagery / minimaps:** Recoloring a single chaos generator failed to distinguish Ganymede and Mercury; splitting into `iani_chaos`, `ganymede_sulci`, and `mercury_craters` gave each world an unmistakable silhouette.
