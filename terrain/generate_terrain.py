#!/usr/bin/env python3
"""Generate 2048x1024 (16x16) seamless toroidal terrain tilesets for OutpostHD.

Atlas Layout (2048 x 1024 RGBA, 16 cols x 16 rows of 128x64 isometric tiles):
  Rows 0..4:   Surface 4x4 toroidal base landscapes (col = (y & 3) * 4 + (x & 3))
                 0 = Dozed      (compacted regolith pad with crisp soil plates & grit)
                 1 = Clear      (plains, braided channels, tectonic sulci, or ray ejecta)
                 2 = Rough      (fractured cellular knobs, talus, or dense crater fields)
                 3 = Difficult  (stratified mesas, horst-and-graben ridges, or thrust scarps)
                 4 = Impassable (massifs with seam-safe 20px interior vertical lift)
  Rows 5..9:   Underground 4x4 toroidal base landscapes (same 5 tiers)
  Rows 10..12: Surface soft organic edge-blend overlays (16-bitmask cols 0..15)
                 10 = Clear dust-drift tongues onto adjacent non-Clear tiles
                 11 = Rough talus/scree apron spilling onto Clear & cliff skirts
                 12 = Dozed compacted soil feathering onto neighboring terrain
  Rows 13..15: Underground soft organic edge-blend overlays (same 3 blends)

Bitmask convention (SET bit = neighbor terrain we are blending FROM):
  bit 0 (1): (+1, 0) shares u = 1 edge
  bit 1 (2): (-1, 0) shares u = 0 edge
  bit 2 (4): (0, +1) shares v = 1 edge
  bit 3 (8): (0, -1) shares v = 0 edge

Every one of the 256 cells gets a 4px RGB edge-bleed ((r, g, b, 0)) so OpenGL/WebGL
GL_LINEAR filtering never creates dark diagonal halos.

Dependencies: Pure Python 3 + Pillow. Zero external art or upstream data required.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw

CELL_W = 128
CELL_H = 64
TILE_W = 128
TILE_H = 55
COLS = 16
ROWS = 16

# Oblique HRSC-style top-right sun lighting for sharp 3D mesa/canyon relief
_LX, _LY, _LZ = 0.74, -0.38, 0.55
_LLEN = math.sqrt(_LX * _LX + _LY * _LY + _LZ * _LZ)
SUN_X, SUN_Y, SUN_Z = _LX / _LLEN, _LY / _LLEN, _LZ / _LLEN

_SU = SUN_X + SUN_Y
_SV = SUN_Y - SUN_X
_SLEN = math.sqrt(_SU * _SU + _SV * _SV)
SUN_DU, SUN_DV = _SU / _SLEN, _SV / _SLEN


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def quintic(t: float) -> float:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c0: Tuple[float, float, float], c1: Tuple[float, float, float], t: float) -> Tuple[float, float, float]:
    return (c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t, c0[2] + (c1[2] - c0[2]) * t)


def hash2(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = (n ^ (n >> 16)) & 0xFFFFFFFF
    return n / 4294967295.0


def periodic_value_noise(x: float, y: float, px: int, py: int, seed: int) -> float:
    ix0 = math.floor(x)
    iy0 = math.floor(y)
    fx = quintic(x - ix0)
    fy = quintic(y - iy0)

    x0 = ix0 % px
    x1 = (ix0 + 1) % px
    y0 = iy0 % py
    y1 = (iy0 + 1) % py

    v00 = hash2(x0, y0, seed)
    v10 = hash2(x1, y0, seed)
    v01 = hash2(x0, y1, seed)
    v11 = hash2(x1, y1, seed)

    vx0 = v00 + (v10 - v00) * fx
    vx1 = v01 + (v11 - v01) * fx
    return vx0 + (vx1 - vx0) * fy


def periodic_fbm(u: float, v: float, base_period: int, octaves: int, seed: int, domain_scale: float = 4.0) -> float:
    total = 0.0
    amp = 0.5
    norm = 0.0
    for o in range(octaves):
        p = base_period * (1 << o)
        x = (u / domain_scale) * p
        y = (v / domain_scale) * p
        total += amp * periodic_value_noise(x, y, p, p, seed + o * 97)
        norm += amp
        amp *= 0.5
    return total / norm


def periodic_ridged_fbm(u: float, v: float, base_period: int, octaves: int, seed: int, domain_scale: float = 4.0) -> float:
    total = 0.0
    amp = 0.55
    weight = 1.0
    norm = 0.0
    for o in range(octaves):
        p = base_period * (1 << o)
        x = (u / domain_scale) * p
        y = (v / domain_scale) * p
        n = periodic_value_noise(x, y, p, p, seed + o * 131)
        r = 1.0 - abs(2.0 * n - 1.0)
        r = r * r * weight
        weight = clamp(r * 1.5, 0.35, 1.0)
        total += amp * r
        norm += amp
        amp *= 0.5
    return clamp(total / max(norm, 1e-6))


def periodic_worley_table(cells: int, seed: int) -> List[List[Tuple[float, float]]]:
    """Precompute jittered feature points on a toroidal cells x cells grid."""
    pts = [[(0.0, 0.0)] * cells for _ in range(cells)]
    for cy in range(cells):
        for cx in range(cells):
            jx = 0.14 + 0.72 * hash2(cx, cy, seed + 17)
            jy = 0.14 + 0.72 * hash2(cx, cy, seed + 53)
            pts[cy][cx] = (cx + jx, cy + jy)
    return pts


def periodic_worley(u: float, v: float, cells: int, pts: List[List[Tuple[float, float]]], domain_scale: float = 4.0) -> Tuple[float, float]:
    """Strictly toroidal Worley noise returning (F1, F2 - F1) in roughly [0, 1]."""
    x = (u / domain_scale) * cells
    y = (v / domain_scale) * cells
    ix = math.floor(x)
    iy = math.floor(y)
    d1 = 99.0
    d2 = 99.0
    for oy in (-1, 0, 1):
        ny = (iy + oy) % cells
        wrap_y = (iy + oy) - ny
        for ox in (-1, 0, 1):
            nx = (ix + ox) % cells
            wrap_x = (ix + ox) - nx
            px, py = pts[ny][nx]
            dx = (px + wrap_x) - x
            dy = (py + wrap_y) - y
            d = math.sqrt(dx * dx + dy * dy)
            if d < d1:
                d2 = d1
                d1 = d
            elif d < d2:
                d2 = d
    return d1, d2 - d1


def periodic_craters(
    u: float,
    v: float,
    domain_scale: float,
    craters: List[Tuple[float, float, float, float]],
) -> Tuple[float, float]:
    h = 0.0
    rim_out = 0.0
    half = domain_scale * 0.5
    for cx, cy, rad, depth in craters:
        du = u - cx
        dv = v - cy
        if du > half:
            du -= domain_scale
        elif du < -half:
            du += domain_scale
        if dv > half:
            dv -= domain_scale
        elif dv < -half:
            dv += domain_scale
        d = math.sqrt(du * du + dv * dv) / rad
        if d < 1.38:
            if d < 0.80:
                t = d / 0.80
                h += (t * t - 1.0) * depth
            elif d < 1.02:
                t = (d - 0.80) / 0.22
                rim = math.sin(t * math.pi * 0.5) * depth * 0.46
                h += rim
                rim_out = max(rim_out, math.sin(t * math.pi * 0.5))
            else:
                t = (d - 1.02) / 0.36
                e = ((1.0 - t) ** 2) * depth * 0.46
                h += e
                rim_out = max(rim_out, (1.0 - t) ** 2 * 0.70)
    return h, rim_out


def make_crater_list(seed: int, count: int, domain_scale: float, r_min: float, r_max: float, d_min: float, d_max: float) -> List[Tuple[float, float, float, float]]:
    craters = []
    for i in range(count):
        cx = hash2(i, 1, seed) * domain_scale
        cy = hash2(i, 2, seed) * domain_scale
        rad = lerp(r_min, r_max, hash2(i, 3, seed))
        dep = lerp(d_min, d_max, hash2(i, 4, seed))
        craters.append((cx, cy, rad, dep))
    return craters


def extract_diamond_mask() -> List[List[bool]]:
    """Exact full-coverage isometric diamond mask matching OPHD's 128x55 projection."""
    mask = [[False] * CELL_W for _ in range(CELL_H)]
    for y in range(9, CELL_H):
        dy = abs(y - 36.0) / 27.5
        for x in range(CELL_W):
            dx = abs(x - 63.5) / 64.0
            if dx + dy <= 1.032:
                mask[y][x] = True
    return mask


def screen_to_uv(px: int, py: int) -> Tuple[float, float]:
    a = (px - 63.5) / 64.0
    b = (py - 36.0) / 27.5
    u = 0.5 + 0.5 * (a + b)
    v = 0.5 + 0.5 * (b - a)
    return u, v


def apply_rgb_edge_bleed(sheet: Image.Image, col_idx: int, row_idx: int, radius: int = 4) -> None:
    """Propagate RGB from alpha>0 edge pixels into transparent neighbors with alpha=0."""
    px = sheet.load()
    x0 = col_idx * CELL_W
    y0 = row_idx * CELL_H

    for _ in range(radius):
        updates: List[Tuple[int, int, Tuple[int, int, int, int]]] = []
        for y in range(CELL_H):
            gy = y0 + y
            for x in range(CELL_W):
                gx = x0 + x
                r, g, b, a = px[gx, gy]
                if a > 0 or (r != 0 or g != 0 or b != 0):
                    continue
                sr = sg = sb = cnt = 0
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny = y + dy
                    nx = x + dx
                    if 0 <= nx < CELL_W and 0 <= ny < CELL_H:
                        nr, ng, nb, na = px[x0 + nx, y0 + ny]
                        if na > 0 or (nr != 0 or ng != 0 or nb != 0):
                            sr += nr
                            sg += ng
                            sb += nb
                            cnt += 1
                if cnt > 0:
                    updates.append((gx, gy, (sr // cnt, sg // cnt, sb // cnt, 0)))
        if not updates:
            break
        for gx, gy, rgba in updates:
            px[gx, gy] = rgba


PLANETS: Dict[str, Dict] = {
    "mars": {
        "seed": 101,
        # Warm terracotta-apricot palette inspired by ESA/DLR HRSC Iani Chaos imagery
        "surface": {
            "dozed_dark": (86.0, 56.0, 40.0),
            "dozed_light": (134.0, 96.0, 70.0),
            "clear_dark": (96.0, 58.0, 38.0),
            "clear_mid": (132.0, 84.0, 56.0),
            "clear_light": (162.0, 108.0, 72.0),
            "rough_dark": (92.0, 54.0, 36.0),
            "rough_mid": (138.0, 88.0, 58.0),
            "rough_light": (176.0, 120.0, 80.0),
            "diff_dark": (56.0, 30.0, 20.0),
            "diff_mid": (128.0, 80.0, 52.0),
            "diff_light": (182.0, 126.0, 86.0),
            "imp_dark": (48.0, 24.0, 16.0),
            "imp_mid": (124.0, 76.0, 48.0),
            "imp_light": (190.0, 134.0, 92.0),
            "strata_hi": (204.0, 152.0, 108.0),
            "shadow_tint": (0.86, 0.68, 0.56),
            "craters": 6,
            "grooves": 0.0,
            "channels": 1.0,
            "ambient": 0.30,
            "diffuse": 0.94,
            "shadow_min": 0.24,
        },
        "underground": {
            "dozed_dark": (36.0, 22.0, 16.0),
            "dozed_light": (82.0, 54.0, 38.0),
            "clear_dark": (48.0, 30.0, 20.0),
            "clear_mid": (74.0, 46.0, 32.0),
            "clear_light": (98.0, 64.0, 44.0),
            "rough_dark": (40.0, 24.0, 16.0),
            "rough_mid": (78.0, 50.0, 34.0),
            "rough_light": (110.0, 72.0, 48.0),
            "diff_dark": (34.0, 20.0, 14.0),
            "diff_mid": (74.0, 46.0, 32.0),
            "diff_light": (116.0, 76.0, 52.0),
            "imp_dark": (28.0, 16.0, 12.0),
            "imp_mid": (70.0, 44.0, 30.0),
            "imp_light": (122.0, 82.0, 56.0),
            "strata_hi": (138.0, 96.0, 66.0),
            "shadow_tint": (0.82, 0.68, 0.62),
            "craters": 0,
            "grooves": 0.20,
            "channels": 0.0,
            "ambient": 0.30,
            "diffuse": 0.92,
            "shadow_min": 0.24,
        },
    },
    "mercury": {
        "seed": 202,
        "geology": "mercury_craters",
        # Smoky pewter intercrater plains & bright ejecta rays (MESSENGER-inspired)
        "surface": {
            "dozed_dark": (64.0, 62.0, 65.0),
            "dozed_light": (106.0, 103.0, 108.0),
            "clear_dark": (68.0, 65.0, 68.0),
            "clear_mid": (88.0, 84.0, 86.0),
            "clear_light": (118.0, 114.0, 118.0),
            "rough_dark": (72.0, 70.0, 74.0),
            "rough_mid": (106.0, 103.0, 107.0),
            "rough_light": (146.0, 146.0, 152.0),
            "diff_dark": (60.0, 60.0, 66.0),
            "diff_mid": (122.0, 123.0, 130.0),
            "diff_light": (166.0, 168.0, 178.0),
            "imp_dark": (48.0, 48.0, 56.0),
            "imp_mid": (132.0, 134.0, 144.0),
            "imp_light": (184.0, 188.0, 200.0),
            "strata_hi": (200.0, 204.0, 214.0),
            "shadow_tint": (0.72, 0.72, 0.78),
            "craters": 12,
            "grooves": 0.0,
            "channels": 0.0,
            "ambient": 0.28,
            "diffuse": 1.00,
            "shadow_min": 0.16,
        },
        "underground": {
            "dozed_dark": (34.0, 34.0, 38.0),
            "dozed_light": (78.0, 76.0, 82.0),
            "clear_dark": (42.0, 42.0, 46.0),
            "clear_mid": (66.0, 65.0, 70.0),
            "clear_light": (92.0, 90.0, 96.0),
            "rough_dark": (36.0, 36.0, 40.0),
            "rough_mid": (74.0, 72.0, 78.0),
            "rough_light": (108.0, 108.0, 114.0),
            "diff_dark": (30.0, 30.0, 35.0),
            "diff_mid": (70.0, 70.0, 76.0),
            "diff_light": (116.0, 116.0, 124.0),
            "imp_dark": (24.0, 24.0, 28.0),
            "imp_mid": (66.0, 66.0, 72.0),
            "imp_light": (122.0, 122.0, 130.0),
            "strata_hi": (140.0, 140.0, 148.0),
            "shadow_tint": (0.74, 0.74, 0.80),
            "craters": 0,
            "grooves": 0.15,
            "channels": 0.0,
            "ambient": 0.28,
            "diffuse": 0.94,
            "shadow_min": 0.22,
        },
    },
    "ganymede": {
        "seed": 303,
        "geology": "ganymede_sulci",
        # Pale grooved ice (Uruk Sulcus) vs dark cratered crust (Galileo Regio)
        "surface": {
            "dozed_dark": (84.0, 78.0, 74.0),
            "dozed_light": (128.0, 121.0, 115.0),
            "clear_dark": (102.0, 96.0, 90.0),
            "clear_mid": (132.0, 125.0, 119.0),
            "clear_light": (166.0, 158.0, 150.0),
            "rough_dark": (48.0, 43.0, 44.0),
            "rough_mid": (82.0, 76.0, 76.0),
            "rough_light": (114.0, 106.0, 104.0),
            "diff_dark": (34.0, 30.0, 32.0),
            "diff_mid": (64.0, 58.0, 59.0),
            "diff_light": (104.0, 96.0, 93.0),
            "imp_dark": (24.0, 21.0, 23.0),
            "imp_mid": (48.0, 44.0, 46.0),
            "imp_light": (118.0, 112.0, 106.0),
            "strata_hi": (146.0, 140.0, 132.0),
            "shadow_tint": (0.80, 0.76, 0.80),
            "craters": 10,
            "grooves": 1.0,
            "channels": 0.0,
            "ambient": 0.30,
            "diffuse": 0.94,
            "shadow_min": 0.22,
        },
        "underground": {
            "dozed_dark": (32.0, 29.0, 30.0),
            "dozed_light": (76.0, 70.0, 72.0),
            "clear_dark": (40.0, 36.0, 38.0),
            "clear_mid": (62.0, 57.0, 59.0),
            "clear_light": (86.0, 80.0, 82.0),
            "rough_dark": (32.0, 29.0, 31.0),
            "rough_mid": (64.0, 58.0, 60.0),
            "rough_light": (96.0, 90.0, 90.0),
            "diff_dark": (26.0, 23.0, 25.0),
            "diff_mid": (58.0, 52.0, 54.0),
            "diff_light": (98.0, 92.0, 92.0),
            "imp_dark": (20.0, 18.0, 20.0),
            "imp_mid": (50.0, 46.0, 48.0),
            "imp_light": (102.0, 96.0, 96.0),
            "strata_hi": (124.0, 118.0, 116.0),
            "shadow_tint": (0.80, 0.76, 0.82),
            "craters": 0,
            "grooves": 0.45,
            "channels": 0.0,
            "ambient": 0.28,
            "diffuse": 0.92,
            "shadow_min": 0.24,
        },
    },
}


def shade_pixel(
    rgb: Tuple[float, float, float],
    nx: float,
    ny: float,
    nz: float,
    pal: Dict,
    cast_shadow: float = 1.0,
    ao: float = 1.0,
    alpha: int = 255,
) -> Tuple[int, int, int, int]:
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nlen > 1e-6:
        nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
    ndotl = max(0.0, nx * SUN_X + ny * SUN_Y + nz * SUN_Z)
    direct = pal["diffuse"] * ndotl * cast_shadow
    lum = (pal["ambient"] + direct) * ao
    st = pal["shadow_tint"]
    sh = 1.0 - clamp(ndotl * cast_shadow)
    r = int(clamp(rgb[0] * lum * (1.0 - sh * (1.0 - st[0])) + 12.0 * ndotl * cast_shadow, 0.0, 255.0))
    g = int(clamp(rgb[1] * lum * (1.0 - sh * (1.0 - st[1])) + 7.0 * ndotl * cast_shadow, 0.0, 255.0))
    b = int(clamp(rgb[2] * lum * (1.0 - sh * (1.0 - st[2])), 0.0, 255.0))
    return (r, g, b, alpha)


def ray_shadow_toroidal(
    hgrid: List[List[float]],
    ix: int,
    iy: int,
    n: int,
    steps: int,
    step_scale: float,
    sun_slope: float,
    shadow_min: float,
) -> float:
    h0 = hgrid[iy][ix]
    max_occ = 0.0
    for s in range(1, steps + 1):
        dist = s * step_scale
        sx = int(ix + SUN_DU * dist) % n
        sy = int(iy + SUN_DV * dist) % n
        diff = hgrid[sy][sx] - (h0 + s * sun_slope)
        if diff > max_occ:
            max_occ = diff
    occ = clamp(max_occ * 6.0, 0.0, 1.0)
    return 1.0 - occ * (1.0 - shadow_min)


def slice_toroidal_row(
    sheet: Image.Image,
    row_idx: int,
    rgba_grid: List[List[Tuple[int, int, int, int]]],
    n: int,
    dmask: List[List[bool]],
    hgrid: List[List[float]] | None = None,
    max_lift: float = 0.0,
) -> None:
    px_out = sheet.load()
    y_off = row_idx * CELL_H
    for ty in range(4):
        for tx in range(4):
            col_idx = ty * 4 + tx
            x_off = col_idx * CELL_W
            for py in range(CELL_H):
                for px in range(CELL_W):
                    if not dmask[py][px]:
                        continue
                    u, v = screen_to_uv(px, py)
                    sx = int(((tx + u) % 4.0) / 4.0 * n) % n
                    sy = int(((ty + v) % 4.0) / 4.0 * n) % n
                    rgba = rgba_grid[sy][sx]
                    if max_lift > 0.0 and hgrid is not None:
                        # Strictly seam-safe interior vertical lift (zero displacement on all tile edges)
                        edge_dist = min(u, 1.0 - u, v, 1.0 - v)
                        seam_safe = smoothstep(0.0, 0.22, edge_dist)
                        lift = int(round(clamp(hgrid[sy][sx], 0.0, 1.1) * max_lift * seam_safe))
                        top_y = max(0, py - lift)
                        if lift <= 0:
                            px_out[x_off + px, y_off + py] = rgba
                        else:
                            for fy in range(top_y, py + 1):
                                if fy == top_y:
                                    px_out[x_off + px, y_off + fy] = rgba
                                else:
                                    frac = (fy - top_y) / max(1, lift)
                                    band = 0.94 + 0.06 * math.sin((fy + sx) * 0.55)
                                    cliff_dim = (0.82 + 0.16 * (1.0 - frac)) * band
                                    px_out[x_off + px, y_off + fy] = (
                                        int(rgba[0] * cliff_dim),
                                        int(rgba[1] * cliff_dim),
                                        int(rgba[2] * cliff_dim),
                                        255,
                                    )
                    else:
                        px_out[x_off + px, y_off + py] = rgba
            apply_rgb_edge_bleed(sheet, col_idx, row_idx, radius=4)


def edge_blend_alpha(u: float, v: float, mask: int, fade: float, warp: float) -> float:
    """SET bit means blend FROM that neighboring terrain (alpha high on edge, fades inward)."""
    if mask == 0:
        return 0.0
    d = 1.0
    if mask & 1:
        d = min(d, 1.0 - u)
    if mask & 2:
        d = min(d, u)
    if mask & 4:
        d = min(d, 1.0 - v)
    if mask & 8:
        d = min(d, v)
    edge_w = smoothstep(0.0, 0.12, d)
    shifted = d + (warp - 0.5) * 0.28 * edge_w
    return 1.0 - smoothstep(0.02, fade, shifted)


def build_blend_row(
    sheet: Image.Image,
    row_idx: int,
    src_rgba: List[List[Tuple[int, int, int, int]]],
    n: int,
    dmask: List[List[bool]],
    seed: int,
    fade: float,
    max_alpha: int,
) -> None:
    """Build 16-bitmask soft organic edge-blend overlay sampling seamlessly from src_rgba."""
    px_out = sheet.load()
    y_off = row_idx * CELL_H

    for mask in range(16):
        if mask == 0:
            continue
        x_off = mask * CELL_W
        for py in range(CELL_H):
            for px in range(CELL_W):
                if not dmask[py][px]:
                    continue
                u, v = screen_to_uv(px, py)
                cu = clamp(u)
                cv = clamp(v)
                warp = periodic_fbm(cu, cv, base_period=3, octaves=3, seed=seed + mask * 13, domain_scale=1.0)
                af = edge_blend_alpha(cu, cv, mask, fade=fade, warp=warp)
                alpha = int(clamp(af * max_alpha, 0.0, 255.0))
                if alpha <= 0:
                    continue
                sx = int(((mask & 3) + cu) / 4.0 * n) % n
                sy = int((((mask >> 2) & 3) + cv) / 4.0 * n) % n
                r, g, b, _ = src_rgba[sy][sx]
                px_out[x_off + px, y_off + py] = (r, g, b, alpha)
        apply_rgb_edge_bleed(sheet, mask, row_idx, radius=4)


def build_layer_textures(
    pal: Dict,
    seed: int,
    is_ug: bool,
    geology: str = "iani_chaos",
) -> Tuple[
    List[List[Tuple[int, int, int, int]]],
    List[List[Tuple[int, int, int, int]]],
    List[List[Tuple[int, int, int, int]]],
    List[List[Tuple[int, int, int, int]]],
    List[List[Tuple[int, int, int, int]]],
    List[List[float]],
]:
    """Generate 256x256 strictly toroidal RGBA textures for all 5 tiers at once."""
    n = 256
    domain = 4.0

    pts_rough_lg = periodic_worley_table(10, seed + 301)
    pts_rough_sm = periodic_worley_table(18, seed + 353)
    pts_diff_lg = periodic_worley_table(8, seed + 409)
    pts_diff_sm = periodic_worley_table(15, seed + 467)
    pts_imp = periodic_worley_table(6, seed + 523)

    craters = make_crater_list(seed + 77, pal["craters"], domain, 0.14, 0.34, 0.18, 0.42) if pal["craters"] > 0 else []
    craters_dense_sm = make_crater_list(seed + 601, 28, domain, 0.09, 0.24, 0.16, 0.36) if (not is_ug and geology in ("ganymede_sulci", "mercury_craters")) else []
    craters_dense_md = make_crater_list(seed + 641, 18, domain, 0.22, 0.46, 0.26, 0.56) if (not is_ug and geology in ("ganymede_sulci", "mercury_craters")) else []
    craters_tiny = make_crater_list(seed + 683, 28, domain, 0.06, 0.14, 0.12, 0.28) if (not is_ug and geology == "ganymede_sulci") else []

    h_doz = [[0.0] * n for _ in range(n)]
    h_clr = [[0.0] * n for _ in range(n)]
    h_rgh = [[0.0] * n for _ in range(n)]
    h_dif = [[0.0] * n for _ in range(n)]
    h_imp = [[0.0] * n for _ in range(n)]

    c_doz = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    c_clr = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    c_rgh = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    c_dif = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
    c_imp = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]

    for iy in range(n):
        v = (iy / n) * domain
        for ix in range(n):
            u = (ix / n) * domain

            macro = periodic_fbm(u, v, 4, 3, seed + 11, domain)
            mid = periodic_fbm(u, v, 8, 3, seed + 37, domain)
            warp_u = (periodic_fbm(u, v, 4, 2, seed + 61, domain) - 0.5) * 0.42
            warp_v = (periodic_fbm(u, v, 4, 2, seed + 89, domain) - 0.5) * 0.42
            wu = (u + warp_u) % domain
            wv = (v + warp_v) % domain

            ridged = periodic_ridged_fbm(wu, wv, 8, 3, seed + 113, domain)
            grit = periodic_value_noise((u / domain) * 64.0, (v / domain) * 64.0, 64, 64, seed + 149)
            micro = periodic_value_noise((u / domain) * 128.0, (v / domain) * 128.0, 128, 128, seed + 173)

            # ---- 0: Dozed (crisp textured compacted regolith with soil plates & fine gravel grit) ----
            doz_p1 = periodic_fbm(wu, wv, 12, 3, seed + 151, domain)
            doz_p2 = periodic_fbm(u, v, 24, 2, seed + 181, domain)
            fine256 = periodic_value_noise((u / domain) * 256.0, (v / domain) * 256.0, 256, 256, seed + 227)
            patch = smoothstep(0.42, 0.58, doz_p1 * 0.65 + doz_p2 * 0.35)
            tracks = 0.5 + 0.5 * math.sin((u / domain) * 2.0 * math.pi * 10.0 + (macro - 0.5) * 0.4)
            hd = (patch - 0.5) * 0.14 + (grit - 0.5) * 0.16 + (micro - 0.5) * 0.12 + (fine256 - 0.5) * 0.08 + (tracks - 0.5) * 0.032
            dc = lerp_rgb(pal["dozed_dark"], pal["dozed_light"], patch * 0.78)
            dc = lerp_rgb(dc, pal["dozed_light"], smoothstep(0.60, 0.90, grit * 0.5 + micro * 0.5) * 0.30)
            dc = lerp_rgb(dc, pal["dozed_dark"], smoothstep(0.60, 0.90, 1.0 - (micro * 0.55 + fine256 * 0.45)) * 0.28)
            dc = lerp_rgb(dc, (dc[0] * 1.06, dc[1] * 1.05, dc[2] * 1.03), tracks * 0.09)
            h_doz[iy][ix] = hd
            c_doz[iy][ix] = dc

            # ---- 1..4: Planet-specific surface & underground geology ----
            if not is_ug and geology == "ganymede_sulci":
                gp1 = ((u + v) / domain) * 2.0 * math.pi * 6.0 + (macro - 0.5) * 2.8
                gp2 = ((u + v) / domain) * 2.0 * math.pi * 12.0 + (mid - 0.5) * 2.0
                sulci_amp = 0.45 + 0.55 * macro
                sulci = 0.5 + 0.5 * math.sin(gp1) * sulci_amp
                sulci_fine = 0.5 + 0.5 * math.sin(gp2) * (0.4 + 0.6 * mid)
                hc = (sulci - 0.5) * 0.20 + (sulci_fine - 0.5) * 0.09 + (macro - 0.5) * 0.16 + grit * 0.07 + micro * 0.05
                ct_h, ct_r = periodic_craters(u, v, domain, craters_tiny)
                hc += ct_h * 0.90
                tc = clamp(sulci * 0.48 + sulci_fine * 0.22 + macro * 0.18 + grit * 0.12)
                cc = lerp_rgb(pal["clear_dark"], pal["clear_mid"], smoothstep(0.16, 0.58, tc))
                cc = lerp_rgb(cc, pal["clear_light"], smoothstep(0.56, 0.92, tc))
                cc = lerp_rgb(cc, (186.0, 178.0, 168.0), smoothstep(0.76, 0.96, sulci * 0.65 + sulci_fine * 0.35) * 0.32)
                if ct_r > 0.0:
                    cc = lerp_rgb(cc, (192.0, 184.0, 176.0), ct_r * 0.48)
                cc = lerp_rgb(cc, pal["clear_dark"], smoothstep(0.76, 0.96, 1.0 - micro) * 0.14)
                h_clr[iy][ix] = hc
                c_clr[iy][ix] = cc

                c1_h, c1_r = periodic_craters(u, v, domain, craters_dense_sm)
                c2_h, c2_r = periodic_craters(u, v, domain, craters_dense_md)
                furrow = 0.5 + 0.5 * math.sin(((u + v) / domain) * 2.0 * math.pi * 8.0 + (mid - 0.5) * 2.2)
                mesa_r = clamp(0.46 + (c1_h + c2_h * 0.65) * 0.85 + (furrow - 0.5) * 0.20 + (ridged - 0.5) * 0.22 + (grit - 0.5) * 0.14)
                rc = lerp_rgb(pal["rough_dark"], pal["rough_mid"], smoothstep(0.14, 0.56, mesa_r))
                rc = lerp_rgb(rc, pal["rough_light"], smoothstep(0.54, 0.92, mesa_r + (c1_r + c2_r) * 0.32))
                h_rgh[iy][ix] = mesa_r
                c_rgh[iy][ix] = rc

                ridge_band = 1.0 - abs(math.sin(((u + v) / domain) * 2.0 * math.pi * 5.0 + (macro - 0.5) * 1.8))
                mesa_d = clamp(0.32 + ridge_band * 0.46 + c2_h * 0.90 + ridged * 0.26 + grit * 0.08)
                dc2 = lerp_rgb(pal["diff_dark"], pal["diff_mid"], smoothstep(0.12, 0.52, mesa_d))
                dc2 = lerp_rgb(dc2, pal["diff_light"], smoothstep(0.50, 0.90, mesa_d + c2_r * 0.28))
                h_dif[iy][ix] = mesa_d
                c_dif[iy][ix] = dc2

                _, edge_m = periodic_worley(wu, wv, 6, pts_imp, domain)
                massif = smoothstep(0.05, 0.36, edge_m)
                peak = clamp(massif * 0.58 + ridged * 0.48 + c2_r * 0.20 + mid * 0.12 + grit * 0.06)
                ic = lerp_rgb(pal["imp_dark"], pal["imp_mid"], smoothstep(0.08, 0.48, peak))
                ic = lerp_rgb(ic, pal["imp_light"], smoothstep(0.46, 0.88, peak))
                ic = lerp_rgb(ic, pal["strata_hi"], smoothstep(0.76, 0.96, peak) * 0.42)
                h_imp[iy][ix] = peak
                c_imp[iy][ix] = ic

            elif not is_ug and geology == "mercury_craters":
                ray_phase = ((u * 0.7 - v * 1.0) / domain) * 2.0 * math.pi * 2.0 + (macro - 0.5) * 1.6
                rays = smoothstep(0.56, 0.94, 0.5 + 0.5 * math.sin(ray_phase) * 0.65 + mid * 0.35)
                hc = macro * 0.22 + mid * 0.20 + ridged * 0.12 + grit * 0.10 + micro * 0.06
                ct_h, ct_r = periodic_craters(u, v, domain, craters)
                hc += ct_h * 0.78
                tc = clamp(macro * 0.36 + mid * 0.34 + grit * 0.30)
                cc = lerp_rgb(pal["clear_dark"], pal["clear_mid"], smoothstep(0.18, 0.60, tc))
                cc = lerp_rgb(cc, pal["clear_light"], smoothstep(0.55, 0.92, tc * 0.65 + rays * 0.55))
                if ct_r > 0.0:
                    cc = lerp_rgb(cc, (152.0, 152.0, 160.0), ct_r * 0.42)
                cc = lerp_rgb(cc, pal["clear_dark"], smoothstep(0.76, 0.96, 1.0 - micro) * 0.16)
                h_clr[iy][ix] = hc
                c_clr[iy][ix] = cc

                c1_h, c1_r = periodic_craters(u, v, domain, craters_dense_sm)
                c2_h, c2_r = periodic_craters(u, v, domain, craters_dense_md)
                mesa_r = clamp(0.48 + (c1_h * 0.75 + c2_h * 0.65) + (rays - 0.3) * 0.18 + (ridged - 0.5) * 0.24 + (grit - 0.5) * 0.14)
                rc = lerp_rgb(pal["rough_dark"], pal["rough_mid"], smoothstep(0.12, 0.54, mesa_r))
                rc = lerp_rgb(rc, pal["rough_light"], smoothstep(0.50, 0.90, mesa_r + (c1_r + c2_r) * 0.38))
                h_rgh[iy][ix] = mesa_r
                c_rgh[iy][ix] = rc

                scarp = periodic_ridged_fbm(wu, wv, 6, 4, seed + 443, domain)
                mesa_d = clamp(0.38 + c2_h * 1.15 + scarp * 0.52 + grit * 0.10)
                dc2 = lerp_rgb(pal["diff_dark"], pal["diff_mid"], smoothstep(0.10, 0.46, mesa_d))
                dc2 = lerp_rgb(dc2, pal["diff_light"], smoothstep(0.44, 0.86, mesa_d + c2_r * 0.35))
                strata = 0.5 + 0.5 * math.sin(mesa_d * 26.0 + mid * 2.0)
                dc2 = lerp_rgb(dc2, pal["strata_hi"], smoothstep(0.76, 0.96, strata) * 0.26)
                h_dif[iy][ix] = mesa_d
                c_dif[iy][ix] = dc2

                _, edge_m = periodic_worley(wu, wv, 6, pts_imp, domain)
                massif = smoothstep(0.05, 0.34, edge_m)
                peak = clamp(massif * 0.56 + ridged * 0.50 + c2_r * 0.26 + mid * 0.12 + grit * 0.06)
                ic = lerp_rgb(pal["imp_dark"], pal["imp_mid"], smoothstep(0.08, 0.42, peak))
                ic = lerp_rgb(ic, pal["imp_light"], smoothstep(0.38, 0.82, peak))
                ic = lerp_rgb(ic, pal["strata_hi"], smoothstep(0.72, 0.94, peak) * 0.40)
                h_imp[iy][ix] = peak
                c_imp[iy][ix] = ic

            else:
                hc = macro * 0.30 + mid * 0.24 + ridged * 0.14 + grit * 0.08 + micro * 0.05
                chan = 0.0
                if pal["channels"] > 0.0:
                    c_noise = periodic_fbm(wu, wv, 4, 3, seed + 199, domain)
                    chan = 1.0 - abs(2.0 * c_noise - 1.0)
                    chan = smoothstep(0.68, 0.96, chan) * pal["channels"]
                    hc -= chan * 0.14
                groove = 0.0
                if pal["grooves"] > 0.0:
                    gp = ((u - v * 0.8) / domain) * 2.0 * math.pi * 2.0 + macro * 2.4
                    groove = 0.5 + 0.5 * math.sin(gp)
                    hc += (groove - 0.5) * 0.12 * pal["grooves"]
                crater_rim = 0.0
                if craters:
                    ch, crater_rim = periodic_craters(u, v, domain, craters)
                    hc += ch * 0.72

                tc = clamp(macro * 0.42 + mid * 0.34 + grit * 0.24)
                cc = lerp_rgb(pal["clear_dark"], pal["clear_mid"], smoothstep(0.16, 0.58, tc))
                cc = lerp_rgb(cc, pal["clear_light"], smoothstep(0.54, 0.90, tc * 0.65 + ridged * 0.35))
                if chan > 0.0:
                    cc = lerp_rgb(cc, pal["clear_light"], chan * 0.22)
                if crater_rim > 0.0:
                    cc = lerp_rgb(cc, pal["clear_light"], crater_rim * 0.34)
                if pal["grooves"] > 0.0:
                    cc = lerp_rgb(cc, pal["strata_hi"], (groove - 0.5) * 0.14 * pal["grooves"])
                cc = lerp_rgb(cc, pal["clear_dark"], smoothstep(0.76, 0.96, 1.0 - micro) * 0.16)
                h_clr[iy][ix] = hc
                c_clr[iy][ix] = cc

                _, edge_r1 = periodic_worley(wu, wv, 10, pts_rough_lg, domain)
                _, edge_r2 = periodic_worley(wu, wv, 18, pts_rough_sm, domain)
                block1 = smoothstep(0.02, 0.36, edge_r1)
                block2 = smoothstep(0.02, 0.32, edge_r2)
                field_density = smoothstep(0.22, 0.72, macro * 0.70 + mid * 0.30)
                mesa_r = clamp((block1 * 0.58 + block2 * 0.42) * (0.38 + 0.80 * field_density))
                mesa_r = smoothstep(0.04, 0.72, mesa_r) * 0.76 + ridged * 0.16 + grit * 0.10
                if is_ug:
                    mesa_r = block2 * 0.55 + grit * 0.30 + micro * 0.15
                rc = lerp_rgb(pal["rough_dark"], pal["rough_mid"], smoothstep(0.08, 0.54, mesa_r))
                rc = lerp_rgb(rc, pal["rough_light"], smoothstep(0.48, 0.90, mesa_r))
                if not is_ug:
                    rc = lerp_rgb(pal["clear_mid"], rc, smoothstep(0.16, 0.62, mesa_r))
                h_rgh[iy][ix] = mesa_r
                c_rgh[iy][ix] = rc

                _, edge_d1 = periodic_worley(wu, wv, 8, pts_diff_lg, domain)
                _, edge_d2 = periodic_worley(wu, wv, 15, pts_diff_sm, domain)
                plateau1 = smoothstep(0.04, 0.24, edge_d1)
                plateau2 = smoothstep(0.03, 0.20, edge_d2)
                mesa_d = clamp(plateau1 * 0.72 + plateau2 * 0.28)
                mesa_d = smoothstep(0.05, 0.52, mesa_d) * 0.88 + ridged * 0.18 + grit * 0.06
                if is_ug:
                    stepped = math.floor(mesa_d * 4.5) / 4.5 + (mesa_d * 4.5 - math.floor(mesa_d * 4.5)) ** 2.4 / 4.5
                    mesa_d = stepped * 0.88 + grit * 0.12
                dc2 = lerp_rgb(pal["diff_dark"], pal["diff_mid"], smoothstep(0.06, 0.45, mesa_d))
                dc2 = lerp_rgb(dc2, pal["diff_light"], smoothstep(0.42, 0.88, mesa_d))
                if not is_ug:
                    strata = 0.5 + 0.5 * math.sin(mesa_d * 30.0 + mid * 2.5)
                    band = smoothstep(0.76, 0.96, strata) * smoothstep(0.18, 0.65, mesa_d) * (1.0 - smoothstep(0.72, 0.92, mesa_d))
                    dc2 = lerp_rgb(dc2, pal["strata_hi"], band * 0.45)
                h_dif[iy][ix] = mesa_d
                c_dif[iy][ix] = dc2

                _, edge_m = periodic_worley(wu, wv, 6, pts_imp, domain)
                massif = smoothstep(0.04, 0.34, edge_m)
                peak = clamp(massif * 0.62 + ridged * 0.48 + mid * 0.14 + grit * 0.06)
                if is_ug:
                    folded = 1.0 - abs(math.sin((macro * 2.4 + mid * 1.6) * math.pi))
                    peak = clamp(folded * 0.55 + ridged * 0.35 + grit * 0.10)
                ic = lerp_rgb(pal["imp_dark"], pal["imp_mid"], smoothstep(0.08, 0.44, peak))
                ic = lerp_rgb(ic, pal["imp_light"], smoothstep(0.40, 0.86, peak))
                if not is_ug:
                    strata_m = 0.5 + 0.5 * math.sin(peak * 34.0 + macro * 2.8)
                    band_m = smoothstep(0.74, 0.96, strata_m) * smoothstep(0.20, 0.72, peak)
                    ic = lerp_rgb(ic, pal["strata_hi"], band_m * 0.42)
                h_imp[iy][ix] = peak
                c_imp[iy][ix] = ic

    def shade_grid(
        hgrid: List[List[float]],
        cgrid: List[List[Tuple[float, float, float]]],
        strength: float,
        steps: int,
        sun_slope: float,
        shadow_min: float,
        ambient_boost: float = 0.0,
        diffuse_scale: float = 1.0,
    ) -> List[List[Tuple[int, int, int, int]]]:
        out = [[(0, 0, 0, 255)] * n for _ in range(n)]
        p = dict(pal)
        p["ambient"] = pal["ambient"] + ambient_boost
        p["diffuse"] = pal["diffuse"] * diffuse_scale
        for iy in range(n):
            im1 = (iy - 1) % n
            ip1 = (iy + 1) % n
            for ix in range(n):
                jm1 = (ix - 1) % n
                jp1 = (ix + 1) % n
                dhdu = (hgrid[iy][jp1] - hgrid[iy][jm1]) * 0.5 * strength
                dhdv = (hgrid[ip1][ix] - hgrid[im1][ix]) * 0.5 * strength
                gx = (dhdu - dhdv) * 0.7
                gy = (dhdu + dhdv) * 0.7
                cs = ray_shadow_toroidal(hgrid, ix, iy, n, steps=steps, step_scale=1.6, sun_slope=sun_slope, shadow_min=shadow_min) if steps > 0 else 1.0
                out[iy][ix] = shade_pixel(cgrid[iy][ix], -gx, -gy, 1.0, p, cast_shadow=cs)
        return out

    rgba_doz = shade_grid(h_doz, c_doz, strength=5.2 if is_ug else 7.2, steps=4, sun_slope=0.048, shadow_min=0.48, ambient_boost=0.04, diffuse_scale=0.95)
    rgba_clr = shade_grid(h_clr, c_clr, strength=4.2 if is_ug else 7.2, steps=6, sun_slope=0.044 if not is_ug else 0.055, shadow_min=0.38 if is_ug else 0.34)
    rgba_rgh = shade_grid(h_rgh, c_rgh, strength=7.0 if is_ug else 10.5, steps=8, sun_slope=0.042 if not is_ug else 0.048, shadow_min=0.34 if is_ug else 0.36)
    rgba_dif = shade_grid(h_dif, c_dif, strength=10.5 if is_ug else 18.5, steps=12, sun_slope=0.030 if not is_ug else 0.042, shadow_min=0.24 if is_ug else 0.20)
    rgba_imp = shade_grid(h_imp, c_imp, strength=12.5 if is_ug else 21.0, steps=14, sun_slope=0.028 if not is_ug else 0.040, shadow_min=0.22 if is_ug else 0.18)

    return rgba_doz, rgba_clr, rgba_rgh, rgba_dif, rgba_imp, h_imp


def generate_planet(args: Tuple[str, Path]) -> str:
    planet_name, out_dir = args
    cfg = PLANETS[planet_name]
    dmask = extract_diamond_mask()
    sheet = Image.new("RGBA", (COLS * CELL_W, ROWS * CELL_H), (0, 0, 0, 0))

    for depth_idx, layer_name in enumerate(("surface", "underground")):
        pal = cfg[layer_name]
        base_seed = cfg["seed"] + depth_idx * 1000
        row_base = depth_idx * 5
        blend_base = 10 + depth_idx * 3
        is_ug = depth_idx == 1

        rgba_doz, rgba_clr, rgba_rgh, rgba_dif, rgba_imp, h_imp = build_layer_textures(
            pal, base_seed, is_ug, cfg.get("geology", "iani_chaos")
        )

        # Rows 0..4 (or 5..9): full 4x4 toroidal base landscapes
        slice_toroidal_row(sheet, row_base + 0, rgba_doz, 256, dmask)
        slice_toroidal_row(sheet, row_base + 1, rgba_clr, 256, dmask)
        slice_toroidal_row(sheet, row_base + 2, rgba_rgh, 256, dmask)
        slice_toroidal_row(sheet, row_base + 3, rgba_dif, 256, dmask)
        slice_toroidal_row(sheet, row_base + 4, rgba_imp, 256, dmask, hgrid=h_imp, max_lift=6.0 if is_ug else 20.0)

        # Rows 10..12 (or 13..15): soft organic 16-bitmask edge-blend overlays
        build_blend_row(sheet, blend_base + 0, rgba_clr, 256, dmask, base_seed + 701, fade=0.44, max_alpha=232)
        build_blend_row(sheet, blend_base + 1, rgba_rgh, 256, dmask, base_seed + 809, fade=0.42, max_alpha=215)
        build_blend_row(sheet, blend_base + 2, rgba_doz, 256, dmask, base_seed + 907, fade=0.36, max_alpha=205)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{planet_name}.png"
    sheet.save(out_path, "PNG", optimize=True)
    size_kb = out_path.stat().st_size // 1024
    return f"{planet_name}: {out_path} ({sheet.size[0]}x{sheet.size[1]}, {size_kb} KiB)"


SYNTHETIC_GRIDS: Dict[str, List[List[int]]] = {
    "mars": [
        [1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 3, 1, 1],
        [1, 1, 2, 2, 2, 2, 2, 3, 4, 4, 4, 3, 2, 1],
        [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 2, 2, 1, 1],
        [1, 0, 0, 0, 1, 2, 2, 2, 2, 2, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 1, 1],
        [1, 0, 0, 0, 0, 1, 1, 2, 2, 2, 3, 2, 1, 1],
        [1, 1, 0, 0, 1, 1, 1, 1, 2, 3, 3, 2, 1, 1],
        [2, 1, 1, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 1],
        [3, 2, 1, 1, 2, 3, 2, 1, 1, 1, 1, 1, 2, 2],
        [4, 3, 2, 1, 2, 3, 3, 2, 1, 1, 2, 2, 2, 2],
        [4, 4, 3, 1, 1, 2, 2, 1, 1, 2, 2, 3, 2, 1],
        [3, 3, 2, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ],
    "ganymede": [
        [2, 2, 3, 3, 2, 1, 1, 1, 1, 2, 2, 3, 3, 2],
        [2, 3, 3, 4, 3, 2, 1, 1, 1, 1, 2, 3, 4, 3],
        [3, 3, 4, 3, 2, 1, 1, 1, 1, 1, 1, 2, 3, 3],
        [2, 2, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2],
        [1, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2],
        [1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 2, 2, 1, 1],
        [1, 1, 1, 1, 1, 0, 0, 0, 2, 2, 3, 2, 2, 1],
        [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 3, 2, 1],
        [1, 1, 1, 2, 3, 3, 3, 3, 4, 4, 3, 2, 1, 1],
        [1, 1, 2, 3, 3, 4, 4, 3, 3, 2, 2, 1, 1, 1],
        [1, 2, 2, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
        [2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ],
    "mercury": [
        [1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1],
        [1, 1, 2, 2, 3, 3, 3, 2, 2, 1, 1, 1, 1, 1],
        [1, 2, 3, 3, 4, 4, 3, 3, 2, 2, 1, 1, 2, 1],
        [1, 2, 3, 2, 2, 2, 2, 3, 3, 2, 1, 2, 2, 1],
        [1, 2, 2, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1],
        [1, 1, 2, 1, 1, 0, 0, 0, 1, 2, 1, 1, 1, 1],
        [1, 1, 2, 1, 1, 0, 0, 0, 1, 2, 2, 1, 1, 1],
        [1, 1, 2, 2, 1, 0, 0, 0, 2, 3, 2, 1, 1, 1],
        [1, 1, 1, 2, 2, 1, 1, 2, 3, 4, 3, 2, 1, 1],
        [1, 1, 1, 2, 3, 2, 2, 3, 3, 3, 2, 1, 1, 1],
        [1, 1, 1, 1, 2, 3, 3, 2, 2, 2, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 2, 2, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1],
    ],
}


def load_real_map_crop(map_a_path: Path, x0: int, y0: int, size: int = 14) -> List[List[int]]:
    """Extract a terrain-type grid (1=Clear, 2=Rough, 3=Diff, 4=Imp) from an OPHD heightmap."""
    im = Image.open(map_a_path).convert("RGB")
    px = im.load()
    grid = []
    for y in range(size):
        row = []
        for x in range(size):
            g = px[x0 + x, y0 + y][0]
            if g < 75:
                row.append(1)
            elif g < 125:
                row.append(2)
            elif g < 175:
                row.append(3)
            else:
                row.append(4)
        grid.append(row)
    for dy in range(5, 8):
        for dx in range(5, 8):
            grid[dy][dx] = 0
    return grid


def render_preview_map(
    sheet_path: Path,
    is_ug: bool,
    title: str,
    show_hover: bool = True,
    custom_grid: List[List[int]] | None = None,
) -> Image.Image:
    """Composite a 14x14 map using the exact runtime DetailMap.cpp draw order."""
    sheet = Image.open(sheet_path).convert("RGBA")
    row_base = 5 if is_ug else 0
    blend_base = 13 if is_ug else 10

    grid = custom_grid if custom_grid is not None else SYNTHETIC_GRIDS["mars"]
    n = len(grid)
    w = n * TILE_W + 40
    h = n * TILE_H + 80
    canvas = Image.new("RGBA", (w, h), (10, 12, 16, 255))
    ox = w // 2 - CELL_W // 2
    oy = 36

    def calc_mask(x: int, y: int, pred) -> int:
        m = 0
        if x + 1 < n and pred(grid[y][x + 1]):
            m |= 1
        if x - 1 >= 0 and pred(grid[y][x - 1]):
            m |= 2
        if y + 1 < n and pred(grid[y + 1][x]):
            m |= 4
        if y - 1 >= 0 and pred(grid[y - 1][x]):
            m |= 8
        return m

    for y in range(n):
        for x in range(n):
            t = grid[y][x]
            px = ox + (x - y) * (TILE_W // 2)
            py = oy + (x + y) * TILE_H // 2

            # Base: tile's own 4x4 toroidal landscape
            c_col = ((y & 3) * 4) + (x & 3)
            c_row = row_base + t
            canvas.alpha_composite(
                sheet.crop((c_col * CELL_W, c_row * CELL_H, (c_col + 1) * CELL_W, (c_row + 1) * CELL_H)),
                (px, py),
            )

            # Organic edge-blend overlays matching runtime DetailMap.cpp
            if t != 1:
                m = calc_mask(x, y, lambda v: v == 1)
                if m:
                    r = blend_base + 0
                    canvas.alpha_composite(sheet.crop((m * CELL_W, r * CELL_H, (m + 1) * CELL_W, (r + 1) * CELL_H)), (px, py))
            if t == 1:
                m = calc_mask(x, y, lambda v: v >= 2)
                if m:
                    r = blend_base + 1
                    canvas.alpha_composite(sheet.crop((m * CELL_W, r * CELL_H, (m + 1) * CELL_W, (r + 1) * CELL_H)), (px, py))
            if t >= 3:
                m = calc_mask(x, y, lambda v: v == 2)
                if m:
                    r = blend_base + 1
                    canvas.alpha_composite(sheet.crop((m * CELL_W, r * CELL_H, (m + 1) * CELL_W, (r + 1) * CELL_H)), (px, py))
            if t >= 1:
                m = calc_mask(x, y, lambda v: v == 0)
                if m:
                    r = blend_base + 2
                    canvas.alpha_composite(sheet.crop((m * CELL_W, r * CELL_H, (m + 1) * CELL_W, (r + 1) * CELL_H)), (px, py))

    draw = ImageDraw.Draw(canvas, "RGBA")
    if show_hover:
        hx, hy = 6, 4
        top_x = ox + (hx - hy) * (TILE_W // 2) + CELL_W // 2
        top_y = oy + (hx + hy) * TILE_H // 2 + (CELL_H - TILE_H)
        t_pt = (top_x, top_y)
        r_pt = (top_x + TILE_W // 2, top_y + TILE_H // 2)
        b_pt = (top_x, top_y + TILE_H)
        l_pt = (top_x - TILE_W // 2, top_y + TILE_H // 2)
        draw.line(
            [(t_pt[0], t_pt[1] - 1), (r_pt[0] + 1, r_pt[1]), (b_pt[0], b_pt[1] + 1), (l_pt[0] - 1, l_pt[1]), (t_pt[0], t_pt[1] - 1)],
            fill=(12, 18, 26, 80),
            width=1,
        )
        draw.line([t_pt, r_pt, b_pt, l_pt, t_pt], fill=(210, 238, 255, 170), width=1)
        tick = (210, 238, 255, 65)
        draw.line([t_pt, (t_pt[0] + 14, t_pt[1] - 6)], fill=tick, width=1)
        draw.line([t_pt, (t_pt[0] - 14, t_pt[1] - 6)], fill=tick, width=1)
        draw.line([r_pt, (r_pt[0] + 14, r_pt[1] - 6)], fill=tick, width=1)
        draw.line([r_pt, (r_pt[0] + 14, r_pt[1] + 6)], fill=tick, width=1)
        draw.line([b_pt, (b_pt[0] + 14, b_pt[1] + 6)], fill=tick, width=1)
        draw.line([b_pt, (b_pt[0] - 14, b_pt[1] + 6)], fill=tick, width=1)
        draw.line([l_pt, (l_pt[0] - 14, l_pt[1] + 6)], fill=tick, width=1)
        draw.line([l_pt, (l_pt[0] - 14, l_pt[1] - 6)], fill=tick, width=1)

    draw.text((16, 10), title, fill=(230, 240, 255, 255))
    return canvas


def build_previews(
    out_dir: Path,
    preview_path: Path | None,
    closeups_dir: Path | None,
    maps_dir: Path | None,
) -> None:
    def get_grid(planet: str) -> List[List[int]]:
        if maps_dir is not None:
            if planet == "ganymede":
                p = maps_dir / "ganymede_01_a.png"
                if p.exists():
                    return load_real_map_crop(p, 122, 30, 14)
            elif planet == "mercury":
                p = maps_dir / "merc_01_a.png"
                if p.exists():
                    return load_real_map_crop(p, 60, 76, 14)
        return SYNTHETIC_GRIDS[planet]

    mars_img = render_preview_map(out_dir / "mars.png", False, "Mars - Surface (Iani Chaos)", custom_grid=get_grid("mars")) if (out_dir / "mars.png").exists() else None
    gany_img = render_preview_map(out_dir / "ganymede.png", False, "Ganymede - Surface (Uruk Sulcus / Galileo Regio)", custom_grid=get_grid("ganymede")) if (out_dir / "ganymede.png").exists() else None
    merc_img = render_preview_map(out_dir / "mercury.png", False, "Mercury - Surface (Ray Crater Plains)", custom_grid=get_grid("mercury")) if (out_dir / "mercury.png").exists() else None
    ug_src = out_dir / "ganymede.png" if (out_dir / "ganymede.png").exists() else (out_dir / "mars.png" if (out_dir / "mars.png").exists() else out_dir / "mercury.png")
    ug_title = f"{ug_src.stem.capitalize()} - Underground"
    ug_img = render_preview_map(ug_src, True, ug_title, custom_grid=get_grid(ug_src.stem)) if ug_src.exists() else None

    if closeups_dir is not None:
        closeups_dir.mkdir(parents=True, exist_ok=True)
        for name, img in (
            ("terrain_mars_close.png", mars_img),
            ("terrain_ganymede_close.png", gany_img),
            ("terrain_mercury_close.png", merc_img),
        ):
            if img is not None:
                p = closeups_dir / name
                img.convert("RGB").save(p, "PNG", optimize=True)
                print(f"Close-up saved: {p} ({img.size[0]}x{img.size[1]})")

    if preview_path is not None:
        panels = [im for im in (mars_img, gany_img, merc_img, ug_img) if im is not None]
        if panels:
            pw, ph = panels[0].size
            scale = 0.60
            sw, sh = int(pw * scale), int(ph * scale)
            grid_img = Image.new("RGBA", (sw * 2, sh * 2), (8, 10, 14, 255))
            for i, panel in enumerate(panels[:4]):
                thumb = panel.resize((sw, sh), Image.Resampling.LANCZOS)
                grid_img.alpha_composite(thumb, ((i % 2) * sw, (i // 2) * sh))
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            grid_img.convert("RGB").save(preview_path, "PNG", optimize=True)
            print(f"Preview saved: {preview_path} ({grid_img.size[0]}x{grid_img.size[1]})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 2048x1024 seamless toroidal terrain tilesets for OutpostHD."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out/tsets_hd"),
        help="Output directory for <planet>.png atlases (default: out/tsets_hd).",
    )
    parser.add_argument(
        "--planets",
        nargs="+",
        choices=sorted(PLANETS.keys()),
        default=["mars", "mercury", "ganymede"],
        help="Planet tilesets to generate (default: mars mercury ganymede).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Worker processes (default: min(len(planets), cpu_count)).",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="Optional output path for the 2x2 overview PNG.",
    )
    parser.add_argument(
        "--closeups-dir",
        type=Path,
        default=None,
        help="Optional directory for per-planet terrain_*_close.png renders.",
    )
    parser.add_argument(
        "--maps-dir",
        type=Path,
        default=None,
        help="Optional path to an OPHD data/maps directory for real heightmap preview crops.",
    )
    args = parser.parse_args()

    jobs = args.jobs or max(1, min(len(args.planets), os.cpu_count() or 1))
    tasks = [(name, args.out_dir) for name in args.planets]
    if jobs > 1 and len(tasks) > 1:
        with mp.Pool(processes=jobs) as pool:
            for msg in pool.map(generate_planet, tasks):
                print(msg)
    else:
        for task in tasks:
            print(generate_planet(task))

    if args.preview is not None or args.closeups_dir is not None:
        build_previews(args.out_dir, args.preview, args.closeups_dir, args.maps_dir)


if __name__ == "__main__":
    main()
