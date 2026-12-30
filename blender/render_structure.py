"""Render a procedural hard sci-fi isometric structure in Blender 4.x Cycles.

Serves as a reusable orthographic dimetric (60 deg pitch, 45 deg yaw) camera,
PBR material, and 3-point lighting rig template for OutpostHD-style buildings.
Demonstrated using the procedural Atmosphere Processor structure.

Outputs:
  <out-dir>/hero_full.png   (with 4-way tube airlock stubs, for guide plates)
  <out-dir>/hero_upper.png  (superstructure only, to composite on native bases)

Usage:
  blender -b -P blender/render_structure.py -- --out-dir out/blender_structure --samples 64
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        description="Render a procedural isometric structure plate pair in Blender Cycles."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out/blender_structure"),
        help="Output directory for hero_full.png and hero_upper.png.",
    )
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples per plate (default: 64).")
    parser.add_argument("--resolution", type=int, default=512, help="Square render resolution in px (default: 512).")
    parser.add_argument(
        "--preview-out",
        type=Path,
        default=None,
        help="Optional output path for a side-by-side labeled dark-backed preview card.",
    )
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float],
    metallic: float = 0.65,
    roughness: float = 0.40,
    bump_strength: float = 0.08,
    bump_scale: float = 22.0,
    emission: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.55

    if emission is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    else:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = bump_scale
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.6

        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = (max(0.0, roughness - 0.10),) * 3 + (1.0,)
        ramp.color_ramp.elements[1].position = 0.80
        ramp.color_ramp.elements[1].color = (min(1.0, roughness + 0.12),) * 3 + (1.0,)

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.02

        nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def add_obj(obj, mat=None, collection=None):
    if collection is not None:
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        collection.objects.link(obj)
    if mat is not None:
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)
    return obj


def shade_smooth_bevel(obj, bevel_width: float = 0.0, segments: int = 2) -> None:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.shade_smooth()
    if bevel_width > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_width
        mod.segments = segments
        mod.limit_method = "ANGLE"
        mod.angle_limit = math.radians(32.0)
    obj.select_set(False)


def build_cylinder(name, radius, depth, loc, rot=(0, 0, 0), verts=32, mat=None, col=None, bevel=0.015):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    shade_smooth_bevel(obj, bevel_width=bevel, segments=2)
    return add_obj(obj, mat, col)


def build_box(name, size, loc, rot=(0, 0, 0), mat=None, col=None, bevel=0.012):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    shade_smooth_bevel(obj, bevel_width=bevel, segments=2)
    return add_obj(obj, mat, col)


def build_pipe(name, points, radius, mat, col):
    curve_data = bpy.data.curves.new(name + "_curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = 6
    curve_data.resolution_u = 12
    spline = curve_data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for i, p in enumerate(points):
        spline.points[i].co = (p[0], p[1], p[2], 1.0)
    obj = bpy.data.objects.new(name, curve_data)
    col.objects.link(obj)
    obj.data.materials.append(mat)
    spline_n = curve_data.splines.new("NURBS")
    spline_n.points.add(len(points) - 1)
    for i, p in enumerate(points):
        spline_n.points[i].co = (p[0], p[1], p[2], 1.0)
    spline_n.use_endpoint_u = True
    spline_n.order_u = min(3, len(points))
    curve_data.splines.remove(spline)
    return obj


def save_preview(full_path: Path, upper_path: Path, preview_out: Path) -> None:
    card_sz = 280
    pad = 16
    header_h = 28
    canvas = Image.new("RGBA", (card_sz * 2 + pad * 3, card_sz + pad * 2 + header_h), (16, 22, 32, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, (path, label) in enumerate((
        (full_path, "FULL PLATE (with 4-way airlocks)"),
        (upper_path, "SUPERSTRUCTURE ONLY (tile composite)"),
    )):
        x = pad + idx * (card_sz + pad)
        y = pad + header_h
        draw.rectangle([x, y, x + card_sz - 1, y + card_sz - 1], fill=(24, 30, 42, 255), outline=(48, 66, 92, 255))
        draw.text((x, pad), label, fill=(210, 228, 246, 255))
        im = Image.open(path).convert("RGBA").resize((card_sz - 16, card_sz - 16), Image.Resampling.LANCZOS)
        canvas.alpha_composite(im, (x + 8, y + 8))
    preview_out.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(preview_out, "PNG", optimize=True)
    print(f"Saved preview: {preview_out}")


def build_and_render(args: argparse.Namespace) -> None:
    clear_scene()
    scene = bpy.context.scene
    args.out_dir.mkdir(parents=True, exist_ok=True)

    col_upper = bpy.data.collections.new("Superstructure")
    col_base = bpy.data.collections.new("AirlockBase")
    scene.collection.children.link(col_upper)
    scene.collection.children.link(col_base)

    # Hard sci-fi PBR materials
    m_gunmetal = make_pbr_mat("Gunmetal", (0.12, 0.14, 0.17), metallic=0.72, roughness=0.44, bump_strength=0.10, bump_scale=28.0)
    m_dark_iron = make_pbr_mat("DarkIron", (0.07, 0.08, 0.10), metallic=0.78, roughness=0.48, bump_strength=0.12, bump_scale=34.0)
    m_slate = make_pbr_mat("SlateSteel", (0.24, 0.29, 0.36), metallic=0.62, roughness=0.40, bump_strength=0.08, bump_scale=24.0)
    m_slate_light = make_pbr_mat("SlateLight", (0.35, 0.40, 0.47), metallic=0.58, roughness=0.36, bump_strength=0.06, bump_scale=20.0)
    m_olive = make_pbr_mat("OliveLouver", (0.22, 0.25, 0.19), metallic=0.45, roughness=0.55, bump_strength=0.10, bump_scale=40.0)
    m_copper = make_pbr_mat("CopperAmber", (0.64, 0.31, 0.07), metallic=0.78, roughness=0.34, bump_strength=0.06, bump_scale=26.0)
    m_amber_trim = make_pbr_mat("AmberTrim", (0.72, 0.38, 0.07), metallic=0.35, roughness=0.42, bump_strength=0.03)
    m_cyan = make_pbr_mat("CyanCore", (0.06, 0.72, 0.88), metallic=0.10, roughness=0.22, emission=(0.05, 0.76, 0.94), emission_strength=2.2)
    m_window = make_pbr_mat("WarmWindow", (1.0, 0.88, 0.46), metallic=0.0, roughness=0.22, emission=(1.0, 0.84, 0.36), emission_strength=2.6)
    m_red = make_pbr_mat("RedBeacon", (1.0, 0.12, 0.08), metallic=0.0, roughness=0.20, emission=(1.0, 0.14, 0.08), emission_strength=5.5)

    # 4-way corrugated airlock stubs (Guide plate variant)
    for idx, (dx, dy, yaw) in enumerate(((1, 0, 0), (-1, 0, 0), (0, 1, math.pi / 2), (0, -1, math.pi / 2))):
        rot_tube = (0.0, math.pi / 2, yaw)
        build_cylinder(f"Airlock_{idx}", 0.27, 0.88, (dx * 1.16, dy * 1.16, 0.17), rot=rot_tube, verts=24, mat=m_slate, col=col_base, bevel=0.01)
        build_cylinder(f"AirlockRing_{idx}", 0.30, 0.09, (dx * 1.54, dy * 1.54, 0.17), rot=rot_tube, verts=24, mat=m_dark_iron, col=col_base, bevel=0.01)
        for s in (0.92, 1.18, 1.40):
            build_cylinder(f"AirlockRib_{idx}_{s:.2f}", 0.285, 0.04, (dx * s, dy * s, 0.17), rot=rot_tube, verts=24, mat=m_gunmetal, col=col_base, bevel=0.006)
        perp_x, perp_y = -dy, dx
        for side in (-1, 1):
            build_box(
                f"AirlockWin_{idx}_{side}",
                (0.28, 0.05, 0.09) if dy == 0 else (0.05, 0.28, 0.09),
                (dx * 1.20 + perp_x * side * 0.255, dy * 1.20 + perp_y * side * 0.255, 0.22),
                mat=m_window,
                col=col_base,
                bevel=0.004,
            )
    build_cylinder("BaseFoundation", 1.02, 0.14, (0, 0, 0.07), rot=(0, 0, math.pi / 8), verts=8, mat=m_dark_iron, col=col_base, bevel=0.025)

    # Armored octagonal plinth
    build_cylinder("PlinthLower", 0.96, 0.22, (0, 0, 0.20), rot=(0, 0, math.pi / 8), verts=8, mat=m_gunmetal, col=col_upper, bevel=0.028)
    build_cylinder("PlinthTrim", 0.88, 0.045, (0, 0, 0.315), rot=(0, 0, math.pi / 8), verts=8, mat=m_amber_trim, col=col_upper, bevel=0.008)
    build_cylinder("PlinthUpper", 0.78, 0.16, (0, 0, 0.40), rot=(0, 0, math.pi / 8), verts=8, mat=m_slate, col=col_upper, bevel=0.022)

    for k in range(4):
        ang = math.radians(45 + k * 90)
        vx = math.cos(ang) * 0.80
        vy = math.sin(ang) * 0.80
        build_box(f"IntakeHousing_{k}", (0.18, 0.44, 0.20), (vx, vy, 0.24), rot=(0, 0, ang), mat=m_dark_iron, col=col_upper, bevel=0.012)
        for slat_z in (0.18, 0.225, 0.27, 0.315):
            build_box(f"IntakeLouver_{k}_{slat_z:.3f}", (0.08, 0.36, 0.022), (math.cos(ang) * 0.87, math.sin(ang) * 0.87, slat_z), rot=(0, 0.28, ang), mat=m_olive, col=col_upper, bevel=0.003)

    for k in range(4):
        ang = math.radians(k * 90 + 45)
        sx = math.cos(ang) * 0.56
        sy = math.sin(ang) * 0.56
        build_box(f"Buttress_{k}", (0.50, 0.11, 0.13), (sx, sy, 0.62), rot=(0, -0.78, ang), mat=m_gunmetal, col=col_upper, bevel=0.012)
        build_box(f"ButtressFoot_{k}", (0.16, 0.16, 0.08), (math.cos(ang) * 0.72, math.sin(ang) * 0.72, 0.48), rot=(0, 0, ang), mat=m_dark_iron, col=col_upper, bevel=0.01)

    build_cylinder("CatwalkRing", 0.64, 0.055, (0, 0, 0.58), verts=24, mat=m_dark_iron, col=col_upper, bevel=0.008)
    build_cylinder("CatwalkDeck", 0.58, 0.07, (0, 0, 0.54), verts=24, mat=m_gunmetal, col=col_upper, bevel=0.01)

    # Central condenser tower
    build_cylinder("TowerCore", 0.39, 1.38, (0, 0, 1.15), verts=32, mat=m_slate, col=col_upper, bevel=0.016)
    for z in (0.76, 1.14, 1.52):
        build_cylinder(f"TowerGlowCore_{z:.2f}", 0.405, 0.065, (0, 0, z), verts=32, mat=m_cyan, col=col_upper, bevel=0.0)
        build_cylinder(f"FlangeLow_{z:.2f}", 0.465, 0.055, (0, 0, z - 0.058), verts=32, mat=m_dark_iron, col=col_upper, bevel=0.010)
        build_cylinder(f"FlangeHigh_{z:.2f}", 0.465, 0.055, (0, 0, z + 0.058), verts=32, mat=m_dark_iron, col=col_upper, bevel=0.010)
        for g in range(8):
            ang = math.radians(g * 45 + 22.5)
            build_box(
                f"VentStrut_{z:.2f}_{g}",
                (0.055, 0.04, 0.14),
                (math.cos(ang) * 0.425, math.sin(ang) * 0.425, z),
                rot=(0, 0, ang),
                mat=m_gunmetal,
                col=col_upper,
                bevel=0.005,
            )

    for g in range(8):
        ang = math.radians(g * 45)
        build_box(f"CoolingFin_{g}", (0.14, 0.042, 1.12), (math.cos(ang) * 0.44, math.sin(ang) * 0.44, 1.14), rot=(0, 0, ang), mat=m_slate_light, col=col_upper, bevel=0.007)

    build_cylinder("NozzleShroud", 0.49, 0.18, (0, 0, 1.84), verts=32, mat=m_dark_iron, col=col_upper, bevel=0.025)
    build_cylinder("NozzleLip", 0.43, 0.12, (0, 0, 1.93), verts=32, mat=m_slate_light, col=col_upper, bevel=0.018)
    build_cylinder("NozzleThroatDark", 0.34, 0.06, (0, 0, 1.975), verts=32, mat=m_dark_iron, col=col_upper, bevel=0.0)
    build_cylinder("PlasmaVent", 0.29, 0.04, (0, 0, 1.995), verts=32, mat=m_cyan, col=col_upper, bevel=0.0)
    build_box("NozzleBaffleA", (0.58, 0.032, 0.05), (0, 0, 2.005), mat=m_gunmetal, col=col_upper, bevel=0.005)
    build_box("NozzleBaffleB", (0.032, 0.58, 0.05), (0, 0, 2.005), mat=m_gunmetal, col=col_upper, bevel=0.005)

    # Flanking cryogenic gas-scrubber silos
    for name, (sx, sy), rad, h, z_base in (
        ("SiloLeft", (-0.50, -0.50), 0.22, 0.86, 0.38),
        ("SiloRight", (0.50, 0.48), 0.19, 0.74, 0.38),
    ):
        build_cylinder(name, rad, h, (sx, sy, z_base + h * 0.5), verts=24, mat=m_slate_light, col=col_upper, bevel=0.014)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=rad * 0.98, location=(sx, sy, z_base + h))
        cap = bpy.context.active_object
        cap.name = name + "_Cap"
        cap.scale = (1.0, 1.0, 0.52)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        shade_smooth_bevel(cap)
        add_obj(cap, m_gunmetal, col_upper)
        for frac in (0.20, 0.55, 0.88):
            build_cylinder(f"{name}_Band_{frac:.2f}", rad + 0.022, 0.055, (sx, sy, z_base + h * frac), verts=24, mat=m_dark_iron, col=col_upper, bevel=0.008)
        build_cylinder(f"{name}_Gauge", rad + 0.014, 0.06, (sx, sy, z_base + h * 0.72), verts=24, mat=m_cyan, col=col_upper, bevel=0.0)
        build_pipe(
            f"{name}_PipeUpper",
            [
                (sx, sy, z_base + h + 0.08),
                (sx * 0.95, sy * 0.95, z_base + h + 0.20),
                (sx * 0.55, sy * 0.55, z_base + h + 0.16),
                (sx * 0.36, sy * 0.36, z_base + h - 0.04),
            ],
            0.042,
            m_copper,
            col_upper,
        )
        build_pipe(
            f"{name}_PipeLower",
            [
                (sx, sy, z_base + 0.22),
                (sx * 0.80, sy * 0.80, z_base + 0.18),
                (sx * 0.44, sy * 0.44, z_base + 0.26),
            ],
            0.036,
            m_gunmetal,
            col_upper,
        )

    # Aviation beacon & telemetry box
    mast_x, mast_y = -0.50, -0.50
    build_cylinder("BeaconMast", 0.025, 0.55, (mast_x, mast_y, 1.54), verts=12, mat=m_dark_iron, col=col_upper, bevel=0.0)
    build_cylinder("BeaconCollar", 0.052, 0.055, (mast_x, mast_y, 1.80), verts=12, mat=m_gunmetal, col=col_upper, bevel=0.006)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.056, location=(mast_x, mast_y, 1.86))
    beacon = bpy.context.active_object
    beacon.name = "AviationBeacon"
    shade_smooth_bevel(beacon)
    add_obj(beacon, m_red, col_upper)

    build_box("TelemetryBox", (0.22, 0.18, 0.18), (0.36, -0.54, 0.56), rot=(0, 0, 0.4), mat=m_olive, col=col_upper, bevel=0.012)
    build_cylinder("AnemometerPost", 0.022, 0.36, (0.36, -0.54, 0.78), verts=10, mat=m_dark_iron, col=col_upper, bevel=0.0)
    build_box("SensorBar", (0.24, 0.03, 0.03), (0.36, -0.54, 0.96), rot=(0, 0, 0.78), mat=m_slate_light, col=col_upper, bevel=0.004)

    # Orthographic dimetric 2:1 camera rig
    cam_data = bpy.data.cameras.new("IsoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 3.85
    cam = bpy.data.objects.new("IsoCam", cam_data)
    scene.collection.objects.link(cam)
    rot_e = Euler((math.radians(60.0), 0.0, math.radians(45.0)), "XYZ")
    cam.rotation_euler = rot_e
    forward = rot_e.to_matrix() @ Vector((0.0, 0.0, -1.0))
    target = Vector((0.0, 0.0, 0.92))
    cam.location = target - forward * 14.0
    scene.camera = cam

    # 3-point lighting rig (upper-left key, cool rim fill, warm regolith bounce)
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.14, 0.18, 0.24, 1.0)
        bg.inputs["Strength"].default_value = 0.75

    key_data = bpy.data.lights.new("KeySun", type="SUN")
    key_data.energy = 3.6
    key_data.angle = math.radians(6.0)
    key_data.color = (1.0, 0.96, 0.90)
    key_obj = bpy.data.objects.new("KeySun", key_data)
    key_obj.rotation_euler = Euler((math.radians(46.0), math.radians(-18.0), math.radians(105.0)), "XYZ")
    scene.collection.objects.link(key_obj)

    fill_data = bpy.data.lights.new("FillSun", type="SUN")
    fill_data.energy = 1.05
    fill_data.angle = math.radians(24.0)
    fill_data.color = (0.68, 0.82, 1.0)
    fill_obj = bpy.data.objects.new("FillSun", fill_data)
    fill_obj.rotation_euler = Euler((math.radians(58.0), math.radians(15.0), math.radians(-30.0)), "XYZ")
    scene.collection.objects.link(fill_obj)

    bounce_data = bpy.data.lights.new("GroundBounce", type="SUN")
    bounce_data.energy = 0.42
    bounce_data.angle = math.radians(45.0)
    bounce_data.color = (0.95, 0.56, 0.36)
    bounce_obj = bpy.data.objects.new("GroundBounce", bounce_data)
    bounce_obj.rotation_euler = Euler((math.radians(125.0), 0.0, math.radians(40.0)), "XYZ")
    scene.collection.objects.link(bounce_obj)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0.15

    full_path = args.out_dir / "hero_full.png"
    upper_path = args.out_dir / "hero_upper.png"

    col_base.hide_render = False
    scene.render.filepath = str(full_path)
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {full_path}")

    col_base.hide_render = True
    scene.render.filepath = str(upper_path)
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {upper_path}")

    if args.preview_out is not None:
        save_preview(full_path, upper_path, args.preview_out)


if __name__ == "__main__":
    build_and_render(parse_args())
