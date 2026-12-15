"""Scene-light path vs the hero scene's SunDisc method, in real Cycles (bpy 5.3). Writes cycles_validation.json + .md.

Every camera of one small scene is rendered twice:
  REF  : the world draws the sun's disc for camera rays (limb-darkened, integrating to the lamp's irradiance; the construction
         of scripts/build_scene_v3.make_world) with SunDisc / SunMask AOVs. E_src = sum of the SunDisc pass: occlusion exactly
         as Cycles sees it (alpha, depth of field included). This is how the hero plates were flared.
  LAMP : what a hobbyist has, a plain sun lamp (invisible to the camera). Sources come from blender_scene.flare_sources():
         direction, irradiance from the lamp settings, occlusion by ray casts; the engine inserts the disc.
Both renders then go through pipeline.render_flare. Compared: E_src, sun position, and the final images (energy, FLIP HDR).

    python research/scene_lights/cycles_validation.py            # needs `pip install bpy` (5.3) and the repo requirements
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import blender_scene as bs  # noqa: E402
from physical_lens_flare import pipeline, sources  # noqa: E402

HERE = Path(__file__).resolve().parent
W, H = 480, 270
SAMPLES = 128
SUN_E = np.array([3.2, 2.9, 2.4])          # W/m^2, a typical hobbyist sun strength with a warm colour
SUN_ANGLE = math.radians(0.53)
SUN_DIR = Vector((0.0, 1.0, math.tan(math.radians(9.0)))).normalized()     # toward the sun: north, 9 deg up
SKY = (0.22, 0.30, 0.42)

spec = importlib.util.spec_from_file_location("bsv3", ROOT / "scripts/build_scene_v3.py")
bsv3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bsv3)                # stdlib-only at import time; provides read_plate (multilayer EXR reader)


def _n(nt, typ, **kw):
    n = nt.nodes.new(typ)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def make_world(scene, disc):
    """Uniform sky; with disc=True also the camera-ray-only solar disc + SunDisc/SunMask AOVs (build_scene_v3.make_world)."""
    w = bpy.data.worlds.new("w_disc" if disc else "w_plain")
    nt = w.node_tree if w.node_tree else None
    if nt is None:
        w.use_nodes = True
        nt = w.node_tree
    nt.nodes.clear()
    out = _n(nt, "ShaderNodeOutputWorld")
    bg = _n(nt, "ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*SKY, 1)
    if not disc:
        nt.links.new(bg.outputs[0], out.inputs[0])
        return w
    s, rho, u = SUN_DIR, SUN_ANGLE / 2, sources.SUN_LIMB_U
    geo = _n(nt, "ShaderNodeNewGeometry")
    d = _n(nt, "ShaderNodeVectorMath", operation="NORMALIZE")
    nt.links.new(geo.outputs["Position"], d.inputs[0])
    cr = _n(nt, "ShaderNodeVectorMath", operation="CROSS_PRODUCT")
    cr.inputs[1].default_value = tuple(s)
    nt.links.new(d.outputs[0], cr.inputs[0])
    sin_t = _n(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(cr.outputs[0], sin_t.inputs[0])
    dt = _n(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    dt.inputs[1].default_value = tuple(s)
    nt.links.new(d.outputs[0], dt.inputs[0])
    q = _n(nt, "ShaderNodeMath", operation="DIVIDE")
    nt.links.new(sin_t.outputs["Value"], q.inputs[0])
    q.inputs[1].default_value = math.sin(rho)
    inside = _n(nt, "ShaderNodeMath", operation="LESS_THAN")
    nt.links.new(q.outputs[0], inside.inputs[0])
    inside.inputs[1].default_value = 1.0
    front = _n(nt, "ShaderNodeMath", operation="GREATER_THAN")
    nt.links.new(dt.outputs["Value"], front.inputs[0])
    front.inputs[1].default_value = 0.0
    q2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(q.outputs[0], q2.inputs[0])
    nt.links.new(q.outputs[0], q2.inputs[1])
    one_m = _n(nt, "ShaderNodeMath", operation="SUBTRACT", use_clamp=True)
    one_m.inputs[0].default_value = 1.0
    nt.links.new(q2.outputs[0], one_m.inputs[1])
    mu = _n(nt, "ShaderNodeMath", operation="SQRT")
    nt.links.new(one_m.outputs[0], mu.inputs[0])
    limb = _n(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(mu.outputs[0], limb.inputs[0])
    limb.inputs[1].default_value = u / (1 - u / 3)
    limb.inputs[2].default_value = (1 - u) / (1 - u / 3)
    lp = _n(nt, "ShaderNodeLightPath")
    g1 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(inside.outputs[0], g1.inputs[0])
    nt.links.new(front.outputs[0], g1.inputs[1])
    gate = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(g1.outputs[0], gate.inputs[0])
    nt.links.new(lp.outputs["Is Camera Ray"], gate.inputs[1])
    amp = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(limb.outputs[0], amp.inputs[0])
    nt.links.new(gate.outputs[0], amp.inputs[1])
    omega = 2 * math.pi * (1 - math.cos(rho))
    col = _n(nt, "ShaderNodeVectorMath", operation="SCALE")
    col.inputs[0].default_value = tuple(float(x) / omega for x in SUN_E)
    nt.links.new(amp.outputs[0], col.inputs["Scale"])
    em = _n(nt, "ShaderNodeEmission")
    nt.links.new(col.outputs[0], em.inputs["Color"])
    add = _n(nt, "ShaderNodeAddShader")
    nt.links.new(bg.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs[0])
    a1 = _n(nt, "ShaderNodeOutputAOV", aov_name="SunDisc")
    nt.links.new(col.outputs[0], a1.inputs["Color"])
    a2 = _n(nt, "ShaderNodeOutputAOV", aov_name="SunMask")
    nt.links.new(gate.outputs[0], a2.inputs["Value"])
    return w


def material(name, rgb, alpha_checker=None):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = _n(nt, "ShaderNodeOutputMaterial")
    d = _n(nt, "ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (*rgb, 1)
    if alpha_checker is None:
        nt.links.new(d.outputs[0], o.inputs[0])
        return m
    # leaf card: alpha-clipped checker of `alpha_checker` metres (half of it transparent), as foliage cards are built
    tc = _n(nt, "ShaderNodeTexCoord")
    ck = _n(nt, "ShaderNodeTexChecker")
    ck.inputs["Scale"].default_value = 1.0 / alpha_checker
    ck.inputs["Color1"].default_value = (1, 1, 1, 1)
    ck.inputs["Color2"].default_value = (0, 0, 0, 1)
    nt.links.new(tc.outputs["Object"], ck.inputs["Vector"])
    tr = _n(nt, "ShaderNodeBsdfTransparent")
    mix = _n(nt, "ShaderNodeMixShader")
    nt.links.new(ck.outputs["Fac"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(d.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], o.inputs[0])
    return m


def box(scene, name, center, size, mat, rot_z=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = size
    ob.rotation_euler = (0, 0, rot_z)
    ob.data.materials.append(mat)
    return ob


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = SAMPLES
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.seed = 7
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    sc.view_layers[0].use_pass_z = True
    for nm, typ in (("SunDisc", "COLOR"), ("SunMask", "VALUE")):
        a = sc.view_layers[0].aovs.add()
        a.name, a.type = nm, typ
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = float(SUN_E.max())
    sun.data.color = tuple(float(x) for x in SUN_E / SUN_E.max())
    sun.data.angle = SUN_ANGLE
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(SUN_DIR)
    sc.collection.objects.link(sun)
    grey = material("grey", (0.18, 0.18, 0.18))
    box(sc, "ground", (0, 50, -0.05), (400, 400, 0.1), grey)
    # pole: left edge on the sun line, 12 m away, covering the right half of the disc for camera 'pole'
    cam_pos = Vector((0, 0, 1.6))
    p = cam_pos + 12.0 * SUN_DIR
    right = SUN_DIR.cross(Vector((0, 0, 1))).normalized()
    box(sc, "pole", p + right * 0.25 + Vector((0, 0.0, 0)), (0.5, 0.1, 2 * p.z + 2), material("pole", (0.05, 0.04, 0.03)))
    # leaf card for camera 'leaves', offset in azimuth so it does not touch the other views
    leaf_dir = (Vector((math.sin(math.radians(-25)), math.cos(math.radians(-25)), 0)) * math.cos(math.radians(9))
                + Vector((0, 0, math.sin(math.radians(9)))))
    q = cam_pos + 10.0 * leaf_dir.normalized()
    card = box(sc, "leaf_card", q, (1.0, 0.002, 1.0), material("leaf", (0.1, 0.25, 0.05), alpha_checker=0.025),
               rot_z=math.radians(25))
    return sc, cam_pos, leaf_dir, card


def camera(sc, name, loc, look, focal=50.0, fstop=5.6):
    c = bpy.data.cameras.new(name)
    c.lens, c.sensor_width, c.sensor_fit = focal, 36.0, "AUTO"
    c.dof.use_dof = False
    c.dof.aperture_fstop = fstop
    ob = bpy.data.objects.new(name, c)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector(look).to_track_quat("-Z", "Y")
    return ob


def aim(direction, d_az_deg, d_el_deg):
    """Camera forward vector rotated off `direction` so the sun sits off-centre in the frame."""
    az = math.atan2(direction.x, direction.y) + math.radians(d_az_deg)
    el = math.asin(direction.z) + math.radians(d_el_deg)
    return Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))


def render(sc, path):
    sc.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    sc.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    sc.render.image_settings.color_depth = "32"
    sc.render.filepath = str(path)
    sc.render.use_file_extension = False
    t = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    return bsv3.read_plate(path), time.perf_counter() - t


def flip_mean(a, b):
    try:
        import flip_evaluator
    except ImportError:
        return None
    return float(flip_evaluator.evaluate(np.maximum(a, 0), np.maximum(b, 0), "HDR", applyMagma=False)[1])


def compare(out_ref, out_x):
    return {"energy_ratio": (out_x.sum((0, 1)) / out_ref.sum((0, 1))).tolist(),
            "abs_diff_rel": float(np.abs(out_x - out_ref).sum() / np.abs(out_ref).sum()),
            "flip_hdr_mean": flip_mean(out_ref, out_x)}


def save_pngs(name, **imgs):
    for k, im in imgs.items():
        bs.save_display(im, HERE / "validation_images" / f"{name}_{k}.png")


def sun_cases(sc, cam_pos, leaf_dir):
    right = SUN_DIR.cross(Vector((0, 0, 1))).normalized()
    clear = cam_pos + right * 3.0                         # 3 m to the side: the pole no longer covers the sun
    return [  # name, camera location, forward, focal, sun direction, note
        ("open", clear, aim(SUN_DIR, -9, -3), 50.0, SUN_DIR, "sun in open sky, upper left of centre"),
        ("pole", cam_pos, aim(SUN_DIR, 6, -2), 50.0, SUN_DIR, "right half of the disc behind an opaque pole"),
        ("leaves", cam_pos, aim(leaf_dir, 5, -2), 50.0, leaf_dir, "sun behind an alpha-clipped leaf card (50 % open, 2.5 cm checker)"),
        ("away", clear, aim(SUN_DIR, 60, 0), 50.0, SUN_DIR, "sun out of frame"),
        ("wide_35mm", clear, aim(SUN_DIR, -12, -4), 35.0, SUN_DIR, "35 mm: frame corners beyond the lens model's coverage"),
        ("tele_85mm", clear, aim(SUN_DIR, -4, -1.5), 85.0, SUN_DIR, "85 mm"),
    ]


def main():
    sc, cam_pos, leaf_dir, card = build()
    sun_ob = bpy.data.objects["Sun"]
    results = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name, loc, fwd, focal, sdir, note in sun_cases(sc, cam_pos, leaf_dir):
            sun_ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(sdir.normalized())
            cam = camera(sc, name, loc, fwd, focal)
            sc.camera = cam
            # REF: the hero method (disc drawn by the world for camera rays, SunDisc AOV), flared like render_cinematic.py
            sc.world = make_world_dir(sc, sdir.normalized())
            ref, t_ref = render(sc, td / f"{name}_ref.exr")
            # what a hobbyist's scene is: a plain world and the sun lamp
            sc.world = make_world(sc, False)
            plate, passes = bs.render_with_sun_passes(sc, td / f"{name}_lamp.exr")
            assert not any(a.name.startswith(bs.AOV_PREFIX) for a in sc.view_layers[0].aovs), "AOVs not restored"
            dg = bpy.context.evaluated_depsgraph_get()
            cm, aov_srcs, aov_warn = bs.flare_sources(sc, dg, sun_passes=passes)
            _, rc_srcs, rc_warn = bs.flare_sources(sc, dg)                     # ray-cast fallback (Eevee path)
            s_aov, s_rc = aov_srcs[0], rc_srcs[0]
            e_ref = ref["sun_disc"].sum((0, 1), dtype=np.float64)
            ref_src = sources.FlareSource("sun", "sun", s_aov.d_cam, s_aov.xy_px, e_ref, e_ref, 0.0, s_aov.in_frame_fraction)
            out_ref, _ = pipeline.render_flare(ref["rgba"][..., :3], [ref_src], cm, 5.6, quality="preview", noise=False)
            out_aov, info = pipeline.render_flare(plate, aov_srcs, cm, 5.6, quality="preview", noise=False)
            out_rc, _ = pipeline.render_flare(plate, rc_srcs, cm, 5.6, quality="preview", noise=False)
            extra = {}
            if focal < 40:   # the artistic switch, for cameras wider than the lens covers
                extra["aov_novig"], _ = pipeline.render_flare(plate, aov_srcs, cm, 5.6, quality="preview", noise=False,
                                                              lens_vignetting=False)
            sd = ref["sun_disc"][..., 1]
            cen = None
            if sd.sum() > 0:
                yy, xx = np.mgrid[:H, :W]
                cen = [float((sd * (xx + 0.5)).sum() / sd.sum()), float((sd * (yy + 0.5)).sum() / sd.sum())]
            full = s_aov.E_src_unoccluded_rgb[1] * s_aov.in_frame_fraction
            rec = {
                "case": name, "note": note, "focal_mm": focal,
                "E_src_ref_rgb": e_ref.tolist(),
                "E_src_aov_over_ref": (s_aov.E_src_rgb / e_ref).tolist() if e_ref.max() > 0 else None,
                "E_src_raycast_over_ref": (s_rc.E_src_rgb / e_ref).tolist() if e_ref.max() > 0 else None,
                "E_src_ref_over_analytic": float(e_ref[1] / full) if full > 0 else None,
                "visible_fraction": {"cycles_ref": float(e_ref[1] / full) if full > 0 else None,
                                     "aov": s_aov.visible_fraction, "raycast": s_rc.visible_fraction},
                "in_frame_fraction": s_aov.in_frame_fraction,
                "xy_model": None if s_aov.xy_px is None else list(s_aov.xy_px), "xy_ref_centroid": cen,
                "plate_diff_rel": None,
                "image_aov_vs_ref": compare(out_ref, out_aov),
                "image_raycast_vs_ref": compare(out_ref, out_rc),
                "warnings_aov": aov_warn + info["warnings"], "warnings_raycast": rc_warn,
                "render_s": [t_ref],
            }
            results.append(rec)
            print(json.dumps(rec, default=float))
            save_pngs(name, ref=out_ref, aov=out_aov, raycast=out_rc, **extra)
        results.append(point_case(sc, cam_pos, td))
    (HERE / "cycles_validation.json").write_text(json.dumps({"blender": bpy.app.version_string, "resolution": [W, H],
                                                              "samples": SAMPLES, "cases": results}, indent=1, default=float))


def point_case(sc, cam_pos, td):
    """A 2000 W point light (r = 5 cm) 8 m in front of a camera that faces away from the sun. REF: the light is visible to
    camera rays, so Cycles renders its in-focus image into the plate. MODEL: invisible (Blender's default), the engine
    inserts it from the light's settings."""
    sc.world = make_world(sc, False)
    fwd = aim(SUN_DIR, 150, 0)
    cam = camera(sc, "point_cam", cam_pos, fwd, 50.0)
    sc.camera = cam
    L = bpy.data.lights.new("Lamp", "POINT")
    L.energy, L.shadow_soft_size, L.color = 2000.0, 0.05, (1.0, 0.8, 0.6)
    ob = bpy.data.objects.new("Lamp", L)
    sc.collection.objects.link(ob)
    ob.location = cam_pos + 8.0 * aim(fwd, -3, 1.5)
    ob.visible_camera = True
    ref, _ = render(sc, td / "point_ref.exr")
    cm, src_ref, _ = bs.flare_sources(sc)
    ob.visible_camera = False
    lamp, _ = render(sc, td / "point_lamp.exr")
    _, src_mod, warn = bs.flare_sources(sc)
    pr = [s for s in src_ref if s.kind == "point"][0]
    pm = [s for s in src_mod if s.kind == "point"][0]
    in_plate = (ref["rgba"][..., :3] - lamp["rgba"][..., :3]).sum((0, 1), dtype=np.float64)
    out_ref, _ = pipeline.render_flare(ref["rgba"][..., :3], src_ref, cm, 5.6, quality="preview", noise=False)
    out_mod, info = pipeline.render_flare(lamp["rgba"][..., :3], src_mod, cm, 5.6, quality="preview", noise=False)
    rec = {"case": "point", "note": point_case.__doc__.split(". REF")[0],
           "cycles_image_energy_rgb": in_plate.tolist(), "E_src_model_rgb": pm.E_src_rgb.tolist(),
           "E_src_model_over_cycles": (pm.E_src_rgb / in_plate).tolist(), "inserted": pm.plate_add is not None,
           "ref_in_plate_flag": pr.plate_add is None, "image_model_vs_ref": compare(out_ref, out_mod),
           "warnings": warn + info["warnings"]}
    print(json.dumps(rec, default=float))
    save_pngs("point", ref=out_ref, model=out_mod)
    bpy.data.objects.remove(ob)
    return rec


def make_world_dir(sc, d):
    global SUN_DIR
    keep = SUN_DIR
    SUN_DIR = d
    try:
        return make_world(sc, True)
    finally:
        SUN_DIR = keep


def contact_sheet():
    """validation_sheet.png: rows = cases, columns = REF (SunDisc method) | AOV (default path) | RAYCAST (fallback); the
    35 mm row shows AOV with lens vignetting off (artistic switch) in the third column."""
    from PIL import Image, ImageDraw
    d = HERE / "validation_images"
    rows = [("open", ("ref", "aov", "raycast")), ("pole", ("ref", "aov", "raycast")), ("leaves", ("ref", "aov", "raycast")),
            ("wide_35mm", ("ref", "aov", "aov_novig")), ("point", ("ref", "model"))]
    tw, th = W // 2 * 2, H // 2 * 2
    sheet = Image.new("RGB", (3 * tw, len(rows) * th), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for r, (case, cols) in enumerate(rows):
        for c, col in enumerate(cols):
            sheet.paste(Image.open(d / f"{case}_{col}.png").resize((tw, th)), (c * tw, r * th))
            dr.text((c * tw + 6, r * th + 4), f"{case} / {col}", fill=(255, 255, 0))
    sheet.save(HERE / "validation_sheet.png")


if __name__ == "__main__":
    (HERE / "validation_images").mkdir(exist_ok=True)
    main()
    contact_sheet()
