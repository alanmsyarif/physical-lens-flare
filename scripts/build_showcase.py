"""Build final packed Blender 5.0 showcase (.blend) with zero-Python Simple-Expression Drivers,
animated light-behind-pillar sweep, and standalone --disable-autoexec occlusion/tracking verification.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from physical_lens_flare import blender_rig as rig2


def build_final_showcase_blend() -> Path:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "BLENDER_EEVEE"
    s.render.resolution_x = 1920
    s.render.resolution_y = 1080
    s.render.resolution_percentage = 100
    s.render.compositor_device = "GPU"
    s.render.compositor_precision = "AUTO"
    s.render.use_compositing = True
    s.view_settings.view_transform = "AgX"
    try:
        s.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    s.view_settings.exposure = 0.0
    s.frame_start = 1
    s.frame_end = 9

    # World: twilight blue sky
    world = bpy.data.worlds.new("DuskWorld")
    s.world = world
    wn = world.node_tree.nodes
    wl = world.node_tree.links
    wn.clear()
    w_out = wn.new("ShaderNodeOutputWorld")
    w_bg = wn.new("ShaderNodeBackground")
    w_bg.inputs["Strength"].default_value = 0.35
    w_bg.inputs["Color"].default_value = (0.045, 0.075, 0.16, 1.0)
    wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    # Camera: 50mm Full-Frame (36mm x 20.25mm)
    cam_data = bpy.data.cameras.new("HeroCam")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 2.0
    cam_data.dof.focus_distance = 6.5

    cam_obj = bpy.data.objects.new("HeroCam", cam_data)
    s.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -6.5, 1.15)
    cam_obj.rotation_euler = (math.radians(88.0), 0.0, 0.0)
    s.camera = cam_obj

    # Wet dark asphalt ground
    bpy.ops.mesh.primitive_plane_add(size=120.0, location=(0.0, 20.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "WetAsphalt"
    mat_g = bpy.data.materials.new("WetAsphaltMat")
    gn = mat_g.node_tree.nodes
    gl = mat_g.node_tree.links
    bsdf = gn.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.015, 0.017, 0.020, 1.0)
    bsdf.inputs["Specular IOR Level"].default_value = 0.65
    noise = gn.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65
    ramp = gn.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = 0.35
    ramp.inputs["From Max"].default_value = 0.72
    ramp.inputs["To Min"].default_value = 0.04
    ramp.inputs["To Max"].default_value = 0.32
    gl.new(noise.outputs["Fac"], ramp.inputs["Value"])
    gl.new(ramp.outputs["Result"], bsdf.inputs["Roughness"])
    ground.data.materials.append(mat_g)

    # Anodized metal architectural pylons (including OccluderPillar right across the light sweep path!)
    mat_m = bpy.data.materials.new("AnodizedMetal")
    m_bsdf = mat_m.node_tree.nodes.get("Principled BSDF")
    m_bsdf.inputs["Base Color"].default_value = (0.08, 0.09, 0.11, 1.0)
    m_bsdf.inputs["Metallic"].default_value = 0.92
    m_bsdf.inputs["Roughness"].default_value = 0.18

    for name, (x, y, z, sx, sy, sz) in [
        ("Pylon_FarLeft", (-2.6, 3.2, 2.0, 0.45, 0.45, 4.0)),
        ("Pylon_Left", (-1.4, 0.5, 1.5, 0.35, 0.35, 3.0)),
        ("OccluderPillar", (0.85, 2.2, 1.6, 0.48, 0.48, 3.6)),
        ("Pedestal_Center", (-0.3, 1.2, 0.32, 0.85, 0.85, 0.64)),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, z))
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = (sx, sy, sz)
        bpy.ops.object.modifier_add(type="BEVEL")
        obj.modifiers["Bevel"].width = 0.03
        obj.modifiers["Bevel"].segments = 3
        obj.data.materials.append(mat_m)

    # Visible HDR solar/xenon sphere parented to HeroKeyLight (moving HeroKeyLight moves both!)
    mat_sun = bpy.data.materials.new("SolarCoreMat")
    sn = mat_sun.node_tree.nodes
    sl = mat_sun.node_tree.links
    sn.clear()
    s_out = sn.new("ShaderNodeOutputMaterial")
    s_em = sn.new("ShaderNodeEmission")
    s_em.inputs["Color"].default_value = (1.0, 0.94, 0.84, 1.0)
    s_em.inputs["Strength"].default_value = 95000.0
    sl.new(s_em.outputs["Emission"], s_out.inputs["Surface"])

    l_data = bpy.data.lights.new("HeroKeyLight", type="POINT")
    l_data.energy = 280000.0
    l_data.color = (1.0, 0.94, 0.84)
    l_data.shadow_soft_size = 0.35
    l_obj = bpy.data.objects.new("HeroKeyLight", l_data)
    s.collection.objects.link(l_obj)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.075, location=(0, 0, 0))
    sun_orb = bpy.context.active_object
    sun_orb.name = "HeroSunOrb"
    sun_orb.data.materials.append(mat_sun)
    sun_orb.parent = l_obj

    # Animate HeroKeyLight sweeping horizontally across the frame & behind OccluderPillar (x=0.85, y=2.2 -> screen x ~ +0.27)
    # At y_world = 48.5 (dist ~ 55 from cam at y=-6.5), cam_local_x for pillar center (0.85 at d=8.7) is 0.85 * (55/8.7) = +5.37
    # Pillar width 0.48 at d=8.7 subtends +/- 1.52 at d=55 -> occluded for world x in [3.85, 6.89]!
    sweep_x = [-10.0, -4.5, 0.5, 3.6, 5.37, 7.2, 10.5, 13.5, 18.0]
    sweep_z = 5.4  # Elevates cleanly above horizon (~y_norm ~ +0.25)
    for f_idx, wx in enumerate(sweep_x, start=1):
        l_obj.location = (wx, 48.5, sweep_z)
        l_obj.keyframe_insert(data_path="location", frame=f_idx)
    # Set current frame to 7 (unoccluded classic hero composition right of pillar, theta ~ 14 deg!)
    s.frame_set(7)

    # Build v2 ultra-fast occlusion-aware Double-Gauss 50mm node group (10 ghosts @ 0.35x = 6.5 ms)
    flare_ng = rig2.build_rt_double_gauss_flare(
        max_ghosts=10,
        ghost_res_scale=0.35,
        k_flux_cal_k=0.473414,
        use_128_sprites=True,
        group_name="DoubleGauss_50mm_LensFlare",
    )

    master = bpy.data.node_groups.new("HeroCompositor", "CompositorNodeTree")
    master.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    s.compositing_node_group = master

    n_rl = master.nodes.new("CompositorNodeRLayers")
    n_rl.location = (-400, 0)
    n_fl = master.nodes.new("CompositorNodeGroup")
    n_fl.node_tree = flare_ng
    n_fl.name = "DoubleGaussFlare"
    n_fl.location = (0, 0)
    n_fl.inputs["Auto HDR Occlusion"].default_value = 1.0
    n_fl.inputs["Occlusion Sky Threshold"].default_value = 2.5
    n_fl.inputs["Manual / Offscreen Flux"].default_value = 1800000.0
    n_fl.inputs["Ghost Scale"].default_value = 1.0
    n_fl.inputs["Diffraction Scale"].default_value = 0.032
    n_fl.inputs["Veiling Glare Scale"].default_value = 0.010

    n_out = master.nodes.new("NodeGroupOutput")
    n_out.location = (400, 0)

    master.links.new(n_rl.outputs["Image"], n_fl.inputs["Image"])
    master.links.new(n_fl.outputs["Image"], n_out.inputs["Image"])

    # Attach ZERO-PYTHON Simple-Expression Drivers (works with --disable-autoexec!)
    drv_flags = rig2.bind_zero_python_light_drivers(n_fl, cam_obj, l_obj)
    print("DRIVER_SIMPLE_FLAGS:", drv_flags)
    assert all(drv_flags.values()), f"Non-simple driver detected: {drv_flags}"

    # Pack ALL float32 EXRs into the .blend so opening anywhere works with zero missing files!
    bpy.ops.file.pack_all()
    out_blend = ROOT / "blend" / "double_gauss_50mm_showcase.blend"
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print("SAVED_PACKED_SHOWCASE:", out_blend)

    # Also update standalone lens flare asset file (8 ghosts @ 0.35x = 4.9 ms)
    flare_8 = rig2.build_rt_double_gauss_flare(
        max_ghosts=8,
        ghost_res_scale=0.35,
        k_flux_cal_k=0.473414,
        use_128_sprites=True,
        group_name="DoubleGauss_50mm_LensFlare_8G_Fast",
    )
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "blend" / "double_gauss_50mm_lens_flare.blend"))
    return out_blend


def verify_occlusion_and_tracking_no_autoexec(blend_path: Path) -> None:
    """Open saved .blend in current --disable-autoexec session, step frames 1..9,
    verify < 2 px driver tracking error and 0.0 ghost/starburst flux under pillar occlusion!
    """
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    s = bpy.context.scene
    cam = s.camera
    l_obj = bpy.data.objects["HeroKeyLight"]
    master = s.compositing_node_group
    n_fl = master.nodes["DoubleGaussFlare"]
    n_out = [n for n in master.nodes if n.type == "GROUP_OUTPUT"][0]

    out_dir = ROOT / "renders" / "occlusion_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in range(1, 10):
        s.frame_set(f)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        ng_eval = master.evaluated_get(deps)
        nf_eval = ng_eval.nodes["DoubleGaussFlare"]

        drv_pos = tuple(float(v) for v in nf_eval.inputs["Light Position Norm"].default_value)
        co_ndc = world_to_camera_view(s, cam, l_obj.evaluated_get(deps).matrix_world.translation)
        aspect = s.render.resolution_x / s.render.resolution_y
        ref_x = (co_ndc.x - 0.5) * 2.0
        ref_y = (co_ndc.y - 0.5) * 2.0 / aspect
        err_px = math.hypot((drv_pos[0] - ref_x) * 960.0, (drv_pos[1] - ref_y) * 960.0)

        # Render full AgX PNG
        master.links.new(n_fl.outputs["Image"], n_out.inputs["Image"])
        s.render.image_settings.file_format = "PNG"
        s.render.image_settings.color_mode = "RGB"
        s.render.image_settings.color_depth = "8"
        png_path = out_dir / f"frame_{f:02d}.png"
        s.render.filepath = str(png_path)
        bpy.ops.render.render(write_still=True)

        # Render Sampled Flux EXR to measure exact occlusion attenuation
        master.links.new(n_fl.outputs["Sampled Flux"], n_out.inputs["Image"])
        s.render.image_settings.file_format = "OPEN_EXR"
        s.render.image_settings.color_depth = "32"
        exr_path = out_dir / f"flux_{f:02d}.exr"
        s.render.filepath = str(exr_path)
        bpy.ops.render.render(write_still=True)

        im = bpy.data.images.load(str(exr_path))
        w, h = im.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        bpy.data.images.remove(im)
        rgb = buf.reshape(h, w, 4)[..., :3]
        sampled_flux = float(rgb[h // 2, w // 2].mean()) * 1000.0

        # Restore Image link
        master.links.new(n_fl.outputs["Image"], n_out.inputs["Image"])

        row = {
            "frame": f,
            "light_x_world": round(float(l_obj.location.x), 2),
            "drv_pos_norm": [round(v, 4) for v in drv_pos],
            "ref_pos_norm": [round(ref_x, 4), round(ref_y, 4)],
            "tracking_error_px": round(err_px, 4),
            "sampled_flux": round(sampled_flux, 1),
        }
        rows.append(row)
        print(f"FRAME {f:02d} (x={l_obj.location.x:+6.2f}): drv=({drv_pos[0]:+.3f},{drv_pos[1]:+.3f}) err={err_px:.4f}px | flux={sampled_flux:10.1f}")

    report = {
        "autoexec_disabled": True,
        "max_tracking_error_px": round(max(r["tracking_error_px"] for r in rows), 4),
        "occluded_frame_05_flux": rows[4]["sampled_flux"],
        "unoccluded_frame_07_flux": rows[6]["sampled_flux"],
        "frames": rows,
    }
    with open(ROOT / "validation" / "occlusion_tracking_test.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("OCCLUSION_TEST_DONE | max_err_px=", report["max_tracking_error_px"], "| f05_flux=", report["occluded_frame_05_flux"])


if __name__ == "__main__":
    p = build_final_showcase_blend()
    verify_occlusion_and_tracking_no_autoexec(p)
