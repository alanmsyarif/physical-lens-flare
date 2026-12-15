"""Three hobbyist-style Cycles plates for the control sensitivity sweep (needs `bpy` 5.3). Writes research/controls/_plates/
(gitignored, rebuilt by this script): <name>.pkl = {plate (H, W, 3), camera, sources} from the real scene-light path
(blender_scene.render_with_sun_passes + flare_sources), and <name>_plate.png (AgX, no flare).

    python research/controls/make_plates.py
"""
import math
import pickle
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import blender_scene as bs  # noqa: E402

OUT = Path(__file__).resolve().parent / "_plates"
W, H, SAMPLES = 480, 270, 64


def reset(sky):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device, sc.cycles.samples, sc.cycles.seed = "CPU", SAMPLES, 3
    sc.render.resolution_x, sc.render.resolution_y = W, H
    w = bpy.data.worlds.new("w")
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (*sky, 1)
    sc.world = w
    return sc


def mat(rgb):
    m = bpy.data.materials.new("m")
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
    return m


def box(loc, size, rgb):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    ob = bpy.context.active_object
    ob.scale = size
    ob.data.materials.append(mat(rgb))
    return ob


def ground_and_blocks(ground_rgb, block_rgb):
    box((0, 60, -0.05), (300, 300, 0.1), ground_rgb)
    for x, y, h in ((-14, 40, 9), (-6, 55, 14), (9, 48, 6), (20, 70, 18), (-25, 80, 22)):
        box((x, y, h / 2), (5, 5, h), block_rgb)


def sun(dir_to_sun, strength, color, angle_deg=0.53):
    L = bpy.data.lights.new("Sun", "SUN")
    L.energy, L.color, L.angle = strength, color, math.radians(angle_deg)
    ob = bpy.data.objects.new("Sun", L)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(dir_to_sun).normalized())
    bpy.context.scene.collection.objects.link(ob)


def camera(loc, look_dir, fstop=5.6):
    c = bpy.data.cameras.new("Cam")
    c.lens, c.dof.use_dof, c.dof.aperture_fstop, c.dof.focus_distance = 50.0, True, fstop, 30.0
    ob = bpy.data.objects.new("Cam", c)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector(look_dir).normalized().to_track_quat("-Z", "Y")
    bpy.context.scene.camera = ob


def az_el(az, el):
    a, e = math.radians(az), math.radians(el)
    return (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))


def day():
    reset((0.22, 0.30, 0.42))
    ground_and_blocks((0.18, 0.18, 0.17), (0.35, 0.33, 0.30))
    sun(az_el(8, 16), 3.2, (1.0, 0.92, 0.80))
    camera((0, 0, 1.6), az_el(0, 10))


def sunset():
    reset((0.045, 0.030, 0.022))
    ground_and_blocks((0.05, 0.045, 0.04), (0.08, 0.07, 0.06))
    sun(az_el(2.5, 3.5), 2.5, (1.0, 0.55, 0.28))
    camera((0, 0, 1.6), az_el(0, 5))


def night():
    reset((0.002, 0.0025, 0.004))
    ground_and_blocks((0.10, 0.10, 0.10), (0.2, 0.2, 0.2))
    p = bpy.data.objects.new("StreetLamp", bpy.data.lights.new("StreetLamp", "POINT"))
    p.data.energy, p.data.shadow_soft_size, p.data.color = 1500.0, 0.06, (1.0, 0.75, 0.45)
    p.location = (-3.0, 20.0, 5.0)
    bpy.context.scene.collection.objects.link(p)
    s = bpy.data.objects.new("CarLight", bpy.data.lights.new("CarLight", "SPOT"))
    s.data.energy, s.data.shadow_soft_size, s.data.spot_size = 800.0, 0.04, math.radians(70)
    s.location = (4.0, 15.0, 0.8)
    s.rotation_mode = "QUATERNION"
    s.rotation_quaternion = (Vector((0, 0, 1.6)) - s.location).to_track_quat("-Z", "Y")
    bpy.context.scene.collection.objects.link(s)
    camera((0, 0, 1.6), az_el(0, 4), fstop=2.8)


def main():
    OUT.mkdir(exist_ok=True)
    for name, build in (("day", day), ("sunset", sunset), ("night", night)):
        build()
        sc = bpy.context.scene
        with tempfile.TemporaryDirectory() as td:
            plate, passes = bs.render_with_sun_passes(sc, Path(td) / "p.exr")
        cam, srcs, warn = bs.flare_sources(sc, sun_passes=passes)
        for s in srcs:
            print(name, s.summary())
        (OUT / f"{name}.pkl").write_bytes(pickle.dumps({"plate": plate, "camera": cam, "sources": srcs,
                                                        "f_number": bs.f_number(sc), "warnings": warn}))
        bs.save_display(plate, OUT / f"{name}_plate.png")


if __name__ == "__main__":
    main()
