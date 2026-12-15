"""Measure Blender 5 light units in real Cycles (needs the `bpy` module or `blender -b --python`).

Each case renders a white Lambertian plane (Diffuse BSDF, colour 1) seen by an orthographic camera, world black, and reads the
mean pixel = radiance L = E / pi of the plane. From that: the irradiance E a light delivers, so the flare engine can turn
Blender light settings into the source energy it needs. Also checks whether lights are visible to camera rays and how
Film > Exposure scales the image. Writes measure_light_units.json next to this file.

    python research/scene_lights/measure_light_units.py          # with `pip install bpy` (Blender 5.3)
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

OUT = Path(__file__).resolve().parent / "measure_light_units.json"
RES = 64


def reset(samples=64):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.max_bounces = 0                 # direct light only: the plane is the only object
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.world = w
    return sc


def white_plane(sc, size=4.0):
    me = bpy.data.meshes.new("plane")
    s = size / 2
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new("plane", me)
    sc.collection.objects.link(ob)
    mat = bpy.data.materials.new("white")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (1, 1, 1, 1)
    d.inputs["Roughness"].default_value = 0.0
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(d.outputs[0], o.inputs[0])
    me.materials.append(mat)
    return ob


def ortho_cam_down(sc, z=10.0, scale=0.2):
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = scale
    ob = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(ob)
    ob.location = (0, 0, z)
    sc.camera = ob
    return ob


def persp_cam(sc, loc, look_at, lens=50.0):
    cam = bpy.data.cameras.new("pcam")
    cam.lens = lens
    ob = bpy.data.objects.new("pcam", cam)
    sc.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (Vector(look_at) - Vector(loc)).to_track_quat("-Z", "Y")
    sc.camera = ob
    return ob


def render_mean(sc, center_frac=1.0):
    path = "/tmp/_lu.exr"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    a = np.array(img.pixels[:], np.float32).reshape(RES, RES, 4)[..., :3]
    bpy.data.images.remove(img)
    n = max(1, int(RES * center_frac / 2))
    c = RES // 2
    return a[c - n:c + n, c - n:c + n].mean((0, 1)), a


def light(sc, kind, **kw):
    L = bpy.data.lights.new(kind, kind)
    for k, v in kw.items():
        setattr(L, k, v)
    ob = bpy.data.objects.new(kind, L)
    sc.collection.objects.link(ob)
    return ob


res = {"blender": bpy.app.version_string, "method": __doc__.splitlines()[0]}

# A. world of uniform radiance 1: E = pi, so a white Lambertian plane must render 1 (sanity of the measurement itself)
sc = reset()
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
white_plane(sc)
ortho_cam_down(sc)
m, _ = render_mean(sc)
res["A_world_L1_plane"] = m.tolist()

# B. sun lamp strength 1, normal incidence and 60 deg, 0.53 deg disc: plane radiance -> E = pi * L
for ang in (0.0, 60.0):
    sc = reset()
    white_plane(sc)
    ortho_cam_down(sc)
    s = light(sc, "SUN", energy=1.0, angle=math.radians(0.53))
    s.rotation_euler = (math.radians(ang), 0, 0)
    m, _ = render_mean(sc)
    res[f"B_sun_S1_inc{int(ang)}_plane_L"] = m.tolist()
    res[f"B_sun_S1_inc{int(ang)}_E_over_cos"] = float(math.pi * m.mean() / math.cos(math.radians(ang)))

# C. sun lamp seen directly by a perspective camera aimed at it: is the disc in the image?
sc = reset()
s = light(sc, "SUN", energy=1000.0, angle=math.radians(5.0))
s.rotation_euler = (0, 0, 0)            # shines along -Z: the sun is straight up
persp_cam(sc, (0, 0, 0), (0, 0, 10))
m, a = render_mean(sc)
res["C_sun_visible_to_camera_max"] = float(a.max())

# D. point light P = 1000 W, radius 0 and 0.05, at height h over the plane: E = pi L, I = E h^2 (W/sr per W of power)
for radius in (0.0, 0.05):
    for soft in (False, True):
        sc = reset(samples=128)
        white_plane(sc, size=20.0)
        ortho_cam_down(sc, z=5.0, scale=0.05)
        p = light(sc, "POINT", energy=1000.0, shadow_soft_size=radius)
        if hasattr(p.data, "use_soft_falloff"):
            p.data.use_soft_falloff = soft
        p.location = (0, 0, 2.0)
        m, _ = render_mean(sc)
        E = math.pi * m.mean()
        res[f"D_point_P1000_r{radius}_soft{int(soft)}_I_per_W"] = E * 2.0 ** 2 / 1000.0

# E. spot light, same power, 60 deg cone, aimed straight down: on-axis intensity per watt
sc = reset(samples=128)
white_plane(sc, size=20.0)
ortho_cam_down(sc, z=5.0, scale=0.05)
sp = light(sc, "SPOT", energy=1000.0, shadow_soft_size=0.0, spot_size=math.radians(60.0), spot_blend=0.0)
sp.location = (0, 0, 2.0)
m, _ = render_mean(sc)
res["E_spot_P1000_I_per_W_on_axis"] = math.pi * m.mean() * 4.0 / 1000.0

# F. point light of radius 0.1 m in view of a perspective camera: visible?  And with ray visibility 'camera' off
for vis in (True, False):
    sc = reset()
    p = light(sc, "POINT", energy=1000.0, shadow_soft_size=0.1)
    p.location = (0, 0, 5.0)
    p.visible_camera = vis
    persp_cam(sc, (0, 0, 0), (0, 0, 5))
    m, a = render_mean(sc)
    res[f"F_point_r0.1_visible_camera{int(vis)}_max"] = float(a.max())
    res[f"F_point_r0.1_visible_camera{int(vis)}_sum"] = float(a.sum())

# G. Film > Exposure: does it scale the rendered radiance (the plate) by 2^EV?
sc = reset()
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
white_plane(sc)
ortho_cam_down(sc)
sc.cycles.film_exposure = 2.0
m, _ = render_mean(sc)
res["G_film_exposure_2_plane"] = m.tolist()

# H. light exposure and blackbody temperature: sun S = 1, exposure 1, 3000 K -> E_rgb vs 2 * temperature_color
sc = reset()
white_plane(sc)
ortho_cam_down(sc)
s = light(sc, "SUN", energy=1.0, angle=math.radians(0.53))
s.data.exposure = 1.0
s.data.use_temperature = True
s.data.temperature = 3000.0
m, _ = render_mean(sc)
res["H_sun_exp1_3000K_E_rgb"] = (math.pi * m).tolist()
res["H_expected_2x_temperature_color"] = [2.0 * c for c in s.data.temperature_color]

# J. spot cone profile: spot 60 deg, blend 0.5, at height h; intensity I(theta) = E(theta) * r^2 / cos(theta) per watt
sc = reset(samples=256)
white_plane(sc, size=40.0)
cam = ortho_cam_down(sc, z=5.0, scale=4.0)
sp = light(sc, "SPOT", energy=1000.0, shadow_soft_size=0.0, spot_size=math.radians(60.0), spot_blend=0.5)
sp.location = (0, 0, 1.0)
_, a = render_mean(sc)
row = a[RES // 2, :, 1]
xs = ((np.arange(RES) + 0.5) / RES - 0.5) * 4.0
prof = []
for x, v in zip(xs, row):
    if x < 0:
        continue
    th = math.atan2(x, 1.0)
    r2 = x * x + 1.0
    prof.append([math.degrees(th), float(math.pi * v * r2 / math.cos(th) / 1000.0)])
res["J_spot60_blend0.5_I_per_W_vs_deg"] = prof

OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
