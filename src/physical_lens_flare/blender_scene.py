"""Blender adapter: the active camera and the scene's lights -> CameraModel + FlareSources. Needs `bpy` (inside Blender or the
`bpy` module). Everything physical lives in sources.py / pipeline.py; this file only reads Blender data.

    import bpy
    from physical_lens_flare import blender_scene, pipeline
    cam, srcs, warnings = blender_scene.flare_sources(bpy.context.scene)
    out, info = pipeline.render_flare(render_rgb, srcs, cam, f_number=blender_scene.f_number(bpy.context.scene))

Light units: research/scene_lights/REPORT.md (measured in Cycles 5.3). Occlusion: rays cast from the camera centre into the
evaluated scene, one per disc sample; geometry is treated as opaque (alpha-mapped leaves and glass block the light).
"""
from __future__ import annotations

import math

import numpy as np

from . import sources as S

DEFAULT_F_NUMBER = 5.6
FAR = 1.0e7     # ray length for distant (sun) lights, metres
MAX_SKIPS = 16  # ray-cast continuations through objects the render does not show
AOV_PREFIX = "FlareSun"


def _bpy():
    import bpy
    return bpy


def _m3(m):
    return np.array([[m[i][j] for j in range(3)] for i in range(3)], np.float64)


def camera_model(scene, cam_ob=None) -> S.CameraModel:
    cam_ob = cam_ob or scene.camera
    if cam_ob is None:
        raise ValueError("the scene has no active camera")
    c = cam_ob.data
    if c.type != "PERSP":
        raise ValueError(f"camera '{cam_ob.name}' is {c.type.lower()}; lens flare needs a perspective camera")
    r = scene.render
    W = int(round(r.resolution_x * r.resolution_percentage / 100))
    H = int(round(r.resolution_y * r.resolution_percentage / 100))
    return S.CameraModel.from_blender_fit(W, H, c.lens, c.sensor_width, c.sensor_height, c.sensor_fit,
                                          r.pixel_aspect_x / r.pixel_aspect_y)


def f_number(scene, cam_ob=None) -> float:
    """The camera's f-stop when depth of field is on, else the project's default (the flare still needs an aperture)."""
    c = (cam_ob or scene.camera).data
    return float(c.dof.aperture_fstop) if c.dof.use_dof else DEFAULT_F_NUMBER


def _visibility(scene, depsgraph, origin, R, max_dist=None):
    """Callable: camera-frame camera->light directions -> 1 where nothing in the scene blocks the ray, else 0."""
    from mathutils import Vector
    o = Vector(origin)

    def blocks(ob):
        ob = getattr(ob, "original", ob)
        return not ob.hide_render and getattr(ob, "visible_camera", True)

    def vis(dirs):
        dw = np.asarray(dirs, np.float64) @ R.T
        out = np.ones(len(dw))
        for i, d in enumerate(dw):
            v, start, left = Vector(d), o.copy(), FAR if max_dist is None else max_dist
            for _ in range(MAX_SKIPS):
                hit, loc, _, _, ob, _ = scene.ray_cast(depsgraph, start, v, distance=left)
                if not hit:
                    break
                if blocks(ob):
                    out[i] = 0.0
                    break
                step = (loc - start).length + 1e-4          # not rendered / invisible to camera: continue behind it
                start, left = start + v * step, left - step
                if left <= 0:
                    break
        return out
    return vis


def _custom_light_nodes(L) -> bool:
    """True when the light's node tree is more than Blender's default (Emission, white, strength 1 -> Light Output)."""
    if not getattr(L, "use_nodes", False) or L.node_tree is None:
        return False
    nodes = L.node_tree.nodes
    if sorted(n.bl_idname for n in nodes) != ["ShaderNodeEmission", "ShaderNodeOutputLight"]:
        return True
    em = next(n for n in nodes if n.bl_idname == "ShaderNodeEmission")
    col, st = em.inputs["Color"], em.inputs["Strength"]
    return col.is_linked or st.is_linked or tuple(col.default_value)[:3] != (1.0, 1.0, 1.0) or st.default_value != 1.0


def _light_color(L):
    tc = tuple(L.temperature_color) if getattr(L, "use_temperature", False) else None
    return S.effective_color(L.energy, tuple(L.color), getattr(L, "exposure", 0.0), tc)


def film_gain(scene) -> float:
    """Linear factor between scene radiance and the rendered pixels (Cycles Film > Exposure, measured linear)."""
    if scene.render.engine == "CYCLES":
        return float(scene.cycles.film_exposure)
    return 1.0


def _lights(depsgraph):
    """[(key, object, light data, world matrix)] of every rendered light instance, in a stable order."""
    out = []
    for inst in depsgraph.object_instances:
        ob = inst.object
        if ob.type == "LIGHT":
            out.append((f"{ob.name}#{len(out)}", ob, ob.data, inst.matrix_world.copy()))
    return out


def flare_sources(scene, depsgraph=None, cam_ob=None, sun_passes=None):
    """-> (CameraModel, [FlareSource], [warning str]). Sources out of frame are kept (they report why they cast nothing).

    sun_passes: {light key: (H, W, 3) disc-radiance pass} from render_with_sun_passes(); suns with a pass take occlusion
    from the renderer, the others (and point / spot lights) from ray casts that treat geometry as opaque."""
    bpy = _bpy()
    depsgraph = depsgraph or bpy.context.evaluated_depsgraph_get()
    cam_ob = cam_ob or scene.camera
    cam = camera_model(scene, cam_ob)
    warnings = []
    c = cam_ob.data
    if abs(c.shift_x) > 1e-6 or abs(c.shift_y) > 1e-6:
        warnings.append(f"camera '{cam_ob.name}' uses lens shift; the flare is centred on the image centre, not the shifted axis")
    if scene.render.engine != "CYCLES":
        warnings.append(f"render engine {scene.render.engine}: light units were measured in Cycles only")
    Mc = cam_ob.matrix_world
    R = _m3(Mc.to_3x3().normalized())            # camera-local axes -> world
    cam_pos = np.array(Mc.translation, np.float64)
    gain = film_gain(scene)
    out = []
    raycast_suns = []
    for key, ob, L, M in _lights(depsgraph):
        name = ob.name
        Mw = _m3(M.to_3x3())
        axis = -Mw[:, 2] / np.linalg.norm(Mw[:, 2])            # lights shine along local -Z
        if L.type == "AREA":
            warnings.append(f"{name}: area lights are not supported yet (extended source); skipped")
            continue
        if _custom_light_nodes(L):
            warnings.append(f"{name}: light node tree ignored; flare uses the light's colour and power")
        col = _light_color(L) * gain
        if L.type == "SUN":
            d_cam = R.T @ axis                                    # travel direction, camera frame
            if sun_passes is not None and key in sun_passes:
                src = S.pass_source(cam, d_cam, sun_passes[key], col, float(L.angle), name=name)
            else:
                src = S.sun_source(cam, d_cam, col, float(L.angle), name=name,
                                   visibility=_visibility(scene, depsgraph, cam_pos, R))
                raycast_suns.append(src)
        else:
            p = np.array(M.translation, np.float64)
            to_cam = cam_pos - p
            dist = float(np.linalg.norm(to_cam))
            I = S.point_intensity(col)
            if L.type == "SPOT":
                if getattr(L, "use_square", False):
                    warnings.append(f"{name}: square spot treated as round")
                I = I * S.spot_factor(float(axis @ (to_cam / max(dist, 1e-12))), float(L.spot_size), float(L.spot_blend))
            radius = float(L.shadow_soft_size)
            src = S.local_source(cam, R.T @ (p - cam_pos), I, radius, name=name, kind=L.type.lower(),
                                 in_plate=bool(ob.visible_camera),
                                 visibility=_visibility(scene, depsgraph, cam_pos, R, max(dist - radius - 1e-3, 0.0)))
        out.append(src)
    if any(0 < s.visible_fraction < 1 or (s.visible_fraction == 0 and s.in_frame_fraction > 0) for s in raycast_suns) or \
            any(s.kind in ("point", "spot") and s.visible_fraction < 1 and s.in_frame_fraction > 0 for s in out):
        warnings.append("occlusion of some lights was found by ray casts, which treat every object as solid: leaves made "
                        "with transparent textures and glass block the light fully" +
                        ("" if scene.render.engine == "CYCLES" else " (in Cycles, suns are measured exactly)"))
    flaring = [s for s in out if s.casts_flare]
    if not out:
        warnings.append("the scene has no sun, point or spot light: there is nothing to cast a flare")
    elif not flaring:
        why = []
        for s in out:
            if s.xy_px is None:
                why.append(f"{s.name} is behind the camera")
            elif s.in_frame_fraction == 0:
                why.append(f"{s.name} is outside the frame")
            elif s.visible_fraction == 0:
                why.append(f"{s.name} is hidden behind geometry")
            else:
                why.append(f"{s.name} is too dim")
        warnings.append("no light can flare: " + "; ".join(why) + ". Point the camera at a light")
    return cam, out, warnings


# ------------------------------------------------------------------ rendering helpers (headless script and add-on)
def render_scene_linear(scene, path):
    """Render the active camera to a float EXR at `path` with the compositor off; -> (H, W, 3) float32 scene-linear,
    row 0 = top."""
    bpy = _bpy()
    r = scene.render
    ims = r.image_settings
    has_media = hasattr(ims, "media_type")          # Blender 5: IMAGE / MULTI_LAYER_IMAGE / VIDEO select the format list
    saved = (r.filepath, r.use_compositing, r.use_sequencer, r.use_file_extension)
    saved_ims = ((ims.media_type,) if has_media else ()) + (ims.file_format, ims.color_depth, ims.color_mode)
    try:
        r.filepath, r.use_compositing, r.use_sequencer, r.use_file_extension = str(path), False, False, False
        if has_media:
            ims.media_type = "IMAGE"
        ims.file_format, ims.color_depth, ims.color_mode = "OPEN_EXR", "32", "RGBA"
        bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        r.filepath, r.use_compositing, r.use_sequencer, r.use_file_extension = saved
        if has_media:
            ims.media_type = saved_ims[0]
        ims.file_format, ims.color_depth, ims.color_mode = saved_ims[-3:]
    return load_linear(path)


def _install_sun_aovs(scene, depsgraph):
    """Add, for every sun lamp, an AOV '<AOV_PREFIX><i>' to the world shader: the sun disc's radiance (limb-darkened,
    integrating to the lamp's irradiance x Film Exposure) for camera rays inside the disc, else 0. The Combined image is not
    changed. Returns (keys by AOV name, restore callable)."""
    bpy = _bpy()
    created_world = scene.world is None
    if created_world:
        w = bpy.data.worlds.new("_flare_world")
        bg = w.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs["Color"].default_value = (0, 0, 0, 1)       # Blender renders black without a world
        scene.world = w
    w = scene.world
    if w.node_tree is None:
        w.use_nodes = True
    nt = w.node_tree
    vl = bpy.context.view_layer
    added_nodes, added_aovs, keys = [], [], {}
    gain = film_gain(scene)

    def n(typ, **kw):
        node = nt.nodes.new(typ)
        for k, v in kw.items():
            setattr(node, k, v)
        added_nodes.append(node)
        return node
    suns = [(k, ob, L, M) for k, ob, L, M in _lights(depsgraph) if L.type == "SUN"]
    for i, (key, ob, L, M) in enumerate(suns):
        s = _m3(M.to_3x3()) @ np.array([0, 0, 1.0])               # the lamp shines along its local -Z: +Z points at the sun
        s /= np.linalg.norm(s)
        rho = max(float(L.angle) / 2, 1e-6)
        omega = 2 * math.pi * (1 - math.cos(rho))
        col = _light_color(L) * gain / omega
        u = S.SUN_LIMB_U
        geo = n("ShaderNodeNewGeometry")
        d = n("ShaderNodeVectorMath", operation="NORMALIZE")
        nt.links.new(geo.outputs["Position"], d.inputs[0])
        cr = n("ShaderNodeVectorMath", operation="CROSS_PRODUCT")
        cr.inputs[1].default_value = tuple(s)
        nt.links.new(d.outputs[0], cr.inputs[0])
        sin_t = n("ShaderNodeVectorMath", operation="LENGTH")     # |d x s| = sin(theta), accurate near 0
        nt.links.new(cr.outputs[0], sin_t.inputs[0])
        dt = n("ShaderNodeVectorMath", operation="DOT_PRODUCT")
        dt.inputs[1].default_value = tuple(s)
        nt.links.new(d.outputs[0], dt.inputs[0])
        q = n("ShaderNodeMath", operation="DIVIDE")
        nt.links.new(sin_t.outputs["Value"], q.inputs[0])
        q.inputs[1].default_value = math.sin(rho)
        inside = n("ShaderNodeMath", operation="LESS_THAN")
        nt.links.new(q.outputs[0], inside.inputs[0])
        inside.inputs[1].default_value = 1.0
        front = n("ShaderNodeMath", operation="GREATER_THAN")
        nt.links.new(dt.outputs["Value"], front.inputs[0])
        front.inputs[1].default_value = 0.0
        q2 = n("ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(q.outputs[0], q2.inputs[0])
        nt.links.new(q.outputs[0], q2.inputs[1])
        one_m = n("ShaderNodeMath", operation="SUBTRACT", use_clamp=True)
        one_m.inputs[0].default_value = 1.0
        nt.links.new(q2.outputs[0], one_m.inputs[1])
        mu = n("ShaderNodeMath", operation="SQRT")
        nt.links.new(one_m.outputs[0], mu.inputs[0])
        limb = n("ShaderNodeMath", operation="MULTIPLY_ADD")     # (1-u+u mu)/(1-u/3): mean 1 over the disc
        nt.links.new(mu.outputs[0], limb.inputs[0])
        limb.inputs[1].default_value = u / (1 - u / 3)
        limb.inputs[2].default_value = (1 - u) / (1 - u / 3)
        lp = n("ShaderNodeLightPath")
        g1 = n("ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(inside.outputs[0], g1.inputs[0])
        nt.links.new(front.outputs[0], g1.inputs[1])
        gate = n("ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(g1.outputs[0], gate.inputs[0])
        nt.links.new(lp.outputs["Is Camera Ray"], gate.inputs[1])
        amp = n("ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(limb.outputs[0], amp.inputs[0])
        nt.links.new(gate.outputs[0], amp.inputs[1])
        rgb = n("ShaderNodeVectorMath", operation="SCALE")
        rgb.inputs[0].default_value = tuple(float(x) for x in col)
        nt.links.new(amp.outputs[0], rgb.inputs["Scale"])
        name = f"{AOV_PREFIX}{i}"
        out = n("ShaderNodeOutputAOV", aov_name=name)
        nt.links.new(rgb.outputs[0], out.inputs["Color"])
        a = vl.aovs.add()
        a.name, a.type = name, "COLOR"
        added_aovs.append(name)
        keys[name] = key

    def restore():
        for node in added_nodes:
            nt.nodes.remove(node)
        for name in added_aovs:
            for j, a in enumerate(vl.aovs):
                if a.name == name:
                    vl.aovs.remove(a)
                    break
        if created_world:
            tmp = scene.world
            scene.world = None
            bpy.data.worlds.remove(tmp)
    return keys, restore


def render_with_sun_passes(scene, path):
    """Render the active camera (compositor off) to a multilayer EXR with one disc-radiance AOV per sun lamp (Cycles).
    -> (plate (H, W, 3) float32 scene-linear, {light key: (H, W, 3) sun pass}). Other engines: plain render, no passes."""
    bpy = _bpy()
    if scene.render.engine != "CYCLES":
        return render_scene_linear(scene, path), None
    from . import exr_io
    keys, restore = _install_sun_aovs(scene, bpy.context.evaluated_depsgraph_get())
    r = scene.render
    ims = r.image_settings
    saved = (r.filepath, r.use_compositing, r.use_sequencer, r.use_file_extension)
    saved_ims = (ims.media_type, ims.file_format, ims.color_depth)
    try:
        r.filepath, r.use_compositing, r.use_sequencer, r.use_file_extension = str(path), False, False, False
        ims.media_type = "MULTI_LAYER_IMAGE"
        ims.file_format, ims.color_depth = "OPEN_EXR_MULTILAYER", "32"
        bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        r.filepath, r.use_compositing, r.use_sequencer, r.use_file_extension = saved
        ims.media_type = saved_ims[0]
        ims.file_format, ims.color_depth = saved_ims[1:]
        restore()
    c = exr_io.read_exr_channels(path)
    layer = bpy.context.view_layer.name
    plate = np.stack([c[f"{layer}.Combined.{k}"] for k in "RGB"], -1)
    passes = {key: np.stack([c[f"{layer}.{name}.{k}"] for k in "RGB"], -1) for name, key in keys.items()}
    return plate, passes


def load_linear(path):
    bpy = _bpy()
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.colorspace_settings.name = "Linear Rec.709"
        W, H = img.size
        a = np.empty(W * H * 4, np.float32)
        img.pixels.foreach_get(a)
    finally:
        bpy.data.images.remove(img)
    return a.reshape(H, W, 4)[::-1, :, :3].copy()


def save_display(linear, path, scene=None, view_transform="AgX", exposure_ev=0.0):
    """Scene-linear (H, W, 3) -> 8-bit PNG through Blender's own view transform (in-process, no external executable)."""
    bpy = _bpy()
    H, W = linear.shape[:2]
    sc = bpy.data.scenes.new("_flare_display")
    try:
        sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = view_transform, "None", exposure_ev
        sc.display_settings.display_device = "sRGB"
        ims = sc.render.image_settings
        if hasattr(ims, "media_type"):
            ims.media_type = "IMAGE"
        ims.file_format, ims.color_mode, ims.color_depth = "PNG", "RGB", "8"
        im = bpy.data.images.new("_flare_display", W, H, float_buffer=True)
        im.colorspace_settings.name = "Linear Rec.709"
        a = np.ones((H, W, 4), np.float32)
        a[..., :3] = np.nan_to_num(linear[::-1])
        im.pixels.foreach_set(a.ravel())
        im.save_render(str(path), scene=sc)
        bpy.data.images.remove(im)
    finally:
        bpy.data.scenes.remove(sc)
    return path
