"""Physical Lens Flare: a Blender 5 extension.

Camera properties > Physical Lens Flare. Pick a lens look, press Render Flare. The engine renders the scene with Cycles,
finds every light that can flare (sun, point, spot), and adds the ghosts, glare and diffraction that the real lens
(US 3,560,079, a 50 mm f/1.4 double Gauss) would make. The result opens in an Image Editor as "Physical Lens Flare".

The engine (./engine, the `physical_lens_flare` package) is imported only when a render starts, so the add-on registers
even when its wheels failed to install; the panel then says so.
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty

RESULT_IMAGE = "Physical Lens Flare"

# Kept in step with engine/presets.py (tested): the panel must draw without importing the engine.
PRESET_ITEMS = [
    ("MODERN", "Modern multicoat", "Today's prime as designed: faint ghosts, crisp sunstar", 0),
    ("SEVENTIES", "1970s single coat", "Single-layer MgF2: more and warmer ghosts, visible against a bright sky", 1),
    ("VINTAGE", "Vintage uncoated", "Pre-war uncoated glass: strong ghosts and a milky veil", 2),
    ("CHEAP_FILTER", "Cheap filter", "Modern lens with an uncoated protective filter: an extra ghost mirrored through the centre", 3),
    ("DIRTY", "Dirty front element", "Modern lens, dusty front glass: more glow around bright lights", 4),
    ("CUSTOM", "Custom", "Your own settings in Advanced", 5),
]
COATING_ITEMS = [("multi", "Multicoat", "Modern multicoat, ~0.2-0.3 % reflection per surface"),
                 ("single", "Single coat", "Single-layer MgF2, ~1.3 % per surface (1950s-70s)"),
                 ("none", "Uncoated", "Bare glass, ~4-6 % per surface (pre-1940s)")]
FILTER_ITEMS = [("none", "None", "No filter"),
                ("coated", "Coated filter", "A multicoated protective filter in front of the lens"),
                ("uncoated", "Uncoated filter", "A cheap uncoated protective filter in front of the lens")]
QUALITY_ITEMS = [("preview", "Preview", "Fast ghost tracing, for looking"),
                 ("hero", "Final", "Full-quality ghost tracing, for the final frames")]

_ENGINE_ERROR = None


def _engine():
    """Import the engine on first use; remember why it failed so the panel can say so."""
    global _ENGINE_ERROR
    try:
        from .engine import blender_scene, exr_io, lenses, pipeline, presets
    except Exception as e:                                          # missing / broken wheels
        _ENGINE_ERROR = f"{type(e).__name__}: {e}"
        raise
    _ENGINE_ERROR = None
    return blender_scene, exr_io, lenses, pipeline, presets


def _apply_preset(self, context):
    if self.preset == "CUSTOM":
        return
    from .engine import presets
    p = presets.PRESETS[self.preset]
    self["_applying"] = True
    try:
        for k, v in p.controls().items():
            setattr(self, k, v)
    finally:
        self["_applying"] = False
    _on_change(self, context)


def _to_custom(self, context):
    if not self.get("_applying") and self.preset != "CUSTOM":
        self["preset"] = [i[0] for i in PRESET_ITEMS].index("CUSTOM")
    _on_change(self, context)


# ------------------------------------------------------------------ live update
# Render Flare keeps the scene render (the plate) and its light sources. Changing a flare control afterwards re-flares
# that plate instead of rendering the scene again: intensity, glare, vignetting and noise reuse the traced ghosts too
# (well under a second); a new lens look or f-stop re-traces them. The update waits until the controls rest for
# LIVE_DELAY_S, so dragging a slider does not queue one render per step.
LIVE_DELAY_S = 0.3
_LAST = {}                      # key, hdr, cam, srcs, warnings, info, seconds


def _plate_key(scene, cam_ob):
    r = scene.render
    return (scene.name, cam_ob.name if cam_ob else None, scene.frame_current, r.resolution_x, r.resolution_y,
            r.resolution_percentage)


def _on_change(self, context):
    if getattr(self, "live_update", False) and _LAST.get("key") is not None:
        if bpy.app.timers.is_registered(_live_tick):
            bpy.app.timers.unregister(_live_tick)
        bpy.app.timers.register(_live_tick, first_interval=LIVE_DELAY_S)


def _live_tick():
    context = bpy.context
    scene = context.scene
    cam_ob, s = _camera(context)
    if s is None or not s.enabled or _LAST.get("key") != _plate_key(scene, cam_ob):
        return None                                     # the plate is stale (other frame, camera or size): wait for Render
    try:
        out, info = reflare(context, live=True)
    except Exception as e:                              # a timer must not raise into Blender's event loop
        _LAST["info"] = {"warnings": [f"Live update failed: {e}"]}
        traceback.print_exc()
        return None
    show_image(context, out)
    return None


class PLF_Settings(bpy.types.PropertyGroup):
    enabled: BoolProperty(name="Physical Lens Flare", default=False)
    preset: EnumProperty(name="Lens look", items=PRESET_ITEMS, default="MODERN", update=_apply_preset,
                         description="A real lens configuration. Changing an Advanced setting switches this to Custom")
    intensity: FloatProperty(name="Flare intensity", default=1.0, update=_on_change, min=0.0, soft_max=4.0, max=20.0, step=10,
                             description="Artistic: scales the ghosts and the glare veil. 1 is what the real lens makes")
    quality: EnumProperty(name="Quality", items=QUALITY_ITEMS, default="preview", update=_on_change)
    use_camera_fstop: BoolProperty(name="Use camera f-stop", default=True, update=_on_change,
                                   description="Take the f-stop from Depth of Field (f/5.6 if Depth of Field is off)")
    f_number: FloatProperty(name="f-stop", default=5.6, update=_on_change, min=1.4, max=22.0, step=10, precision=1,
                            description="Aperture. Wide open (f/1.4) darkens the corners; stopped down (f/11+) gives sharp sunstars")
    coating: EnumProperty(name="Coating", items=COATING_ITEMS, default="multi", update=_to_custom)
    front_filter: EnumProperty(name="Filter", items=FILTER_ITEMS, default="none", update=_to_custom)
    dust: FloatProperty(name="Dust", default=300.0, min=0.0, max=1000.0, step=1000, precision=0, update=_to_custom,
                        description="Dirt on the front element (MIL-STD-1246C level; 0 = spotless, 1000 = filthy)")
    veiling_glare: FloatProperty(name="Veiling glare %", default=1.0, min=0.1, max=10.0, soft_min=0.3, soft_max=3.0,
                                 step=10, precision=1, update=_to_custom,
                                 description="Haze of scattered light over the whole frame (ISO 9358 veiling glare index). "
                                             "Real 50 mm primes measure 0.3-3 %")
    lens_vignetting: BoolProperty(name="Lens vignetting", default=True, update=_on_change,
                                  description="Darken the frame edges like the real lens. Turn off for wide cameras or if "
                                              "your render already has vignetting")
    noise: BoolProperty(name="Sensor noise", default=False, update=_on_change, description="Add the sensor's photon and read noise")
    iso: FloatProperty(name="ISO", default=100.0, update=_on_change, min=50.0, max=25600.0, step=10000, precision=0,
                       description="Sensor gain; only changes the image when Sensor noise is on")
    live_update: BoolProperty(name="Live update", default=True,
                              description="After Render Flare, changing a flare setting re-flares the same render at once, "
                                          "as a draft at most 960 px wide (the scene is not rendered again). Render Flare "
                                          "gives the full-size image at the chosen quality")
    output_dir: StringProperty(name="Output", subtype="DIR_PATH", default="//flare/",
                               description="Folder for Render Flare Animation (EXR + PNG per frame)")


def _camera(context):
    cam = context.scene.camera
    if cam is None or cam.type != "CAMERA":
        return None, None
    return cam, cam.data.physical_lens_flare


def _settings_kwargs(s, scene, cam_ob, bs, lenses):
    spec = lenses.LensSpec(coating=s.coating, front_filter=s.front_filter, dust_level=(s.dust or None),
                            vgi_pct=s.veiling_glare)
    fnum = bs.f_number(scene, cam_ob) if s.use_camera_fstop else s.f_number
    return dict(f_number=fnum, quality=s.quality, iso=s.iso, noise=s.noise, lens_json=spec,
                lens_vignetting=s.lens_vignetting, ghost_gain=s.intensity, glare_gain=s.intensity)


def flare_current_frame(context, tmpdir):
    """Render the scene's camera at the current frame, keep the plate for live updates, flare it -> (image, info)."""
    bs, _exr, _lenses, _pipeline, _presets = _engine()
    scene = context.scene
    cam_ob, _s = _camera(context)
    _LAST.clear()
    hdr, passes = bs.render_with_sun_passes(scene, Path(tmpdir) / "plate.exr")
    cam, srcs, warnings = bs.flare_sources(scene, sun_passes=passes, cam_ob=cam_ob)
    _LAST.update(key=_plate_key(scene, cam_ob), hdr=hdr, cam=cam, srcs=srcs, warnings=warnings)
    return reflare(context)


def reflare(context, live=False):
    """Flare the kept plate with the camera's current settings -> (image, info). live: on a <= 960 px wide binned copy
    (pipeline.proxy), so a change to a setting shows in well under a second; Render Flare gives the full size."""
    import dataclasses
    bs, _exr, lenses, pipeline, _presets = _engine()
    scene = context.scene
    cam_ob, s = _camera(context)
    kw = _settings_kwargs(s, scene, cam_ob, bs, lenses)
    fnum = kw.pop("f_number")
    srcs = [dataclasses.replace(x, warnings=list(x.warnings)) for x in _LAST["srcs"]]   # render_flare appends warnings
    hdr, cam = _LAST["hdr"], _LAST["cam"]
    if live:
        if "proxy" not in _LAST:
            _LAST["proxy"] = pipeline.proxy(hdr, srcs, cam)
        hdr, psrcs, cam, k = _LAST["proxy"]
        srcs = [dataclasses.replace(x, warnings=list(x.warnings)) for x in psrcs]
        kw["quality"] = "draft"                        # fewer rays, no edge ringing: research/speed/REPORT.md
    t = time.perf_counter()
    out, info = pipeline.render_flare(hdr, srcs, cam, fnum, seed=scene.frame_current, **kw)
    info["live_size"] = (cam.width, cam.height) if live else None
    info["warnings"] = list(dict.fromkeys(_LAST["warnings"] + info["warnings"]))
    info["flare_s"] = time.perf_counter() - t
    _LAST["info"] = info
    return out, info


def show_image(context, linear):
    H, W = linear.shape[:2]
    import numpy as np
    img = bpy.data.images.get(RESULT_IMAGE)
    if img is None or tuple(img.size) != (W, H):
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(RESULT_IMAGE, W, H, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Linear Rec.709"
    a = np.ones((H, W, 4), np.float32)
    a[..., :3] = linear[::-1]
    img.pixels.foreach_set(a.ravel())
    img.update()
    for win in getattr(context.window_manager, "windows", ()):
        for area in win.screen.areas:
            if area.type == "IMAGE_EDITOR":
                area.tag_redraw()
    screen = getattr(context, "screen", None)
    shown = False
    for area in (screen.areas if screen else ()):
        if area.type == "IMAGE_EDITOR":
            area.spaces.active.image = img
            shown = True
            break
    if not shown and screen is not None:
        try:
            bpy.ops.render.view_show("INVOKE_DEFAULT")
            for win in context.window_manager.windows:
                for area in win.screen.areas:
                    if area.type == "IMAGE_EDITOR":
                        area.spaces.active.image = img
        except RuntimeError:
            pass
    return img


def _report_warnings(op, info):
    for w in info.get("warnings", ()):
        op.report({"WARNING"}, w)


class PLF_OT_add(bpy.types.Operator):
    bl_idname = "physical_lens_flare.add"
    bl_label = "Add Physical Lens Flare"
    bl_description = "Turn on Physical Lens Flare for the scene camera"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        cam_ob, s = _camera(context)
        if s is None:
            self.report({"ERROR"}, "The scene has no camera. Add one and make it the scene camera")
            return {"CANCELLED"}
        s.enabled = True
        if context.scene.render.engine != "CYCLES":
            self.report({"WARNING"}, "Physical Lens Flare is verified with Cycles. Other engines work but the sun's "
                                     "occlusion is approximate")
        return {"FINISHED"}


class PLF_OT_render(bpy.types.Operator):
    bl_idname = "physical_lens_flare.render"
    bl_label = "Render Flare"
    bl_description = "Render the current frame from the scene camera and add the lens flare. Opens in an Image Editor"

    def execute(self, context):
        import tempfile
        cam_ob, s = _camera(context)
        if s is None:
            self.report({"ERROR"}, "The scene has no camera")
            return {"CANCELLED"}
        t0 = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory() as td:
                out, info = flare_current_frame(context, td)
        except ImportError:
            self.report({"ERROR"}, f"The flare engine could not load ({_ENGINE_ERROR}). Reinstall the extension "
                                   "for your platform")
            return {"CANCELLED"}
        except (ValueError, RuntimeError) as e:
            self.report({"ERROR"}, str(e))
            traceback.print_exc()
            return {"CANCELLED"}
        show_image(context, out)
        _report_warnings(self, info)
        self.report({"INFO"}, f"Lens flare done in {time.perf_counter() - t0:.1f} s, image '{RESULT_IMAGE}'")
        return {"FINISHED"}


class PLF_OT_render_animation(bpy.types.Operator):
    bl_idname = "physical_lens_flare.render_animation"
    bl_label = "Render Flare Animation"
    bl_description = ("Render every frame of the scene's frame range with the flare (settings can be keyframed) and "
                      "write EXR + PNG files to the Output folder")

    def execute(self, context):
        import tempfile
        bs, exr_io, *_ = _engine()
        scene = context.scene
        cam_ob, s = _camera(context)
        if s is None:
            self.report({"ERROR"}, "The scene has no camera")
            return {"CANCELLED"}
        out_dir = Path(bpy.path.abspath(s.output_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        frames = range(scene.frame_start, scene.frame_end + 1, scene.frame_step)
        wm = context.window_manager
        wm.progress_begin(0, len(frames))
        keep = scene.frame_current
        seen = set()
        try:
            for i, f in enumerate(frames):
                scene.frame_set(f)
                cam_ob, s = _camera(context)                  # keyframed settings are read at each frame
                with tempfile.TemporaryDirectory() as td:
                    out, info = flare_current_frame(context, td)
                exr_io.write_exr(out_dir / f"flare_{f:04d}.exr", out)
                bs.save_display(out, out_dir / f"flare_{f:04d}.png", scene=scene,
                                view_transform=scene.view_settings.view_transform)
                for w in info["warnings"]:
                    if w not in seen:
                        seen.add(w)
                        self.report({"WARNING"}, f"frame {f}: {w}")
                wm.progress_update(i + 1)
        except ImportError:
            self.report({"ERROR"}, f"The flare engine could not load ({_ENGINE_ERROR})")
            return {"CANCELLED"}
        finally:
            wm.progress_end()
            scene.frame_set(keep)
        self.report({"INFO"}, f"Wrote {len(frames)} frames to {out_dir}")
        return {"FINISHED"}


class PLF_PT_panel(bpy.types.Panel):
    bl_label = "Physical Lens Flare"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return context.camera is not None

    def draw_header(self, context):
        self.layout.prop(context.camera.physical_lens_flare, "enabled", text="")

    def draw(self, context):
        s = context.camera.physical_lens_flare
        lay = self.layout
        lay.use_property_split = True
        lay.use_property_decorate = True               # keyframe dots
        if not s.enabled:
            lay.operator(PLF_OT_add.bl_idname, icon="LIGHT_SUN")
            return
        if context.scene.camera is None or context.scene.camera.data != context.camera:
            lay.label(text="This is not the scene camera: the flare renders the scene camera", icon="INFO")
        if _ENGINE_ERROR:
            lay.label(text="Engine failed to load:", icon="ERROR")
            lay.label(text=_ENGINE_ERROR[:120])
        lay.prop(s, "preset")
        lay.prop(s, "intensity", slider=True)
        lay.prop(s, "quality", expand=True)
        row = lay.row(align=True)
        row.operator(PLF_OT_render.bl_idname, icon="RENDER_STILL")
        row.operator(PLF_OT_render_animation.bl_idname, icon="RENDER_ANIMATION", text="Animation")
        lay.prop(s, "live_update")
        info = _LAST.get("info")
        if info and _LAST.get("key") == _plate_key(context.scene, context.scene.camera):
            if "flare_s" in info:
                size = info.get("live_size")
                what = f"live draft {size[0]}x{size[1]}" if size else "full size"
                lay.label(text=f"Last flare: {info['flare_s']:.2f} s ({what})", icon="TIME")
            for w in info.get("warnings", ())[:4]:
                lay.label(text=w[:110], icon="ERROR")
        lay.prop(s, "output_dir")


class PLF_PT_advanced(bpy.types.Panel):
    bl_label = "Advanced"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "data"
    bl_parent_id = "PLF_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.camera is not None and context.camera.physical_lens_flare.enabled

    def draw(self, context):
        s = context.camera.physical_lens_flare
        lay = self.layout
        lay.use_property_split = True
        lay.prop(s, "use_camera_fstop")
        col = lay.column()
        col.active = not s.use_camera_fstop
        col.prop(s, "f_number")
        lay.prop(s, "coating")
        lay.prop(s, "front_filter")
        lay.prop(s, "dust")
        lay.prop(s, "veiling_glare")
        lay.prop(s, "lens_vignetting")
        lay.prop(s, "noise")
        col = lay.column()
        col.active = s.noise
        col.prop(s, "iso")


CLASSES = (PLF_Settings, PLF_OT_add, PLF_OT_render, PLF_OT_render_animation, PLF_PT_panel, PLF_PT_advanced)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Camera.physical_lens_flare = PointerProperty(type=PLF_Settings)


def unregister():
    del bpy.types.Camera.physical_lens_flare
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
