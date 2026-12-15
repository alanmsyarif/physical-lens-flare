"""Blender adapter on a real (tiny) Cycles scene. Skipped unless `bpy` imports (pip install bpy==5.3.1, Python 3.13).

Full-size comparison against the hero scene's SunDisc method: research/scene_lights/cycles_validation.py (REPORT there)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")
from mathutils import Vector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from physical_lens_flare import blender_scene as bs  # noqa: E402
from physical_lens_flare import sources  # noqa: E402

W, H = 160, 90
SUN_DIR = Vector((0.0, 1.0, 0.12)).normalized()


def _scene(card=True, film_exposure=1.0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising = "CPU", 16, False
    sc.cycles.film_exposure = film_exposure
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.image_settings.file_format = "PNG"            # the user's own output settings, must be restored
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy, sun.data.angle = 3.0, math.radians(2.0)   # wide disc: resolvable at 160 px
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(SUN_DIR)
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    cam.data.lens = 50.0
    sc.collection.objects.link(cam)
    cam.location = (0, 0, 1.5)
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = SUN_DIR.to_track_quat("-Z", "Y")
    sc.camera = cam
    if card:   # alpha-clipped checker card over the sun: half transparent
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=Vector((0, 0, 1.5)) + 10 * SUN_DIR)
        ob = bpy.context.active_object
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = SUN_DIR.to_track_quat("Z", "Y")
        m = bpy.data.materials.new("leaf")
        nt = m.node_tree
        nt.nodes.clear()
        o, d, t = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeBsdfDiffuse"), nt.nodes.new("ShaderNodeBsdfTransparent")
        ck, tc, mix = nt.nodes.new("ShaderNodeTexChecker"), nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMixShader")
        ck.inputs["Scale"].default_value = 40.0
        nt.links.new(tc.outputs["Object"], ck.inputs["Vector"])
        nt.links.new(ck.outputs["Fac"], mix.inputs[0])
        nt.links.new(t.outputs[0], mix.inputs[1])
        nt.links.new(d.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], o.inputs[0])
        ob.data.materials.append(m)
    return sc


def test_sun_pass_sees_through_alpha_leaves_and_restores_the_scene(tmp_path):
    sc = _scene(card=True)
    plate, passes = bs.render_with_sun_passes(sc, tmp_path / "p.exr")
    assert plate.shape == (H, W, 3) and len(passes) == 1
    assert sc.render.image_settings.file_format == "PNG" and sc.render.use_compositing
    assert not any(a.name.startswith(bs.AOV_PREFIX) for a in sc.view_layers[0].aovs)
    assert sc.world is None                                        # the temporary world is gone again
    cam, srcs, warn = bs.flare_sources(sc, sun_passes=passes)
    sun = srcs[0]
    assert sun.kind == "sun" and sun.plate_add is not None
    assert 0.3 < sun.visible_fraction < 0.7, sun.visible_fraction  # checker card: about half the disc shows
    _, rc, rc_warn = bs.flare_sources(sc)                          # ray casts see the card as solid
    assert rc[0].visible_fraction < 0.05
    assert any("solid" in w for w in rc_warn)
    assert not any("solid" in w for w in warn)


def test_sun_pass_energy_and_film_exposure(tmp_path):
    """Unoccluded: pass energy == analytic E * f_px^2 / cos^3 (x Film Exposure, which Cycles does not apply to AOVs)."""
    for fe in (1.0, 2.0):
        sc = _scene(card=False, film_exposure=fe)
        _, passes = bs.render_with_sun_passes(sc, tmp_path / f"p{fe}.exr")
        cam, srcs, _ = bs.flare_sources(sc, sun_passes=passes)
        s = srcs[0]
        assert s.E_src_rgb == pytest.approx(s.E_src_unoccluded_rgb, rel=0.01)
        assert s.E_src_unoccluded_rgb[0] == pytest.approx(fe * 3.0 * cam.f_px ** 2 / s.d_cam[2] ** 3, rel=1e-9)


def test_warnings_for_hobbyist_mistakes():
    sc = _scene(card=False)
    area = bpy.data.objects.new("Panel", bpy.data.lights.new("Panel", "AREA"))
    sc.collection.objects.link(area)
    sc.camera.rotation_quaternion = (-SUN_DIR).to_track_quat("-Z", "Y")      # turn around: sun behind the camera
    cam, srcs, warn = bs.flare_sources(sc)
    assert any("area lights" in w for w in warn)
    assert any("behind the camera" in w for w in warn)
    sc.camera.data.type = "ORTHO"
    with pytest.raises(ValueError, match="perspective"):
        bs.flare_sources(sc)


def test_flare_blend_end_to_end(tmp_path):
    sc = _scene(card=False)
    blend = tmp_path / "shot.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    import flare_blend
    out, info = flare_blend.main(["flare_blend.py", str(blend), "--out", str(tmp_path / "shot"), "--no-noise"])
    assert out.shape == (H, W, 3) and np.isfinite(out).all()
    for ext in (".exr", ".png", ".json"):
        assert (tmp_path / f"shot{ext}").exists()
    rep = json.loads((tmp_path / "shot.json").read_text())
    s = rep["sources"][0]
    assert s["inserted_in_plate"] and s["paths_kept"] > 0


@pytest.fixture
def addon(tmp_path):
    """The extension's add-on module as Blender would load it, with ./engine pointing at this checkout's package."""
    import importlib
    import shutil
    pkg = tmp_path / "plf_addon"
    shutil.copytree(ROOT / "blender_extension", pkg)
    (pkg / "engine").symlink_to(ROOT / "src" / "physical_lens_flare", target_is_directory=True)
    sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module("plf_addon")
        mod.register()
        yield mod
        mod.unregister()
    finally:
        sys.path.remove(str(tmp_path))
        for k in [k for k in sys.modules if k.startswith("plf_addon")]:
            del sys.modules[k]


def test_addon_presets_custom_switch_and_render(addon):
    sc = _scene(card=False)
    s = sc.camera.data.physical_lens_flare
    assert bpy.ops.physical_lens_flare.add() == {"FINISHED"} and s.enabled
    s.preset = "VINTAGE"
    assert (s.coating, s.front_filter, s.preset) == ("none", "none", "VINTAGE")
    s.preset = "DIRTY"
    assert s.dust == 1000.0 and s.coating == "multi"
    s.veiling_glare = 2.0                                   # hand edit: the look is now Custom, values kept
    assert s.preset == "CUSTOM" and s.dust == 1000.0
    s.preset = "MODERN"
    assert s.intensity == 1.0
    assert bpy.ops.physical_lens_flare.render() == {"FINISHED"}
    img = bpy.data.images[addon.RESULT_IMAGE]
    a = np.empty(W * H * 4, np.float32)
    img.pixels.foreach_get(a)
    assert tuple(img.size) == (W, H) and np.isfinite(a).all() and a.max() > 1.0


def test_addon_live_update_reuses_the_render(addon, monkeypatch):
    """After Render Flare, a control change re-flares the kept plate (no new Cycles render), on the <= 960 px proxy."""
    sc = _scene(card=False)
    s = sc.camera.data.physical_lens_flare
    bpy.ops.physical_lens_flare.add()
    assert bpy.ops.physical_lens_flare.render() == {"FINISHED"}
    renders = []
    import importlib
    addon_bs = importlib.import_module(addon.__name__ + ".engine.blender_scene")   # the add-on's own engine copy
    monkeypatch.setattr(addon_bs, "render_with_sun_passes", lambda *a, **k: renders.append(1))
    s.intensity = 2.5                                    # schedules the live update (timers need Blender's event loop)
    addon._live_tick()                                   # what the timer runs
    info = addon._LAST["info"]
    assert not renders and info["ghost_gain"] == 2.5 and info["quality"] == "draft"
    assert info["live_size"] == (W, H) and info["flare_s"] < 5.0
    sc.frame_set(sc.frame_current + 1)                   # another frame: the plate is stale, nothing happens
    addon._LAST["info"] = None
    addon._live_tick()
    assert addon._LAST["info"] is None
