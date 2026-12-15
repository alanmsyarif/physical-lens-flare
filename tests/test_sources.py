"""Scene-independent source model (src/physical_lens_flare/sources.py) and its Blender light units.

Unit values are checked against the Cycles measurements in research/scene_lights/measure_light_units.json (Blender 5.3)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import pipeline, sources  # noqa: E402

MEAS = json.loads((ROOT / "research/scene_lights/measure_light_units.json").read_text())
CAM = sources.CameraModel(1920, 1080, 50.0, 36.0)


def _dir_to(xy, cam=CAM):
    """d_cam of a distant light imaged at continuous image point xy."""
    return -cam.ray_dirs(np.array(xy[0]), np.array(xy[1]))


def test_blender_sensor_fit():
    assert sources.CameraModel.from_blender_fit(1920, 1080, 50, 36).sensor_width_mm == 36
    assert sources.CameraModel.from_blender_fit(1080, 1920, 50, 36).sensor_width_mm == pytest.approx(36 * 1080 / 1920)
    assert sources.CameraModel.from_blender_fit(1080, 1920, 50, 36, sensor_fit="HORIZONTAL").sensor_width_mm == 36
    assert sources.CameraModel.from_blender_fit(1920, 1080, 50, 36, 24, "VERTICAL").sensor_width_mm == pytest.approx(24 * 1920 / 1080)


def test_projection_round_trip():
    for xy in ((960, 540), (100.25, 33.5), (1900, 1000)):
        assert CAM.project(_dir_to(xy)) == pytest.approx(xy, abs=1e-9)
    assert CAM.project(np.array([0, 0, -1.0])) is None      # light behind the camera


def test_cycles_light_units_used_by_the_model():
    """Measured: sun strength S -> irradiance S; point/spot power P -> intensity P / 4 pi; light exposure doubles per stop
    and the temperature colour multiplies."""
    assert MEAS["B_sun_S1_inc0_E_over_cos"] == pytest.approx(1.0, rel=1e-4)
    assert MEAS["B_sun_S1_inc60_E_over_cos"] == pytest.approx(1.0, rel=1e-4)
    for k in ("D_point_P1000_r0.0_soft0_I_per_W", "E_spot_P1000_I_per_W_on_axis"):
        assert MEAS[k] == pytest.approx(float(sources.point_intensity([1.0])[0]), rel=5e-4)
    assert MEAS["H_sun_exp1_3000K_E_rgb"] == pytest.approx(MEAS["H_expected_2x_temperature_color"], rel=1e-4)
    c = sources.effective_color(1.0, (1, 1, 1), 1.0, MEAS["H_expected_2x_temperature_color"])
    assert c == pytest.approx(2 * np.array(MEAS["H_expected_2x_temperature_color"]), rel=1e-12)
    assert MEAS["C_sun_visible_to_camera_max"] == 0.0                 # why the engine must insert the sun disc


def test_spot_cone_matches_cycles_profile():
    """Measured spot (60 deg, blend 0.5) intensity profile vs spot_factor, averaged over the measured pixel footprint."""
    prof = np.array(MEAS["J_spot60_blend0.5_I_per_W_vs_deg"])
    i0 = float(sources.point_intensity([1.0])[0])
    px = 4.0 / 64                                                       # ortho_scale / resolution of the measurement
    for deg, meas in prof:
        x = math.tan(math.radians(deg))
        xs = x + (np.arange(32) + 0.5) / 32 * px - px / 2
        # irradiance-weighted mean over the pixel, normalised the way the measurement was
        th = np.arctan(xs)
        e = np.array([sources.spot_factor(math.cos(t), math.radians(60), 0.5) for t in th]) * np.cos(th) ** 3
        pred = i0 * e.mean() / math.cos(math.radians(deg)) ** 3
        assert meas == pytest.approx(pred, abs=0.03 * i0), deg


def test_disc_energy_matches_analytic():
    for xy in ((960, 540), (1500, 200)):
        d = _dir_to(xy)
        s = sources.sun_source(CAM, d, [1.0, 2.0, 3.0], math.radians(0.53))
        assert s.E_src_rgb == pytest.approx(s.E_src_unoccluded_rgb, rel=2e-3)
        assert s.in_frame_fraction == 1.0 and s.visible_fraction == 1.0
        y0, x0, p = s.plate_add
        assert p.sum((0, 1)) == pytest.approx(s.E_src_rgb, rel=1e-5)
        cy, cx = np.unravel_index(p[..., 0].argmax(), p.shape[:2])
        assert abs(x0 + cx + 0.5 - xy[0]) <= 1 and abs(y0 + cy + 0.5 - xy[1]) <= 1


def test_occlusion_and_frame_edge():
    d = _dir_to((800, 300))
    cx = -d[0]                                                          # camera->sun x component: occlude the right half
    half = sources.sun_source(CAM, d, [1, 1, 1], math.radians(0.53), visibility=lambda dirs: (dirs[:, 0] < cx).astype(float))
    full = sources.sun_source(CAM, d, [1, 1, 1], math.radians(0.53))
    assert half.visible_fraction == pytest.approx(0.5, abs=0.01)
    assert half.E_src_rgb[0] / full.E_src_rgb[0] == pytest.approx(0.5, abs=0.02)
    edge = sources.sun_source(CAM, _dir_to((0.0, 300)), [1, 1, 1], math.radians(0.53))
    assert edge.in_frame_fraction == pytest.approx(0.5, abs=0.01)
    assert edge.E_src_rgb[0] / edge.E_src_unoccluded_rgb[0] == pytest.approx(0.5, abs=0.02)   # own disc: cos^3 differs
    gone = sources.sun_source(CAM, d, [1, 1, 1], math.radians(0.53), visibility=lambda dirs: np.zeros(len(dirs)))
    assert not gone.casts_flare and gone.E_src_rgb.max() == 0


def test_point_light_energy_and_visibility_flag():
    """Point light 1000 W at 5 m straight ahead: image energy I / d^2 * f_px^2 (Cycles: ratio 0.9999 for a visible sphere)."""
    I = sources.point_intensity([1000.0] * 3)
    s = sources.local_source(CAM, [0, 0, -5.0], I, 0.0)
    assert s.E_src_rgb == pytest.approx(I / 25 * CAM.f_px ** 2, rel=1e-9)
    assert s.plate_add is not None and s.plate_add[2].sum((0, 1)) == pytest.approx(s.E_src_rgb, rel=1e-6)
    shown = sources.local_source(CAM, [0, 0, -5.0], I, 0.1, in_plate=True)
    assert shown.plate_add is None and shown.E_src_rgb == pytest.approx(I / 25 * CAM.f_px ** 2, rel=5e-3)
    behind = sources.local_source(CAM, [0, 0, 5.0], I, 0.0)
    assert not behind.casts_flare


def test_coverage_warning_for_wide_cameras():
    assert pipeline.coverage_warning(CAM) is None
    assert pipeline.coverage_warning(sources.CameraModel(1920, 1080, 24.0, 36.0)) is not None
    assert pipeline.virtual_sensor(sources.CameraModel(1920, 1080, 100.0, 36.0)) == pytest.approx((18.0, 10.125))
