"""pipeline.render_flare behaviour that the golden test does not cover: supersampling of coarse frames, wide cameras."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "golden"))
import harness  # noqa: E402
from physical_lens_flare import pipeline as pl  # noqa: E402
from physical_lens_flare import sources as S  # noqa: E402


def _plate(cam):
    y = np.mgrid[:cam.height, :cam.width][0]
    return ((0.4 + 0.4 * y / cam.height)[..., None] * np.array([0.8, 0.95, 1.1])).astype(np.float32)


def test_supersample_factor_grows_as_the_aperture_opens():
    cam = S.CameraModel(320, 180, 50, 36)
    assert [pl.supersample_factor(cam, f) for f in (5.6, 2.8, 1.4)] == [1, 2, 4]


def test_supersampled_flare_matches_direct():
    """A frame valid at k = 1, processed at k = 2 and binned: same image (pixel integration differs slightly)."""
    cam = S.CameraModel(320, 180, 50, 36)
    plate = _plate(cam)
    src = S.sun_source(cam, harness.FRAMES[0][1], harness.SUN_IRR, math.radians(0.53))
    a, info = pl.render_flare(plate, [src], cam, 5.6, quality="preview", noise=False)
    assert info["supersample"] == 1
    b2, _ = pl._render_flare(np.repeat(np.repeat(plate, 2, 0), 2, 1), [pl._scaled_source(src, 2)], pl._scaled_camera(cam, 2),
                             5.6, quality="preview", iso=100.0, seed=0, noise=False, exposure=1 / 16, lens_json=pl.DEFAULT_LENS,
                             products=None)
    b = b2.reshape(180, 2, 320, 2, 3).mean((1, 3))
    assert b.sum() / a.sum() == pytest.approx(1.0, abs=0.003)
    added_a, added_b = (a - plate).sum((0, 1)), (b - plate).sum((0, 1))
    assert added_b == pytest.approx(added_a, rel=0.03)


def test_wide_camera_renders_with_warning():
    cam = S.CameraModel(320, 180, 24, 36)
    src = S.sun_source(cam, -cam.ray_dirs(np.array(250.0), np.array(50.0)), harness.SUN_IRR, math.radians(0.53))
    out, info = pl.render_flare(_plate(cam), [src], cam, 11.0, quality="preview", noise=False)
    assert np.isfinite(out).all() and out.shape == (180, 320, 3)
    assert any("wider than the lens model covers" in w for w in info["warnings"])


def test_vignetting_switch():
    """lens_vignetting=False (artistic): no darkening toward the corners, no coverage warning; default stays physical."""
    cam = S.CameraModel(320, 180, 35, 36)
    flat = np.full((180, 320, 3), 0.5, np.float32)
    on, i_on = pl.render_flare(flat, [], cam, 11.0, quality="preview", noise=False)
    off, i_off = pl.render_flare(flat, [], cam, 11.0, quality="preview", noise=False, lens_vignetting=False)
    centre = lambda a: a[80:100, 150:170].mean()  # noqa: E731
    corner = lambda a: a[:10, :10].mean()  # noqa: E731
    assert corner(on) / centre(on) < 0.4                       # 35 mm: the 50 mm lens's field edge, a dark ring
    assert corner(off) / centre(off) == pytest.approx(1.0, abs=0.03)
    assert i_on["lens_vignetting"] and not i_off["lens_vignetting"]
    assert any("turn lens vignetting off" in w for w in i_on["warnings"])
    assert not any("wider than the lens" in w for w in i_off["warnings"])


def test_proxy_matches_the_full_frame_binned():
    """Live preview on a 2x binned copy: same flare energy and the same picture as the full frame, binned."""
    cam = S.CameraModel(640, 360, 50, 36)
    plate = _plate(cam)
    src = S.sun_source(cam, harness.FRAMES[0][1], harness.SUN_IRR, math.radians(0.53))
    hdr_p, srcs_p, cam_p, k = pl.proxy(plate, [src], cam, max_width=320)
    assert k == 2 and (cam_p.width, cam_p.height) == (320, 180) and srcs_p[0].plate_add is None
    full, _ = pl.render_flare(plate, [src], cam, 5.6, quality="preview", noise=False, exposure=1e-6)
    small, _ = pl.render_flare(hdr_p, srcs_p, cam_p, 5.6, quality="preview", noise=False, exposure=1e-6)
    binned = full.reshape(180, 2, 320, 2, 3).mean((1, 3))
    assert small.sum(dtype=np.float64) == pytest.approx(binned.sum(dtype=np.float64), rel=0.01)
    ys, xs = np.mgrid[:180, :320]
    far = np.hypot(xs - srcs_p[0].xy_px[0], ys - srcs_p[0].xy_px[1]) > 20     # away from the sun's core
    rel = np.abs(small[far] - binned[far]).mean() / binned[far].mean()
    assert rel < 0.05, rel
    assert pl.proxy(plate, [src], cam, max_width=960)[3] == 1                # small frames are used as they are
