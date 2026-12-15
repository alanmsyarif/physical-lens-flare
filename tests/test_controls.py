"""The user-facing controls: artistic intensity gains, presets, and the add-on staying in step with the engine."""
import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "golden"))
import harness  # noqa: E402
from physical_lens_flare import camera_chain as cc  # noqa: E402
from physical_lens_flare import pipeline as pl  # noqa: E402
from physical_lens_flare import presets  # noqa: E402
from physical_lens_flare import sources as S  # noqa: E402

CAM = S.CameraModel(320, 180, 50, 36)


def _plate():
    y = np.mgrid[:CAM.height, :CAM.width][0]
    return ((0.4 + 0.4 * y / CAM.height)[..., None] * np.array([0.8, 0.95, 1.1])).astype(np.float32)


@pytest.fixture(scope="module")
def renders():
    src = S.sun_source(CAM, harness.FRAMES[0][1], harness.SUN_IRR, math.radians(0.53))
    P = pl.lens_products(CAM, 5.6)

    def run(**kw):
        return pl.render_flare(_plate(), [src], CAM, 5.6, quality="preview", noise=False, products=P,
                               exposure=1e-6, **kw)[0]          # exposure 1e-6: no clipping, energy is comparable
    return {g: run(ghost_gain=g, glare_gain=1.0) for g in (0.0, 1.0, 2.0)} | {"glare0": run(glare_gain=0.0),
                                                                              "glare3": run(glare_gain=3.0)}


def test_ghost_gain_is_linear_in_the_ghosts(renders):
    g1 = renders[1.0] - renders[0.0]
    g2 = renders[2.0] - renders[0.0]
    assert g1.sum() > 0
    assert g2.sum(dtype=np.float64) == pytest.approx(2 * g1.sum(dtype=np.float64), rel=1e-2)   # float32 next to a 1e6 sun core


def test_glare_gain_moves_energy_but_conserves_it(renders):
    base, none, more = renders[1.0], renders["glare0"], renders["glare3"]
    # the veil's far tail spills past the frame edge, so 'conserved' holds to the share it loses there (<1 %)
    assert none.sum(dtype=np.float64) == pytest.approx(base.sum(dtype=np.float64), rel=1e-2)
    assert more.sum(dtype=np.float64) == pytest.approx(base.sum(dtype=np.float64), rel=1e-2)
    far = (slice(150, 180), slice(0, 60))                      # dim corner far from the sun: only the veil reaches it
    assert none[far].mean() < base[far].mean() < more[far].mean()


def test_unit_gains_are_the_physical_result():
    rng = np.random.default_rng(0)
    img = rng.random((64, 64, 3), np.float32)
    psf = np.zeros((9, 9, 3), np.float32); psf[4, 4] = 1
    veil = np.full((9, 9, 3), 0.01 / 81, np.float32)
    a = cc.apply_camera_chain(img, [], psf, veil, noise=False, sensor_width_mm=6.4)
    b = cc.apply_camera_chain(img, [], psf, veil, noise=False, sensor_width_mm=6.4, ghost_gain=1.0, glare_gain=1.0)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        cc.apply_camera_chain(img, [], psf, veil, noise=False, sensor_width_mm=6.4, glare_gain=200.0)


def test_presets_build_and_match_the_addon():
    tree = ast.parse((ROOT / "blender_extension" / "__init__.py").read_text())
    items = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", None) == "PRESET_ITEMS")
    addon = {e.elts[0].value: e.elts[1].value for e in items.elts}
    assert addon.pop("CUSTOM") == "Custom"
    assert addon == {k: p.label for k, p in presets.PRESETS.items()}
    for p in presets.PRESETS.values():
        spec = p.spec()
        assert spec.coating == p.coating and spec.front_filter == p.front_filter
        assert set(p.controls()) == {"coating", "front_filter", "dust", "veiling_glare"}
