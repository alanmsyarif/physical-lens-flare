"""Golden regression: the full flare pipeline on synthetic plates must match the pre-refactor output (tests/golden/).

Tolerances: the golden images are stored as float16 (quantisation <= 4.9e-4 relative), so the per-pixel check allows 1e-3;
the per-channel image sums and sums of squares were stored in float64 from the float32 output and must agree to 1e-5
(float32 round-off of reordered FFT / accumulation on another machine, not physics). FLIP (HDR) is reported; its floor
from the float16 storage alone is ~8e-4.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "golden"))
import harness  # noqa: E402

MAX_REL_PX, MOMENT_REL, FLIP_MEAN = 1e-3, 1e-5, 2e-3


@pytest.fixture(scope="module")
def results():
    return harness.run_render_cinematic()


@pytest.fixture(scope="module")
def gold():
    return harness.load_golden()


def _check(res, gold):
    report = harness.compare(res, gold)
    for k, r in report.items():
        assert r["max_rel_px"] <= MAX_REL_PX, (k, r)
        assert r["sum_rel"] <= MOMENT_REL, (k, r)
        assert r["sq_rel"] <= MOMENT_REL, (k, r)
        if r.get("flip_mean") is not None:
            assert r["flip_mean"] <= FLIP_MEAN, (k, r)


def test_render_cinematic_matches_golden(results, gold):
    assert set(results) == set(gold)
    _check(results, gold)


def test_lamp_path_matches_sundisc_golden(gold):
    """Sun given as a lamp + occlusion callback (disc inserted by the engine) == sun rendered into the plate."""
    res = harness.run_lamp_path()
    assert set(res) == set(gold)
    report = harness.compare(res, gold)
    for k, r in report.items():
        assert r["max_rel_px"] <= MAX_REL_PX, (k, r)
        assert r["sum_rel"] <= MOMENT_REL, (k, r)
        assert r["sq_rel"] <= MOMENT_REL, (k, r)
