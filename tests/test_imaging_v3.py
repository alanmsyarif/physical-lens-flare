"""Fast checks for the v3 imaging stack (diffraction_engine + camera_chain). Run: python -m pytest tests/test_imaging_v3.py"""

import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal, special

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import camera_chain as cc  # noqa: E402
from physical_lens_flare import diffraction_engine as de  # noqa: E402

P = 36.0 / 1920  # hero pixel pitch [mm]
N, LAM = 5.6, 550.0


def _small_psf(**kw):
    return de.spectral_psf(1920, P, N, kernel_px=701, fft_size=2048, return_info=True, **kw)


def test_airy_first_null_is_1p22_lambda_N():
    """Circular iris, near-zone map: first radial minimum at 1.22 lambda N (mm); and the pixel-integrated hero-scale
    centre pixel holds the analytic Airy energy of a 18.75 um box."""
    d = 50.0 / N
    inten, delta = de.near_zone(de.default_iris(N, 50.0, 0), d, 50.0, LAM, fft_size=2048, oversample=8.0)
    c = inten.shape[0] // 2
    prof = inten[c, c:c + 80]
    k = next(i for i in range(1, 60) if prof[i] < prof[i - 1] and prof[i] <= prof[i + 1])  # first local minimum
    a, b = sorted((k, k + 1 if prof[k + 1] < prof[k - 1] else k - 1))
    null = (a + (b - a) / (1 + math.sqrt(prof[b] / prof[a]))) * delta  # amplitude is linear through the null
    assert null == pytest.approx(1.22 * LAM * 1e-6 * N, rel=0.01)
    # centre pixel at the hero scale vs direct integration of the analytic Airy pattern over the pixel box
    lam_n = LAM * 1e-6 * N
    g = (np.arange(1500) + 0.5) / 1500 * P - P / 2
    r = np.hypot(g[None, :], g[:, None])
    x = np.maximum(math.pi * r / lam_n, 1e-9)
    # Airy energy density per mm^2: (pi/4)/lam_n^2 * (2 J1(x)/x)^2, box area P^2
    analytic = float(((math.pi / 4) / lam_n ** 2 * (2 * special.j1(x) / x) ** 2).mean() * P * P)
    mono = de.monochromatic_psf(LAM, P, N, r_px=4, n_blades=0, fft_size=2048)
    assert mono[4, 4] == pytest.approx(analytic, rel=0.01)


def test_far_zone_strength_matches_fft():
    """Boundary-derived spike strength = strip energy of the FFT near zone (independent computation), within 6 %."""
    d = 50.0 / N
    sdf = de.default_iris(N)
    inten, delta = de.near_zone(sdf, d, 50.0, LAM, fft_size=2048, oversample=1.6)
    r1, r2, hw = 0.3 * 25 * P, 0.65 * 25 * P, 2 * P
    c = inten.shape[0] // 2
    gx = (np.arange(inten.shape[1]) - c) * delta
    xx, yy = np.meshgrid(gx, gx)
    m = (np.abs(xx) <= hw) & (yy >= r1) & (yy < r2)  # the +y spike (default rotation puts an edge normal on +y)
    strip = inten[m].sum() / (1 / r1 - 1 / r2)
    bp = de.boundary_profile(sdf, 0.8 * d)
    analytic = LAM * 1e-6 * 50.0 * (2 * 0.5 * d * math.tan(math.pi / 9)) / (4 * math.pi ** 2 * bp["area"])
    assert strip == pytest.approx(analytic, rel=0.06)


def test_nine_blades_give_eighteen_spikes():
    psf, info = _small_psf()
    cy = cx = 350
    y, x = np.ogrid[-cy:701 - cy, -cx:701 - cx]
    r, phi = np.hypot(x, y), np.degrees(np.arctan2(y, x)) % 360
    m = (r >= 60) & (r < 330)
    prof = np.bincount(phi[m].astype(int), weights=psf[..., 1][m], minlength=360)
    sm = np.convolve(np.r_[prof[-1:], prof, prof[:1]], np.ones(3) / 3, mode="same")[1:-1]
    peaks = [i for i in range(360) if sm[i] > sm[i - 1] and sm[i] >= sm[(i + 1) % 360] and sm[i] > 3 * np.median(sm)]
    assert len(peaks) == 18
    assert all(abs(((p_ + 0.5) % 20) - 10) < 2.0 for p_ in peaks)  # edge normals at 90 deg + 40 k, spikes both ways: 10 deg + 20 k


def test_kernel_sum_is_one():
    psf, info = _small_psf()
    veil = de.veiling_psf(1920, P, kernel_px=701)
    eps = veil.sum((0, 1), dtype=np.float64)
    assert psf.dtype == np.float32 and psf.shape == (701, 701, 3) and psf.min() >= 0
    assert psf.sum((0, 1), dtype=np.float64) == pytest.approx([1, 1, 1], abs=1e-6)
    assert ((1 - eps) * psf.sum((0, 1), dtype=np.float64) + eps) == pytest.approx([1, 1, 1], abs=1e-6)
    # scatter totals are physical (TIS + dust coverage), blue scatters more than red
    assert 5e-4 < info["eps_roughness_total"][0] < info["eps_roughness_total"][2] < 5e-3


def test_fft_convolution_matches_direct_and_conserves_energy():
    rng = np.random.default_rng(1)
    img = rng.random((40, 60, 3)).astype(np.float32)
    ker = rng.random((79, 119, 3)).astype(np.float32)  # every offset inside the frame
    got = cc.convolve_fft(img, ker)
    for c in range(3):
        ref = signal.convolve2d(img[..., c].astype(float), ker[..., c].astype(float), mode="same")
        assert np.abs(got[..., c] - ref).max() < 1e-4 * ref.max()
    # compact kernel: energy conserved, and nothing wraps around the frame
    k = np.zeros((9, 9, 3), np.float32)
    k[..., :] = (rng.random((9, 9, 1)) / 1.0).astype(np.float32)
    k /= k.sum((0, 1), keepdims=True)
    d = np.zeros((40, 60, 3), np.float32)
    d[20, 30] = 1.0
    assert cc.convolve_fft(d, k).sum((0, 1)) == pytest.approx([1, 1, 1], abs=1e-6)
    d[:] = 0
    d[0, 0] = 1.0
    o = cc.convolve_fft(d, k)
    assert np.abs(o[-5:, :]).max() < 1e-9 and np.abs(o[:, -5:]).max() < 1e-9


def test_chain_energy_with_real_kernels():
    w, h = 640, 360
    psf = de.spectral_psf(w, P, N, height_px=h, fft_size=2048)
    veil = de.veiling_psf(w, P, height_px=h, psf=psf)
    kern = psf * (1 - veil.sum((0, 1), dtype=np.float64)).astype(np.float32) + veil
    assert kern.sum((0, 1), dtype=np.float64) == pytest.approx([1, 1, 1], abs=1e-5)
    img = np.zeros((h, w, 3), np.float32)
    img[h // 2, w // 2] = 1000.0
    out = cc.apply_camera_chain(img, [], psf, veil, N, 100, 1e-6, noise=False, vignette=np.ones((h, w)), sensor_width_mm=w * P)
    inside = kern[h - 1 - h // 2:h - 1 + (h - h // 2), w - 1 - w // 2:w - 1 + (w - w // 2)].sum((0, 1), dtype=np.float64) * 1000
    assert out.sum((0, 1), dtype=np.float64) == pytest.approx(inside, rel=2e-4)
    assert out[h // 2, w // 2, 1] == pytest.approx(1000 * kern[h - 1, w - 1, 1], rel=1e-3)


def test_vgi_in_published_range():
    """ISO 18844 geometry (trap 0.1 W, field 1.41 W) on a kernel that covers the whole field."""
    k = 2 * int(0.5 * de.VGI_FIELD_FRAC * 1920) + 1
    psf = de.spectral_psf(1920, P, N, kernel_px=k, fft_size=2048)
    veil = de.veiling_psf(1920, P, kernel_px=k, psf=psf)
    eps = veil.sum((0, 1), dtype=np.float64)
    total = de.measure_vgi((1 - eps) * psf + veil, 1920)
    assert total == pytest.approx(de.VGI_PCT, rel=0.02)
    assert 0.29 <= total <= 3.0  # Imatest 0.29-0.63 % (modern), 1-3 % older primes
    assert 0.003 < eps[1] < 0.05


def test_sensor_noise_matches_poisson_read_prnu_model():
    s = cc.Sensor()
    v, expo, shape = 0.4, 0.25, (300, 300, 3)
    for iso in (100.0, 800.0):
        out = cc.sensor_capture(np.full(shape, v, np.float32), expo, iso, P, np.random.default_rng(3), s)
        n = (P * 1e3 / s.photosite_um) ** 2
        e_sat = n * s.fwc_e * s.base_iso / iso
        lam = v * expo * e_sat
        var_e = lam + (s.prnu / math.sqrt(n) * lam) ** 2 + n * s.read_noise(iso) ** 2
        assert out.mean() == pytest.approx(v, rel=2e-3)
        for c in range(3):
            assert out[..., c].var() * (expo * e_sat) ** 2 == pytest.approx(var_e, rel=0.04)
    sat = cc.sensor_capture(np.full((8, 8, 3), 100.0, np.float32), expo, 100.0, P, np.random.default_rng(0), s)
    assert sat.max() <= 1 / expo and sat.min() > 0.999 / expo  # full well clips at 1/exposure (read noise only reaches below)


def test_bayer_demosaic_is_exact_on_flat_colour():
    flat = np.full((16, 20, 3), (1.0, 0.5, 0.25), np.float32)
    out = cc.sensor_capture(flat, 1e-3, 100.0, P, np.random.default_rng(0), noise=False, bayer=True)
    assert np.abs(out - flat).max() < 1e-6


def test_ghost_layers_scale_with_source_energy_and_relative_illumination():
    h, w = 24, 32
    psf = np.zeros((2 * h - 1, 2 * w - 1, 3), np.float32)
    psf[h - 1, w - 1] = 1.0
    ghost = np.zeros((h, w, 3), np.float32)
    ghost[5, 7] = 1.0
    src = dict(xy_px=(10, 12), E_src_rgb=(4.0, 2.0, 1.0), ghost_layer=ghost)
    out = cc.apply_camera_chain(np.zeros((h, w, 3), np.float32), [src], psf, None, 5.6, 100, 1e-3, noise=False,
                                vignette=np.full((h, w), 0.5))
    assert out[5, 7] == pytest.approx([2.0, 1.0, 0.5], rel=1e-5)
    assert out.sum() == pytest.approx(3.5, rel=1e-5)


def test_lens_iris_adapter_runs_with_curved_blades():
    from physical_lens_flare import optics_engine as oe
    lens = oe.build_lens_from_json(ROOT / "src/physical_lens_flare/data/us3560079_ex1.json", f_number=N)
    sdf, efl = de.lens_iris(lens, N)
    psf = de.spectral_psf(1920, P, N, efl_mm=efl, iris_sdf=sdf, kernel_px=701, fft_size=2048)
    assert psf.sum((0, 1), dtype=np.float64) == pytest.approx([1, 1, 1], abs=1e-6)


@pytest.mark.skipif(not Path(cc.BLENDER_EXE).exists() and not shutil.which("blender"), reason="Blender not installed")
def test_agx_display_transform(tmp_path):
    from PIL import Image
    ramp = np.tile(np.geomspace(1e-3, 32.0, 64, dtype=np.float32)[None, :, None], (8, 1, 3))
    png = cc.to_display_agx(ramp, tmp_path / "ramp.png")
    a = np.asarray(Image.open(png).convert("L"), float)[4]
    assert a[0] < 10 and a[-1] > 245 and np.all(np.diff(a) >= -1)  # monotone, black to white


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
