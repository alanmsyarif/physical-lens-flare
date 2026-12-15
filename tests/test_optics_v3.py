"""Fast checks for the v3 optics stack (optics_engine lens model + ghost_renderer).

Run:  python -m pytest tests/test_optics_v3.py        (about 35 s with a warm numba cache; the first run compiles ~1-2 min)

Covers: EFL/BFL vs the rayoptics numbers stored in the lens JSON, iris convexity, reflectance tables, numba tracer vs the
numpy reference tracer, energy normalisation (primary = 1, ghost vs an independent numpy estimate), path accounting,
on-axis symmetry, theta vs theta + 0.05 deg continuity, ghost shape convexity, helpers, and the Fresnel-ringing model vs a
direct Fresnel propagation of the nonagon.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage
from scipy.integrate import trapezoid
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import ghost_renderer as gr  # noqa: E402
from physical_lens_flare import optics_engine as oe  # noqa: E402

LENS_JSON = oe.DEFAULT_LENS_JSON
W, H = 480, 270                      # test frame (same 36 x 20.25 mm sensor crop as the hero frame)
NWL = 11
ON_AXIS = np.array([0.0, 0.0, 1.0])


@pytest.fixture(scope="module")
def doc():
    return json.loads(LENS_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def lens():
    return oe.build_lens_from_json(LENS_JSON, f_number=5.6)


@pytest.fixture(scope="module")
def lab(lens):
    return {s.label: i for i, s in enumerate(lens.surfaces)}


def _blur(a, size=5):
    return ndimage.uniform_filter(a, size=(size, size, 1))


def _dir_at(lens, x_mm, y_mm, dtheta_deg):
    """Travel direction of the chief ray for picture position (x, y), tilted by dtheta further off-axis."""
    d = oe.source_dir_from_image_xy(lens, x_mm, y_mm)
    th, az = math.acos(d[2]) + math.radians(dtheta_deg), math.atan2(d[1], d[0])
    return np.array([math.sin(th) * math.cos(az), math.sin(th) * math.sin(az), math.cos(th)])


# ----------------------------------------------------------------------------------------------------------------------
# lens model
# ----------------------------------------------------------------------------------------------------------------------

def test_efl_bfl_fnumber_match_rayoptics(lens, doc):
    """Paraxial EFL / BFL of the lens group and the F/# agree with the rayoptics numbers in the JSON within 0.05 %."""
    ref = doc["rayoptics"]["first_order"]["catalogue"]
    assert lens.efl_mm == pytest.approx(ref["efl"], rel=5e-4)
    assert lens.bfl_mm == pytest.approx(ref["bfl"], rel=5e-4)
    assert lens.f_number == pytest.approx(5.6, rel=5e-4)
    wide = oe.build_lens_from_json(LENS_JSON, f_number=1.4)
    assert wide.f_number == pytest.approx(ref["fno_json_stop"], rel=5e-4)
    assert wide.r_stop == pytest.approx(doc["paraxial_numpy"]["stop_radius_f1.4_mm"], rel=1e-3)


def test_sensor_sits_at_paraxial_focus_of_lens_plus_stack(lens):
    assert abs(lens.paraxial_focus_offset_mm()) < 1e-3          # mm; the refocus after the stack glass is applied


def test_lens_json_stack_pairs_and_glasses(lens, doc):
    groups = [s.group for s in lens.surfaces]
    assert groups.count("lens") == 13 and groups.count("stack") == 4 and groups[-1] == "sensor"
    assert lens.sensor_index == 17 and lens.n_refract == 17
    pairs = oe.all_ghost_pairs(lens)
    assert len(pairs) == 136 and len(set(pairs)) == 136
    assert sum(1 for i, _ in pairs if i == lens.sensor_index) == 16
    assert doc["iris"]["blades"] == 9 and lens.iris_blades == 9
    for e in doc["surfaces"]:                                   # every glass (incl. the added ones) has normal dispersion
        n = [float(oe.refractive_index(e["glass_engine_key"], lam)) for lam in (450.0, 550.0, 650.0)]
        assert 1.0 <= n[2] <= n[1] <= n[0] < 1.95
    assert float(oe.refractive_index("N-BK7", 587.5618)) == pytest.approx(1.5168, abs=1e-4)


# ----------------------------------------------------------------------------------------------------------------------
# iris
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kappa", [0.0875, 0.25, 0.5, 1.0])
def test_iris_is_convex_nonagon(kappa):
    r = 3.0
    g = np.linspace(-1.2 * r, 1.2 * r, 481)
    X, Y = np.meshgrid(g, g)
    inside = oe.iris_sdf(X, Y, r, 9, kappa) <= 0.0
    pts = np.c_[X[inside], Y[inside]]
    assert inside.sum() / ConvexHull(pts).volume * (g[1] - g[0]) ** 2 > 0.99        # rasterised solidity
    rng = np.random.default_rng(0)                                                   # midpoint test on the analytic SDF
    idx = rng.integers(0, len(pts), (20000, 2))
    mid = 0.5 * (pts[idx[:, 0]] + pts[idx[:, 1]])
    assert (oe.iris_sdf(mid[:, 0], mid[:, 1], r, 9, kappa) <= 1e-9).all()
    # 9-fold symmetry, linear scale covariance, flat blade on top (rotation pi/2)
    a = np.radians(40.0)
    p = rng.uniform(-1.5 * r, 1.5 * r, (2000, 2))
    rot = np.c_[p[:, 0] * math.cos(a) - p[:, 1] * math.sin(a), p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a)]
    assert np.allclose(oe.iris_sdf(p[:, 0], p[:, 1], r, 9, kappa), oe.iris_sdf(rot[:, 0], rot[:, 1], r, 9, kappa), atol=1e-9)
    assert np.allclose(oe.iris_sdf(2.5 * p[:, 0], 2.5 * p[:, 1], 2.5 * r, 9, kappa),
                       2.5 * oe.iris_sdf(p[:, 0], p[:, 1], r, 9, kappa), atol=1e-9)
    assert abs(float(oe.iris_sdf(np.array(0.0), np.array(r), r, 9, kappa))) < 1e-9          # apothem point on the top blade
    al = math.pi / 9.0
    big_r = 1.0 / kappa
    rho = r * (-(big_r - 1.0) * math.cos(al) + math.sqrt((big_r - 1.0) ** 2 * math.cos(al) ** 2 + 2.0 * big_r - 1.0))
    vx, vy = rho * math.cos(math.pi / 2 + al), rho * math.sin(math.pi / 2 + al)             # first vertex
    assert abs(float(oe.iris_sdf(np.array(vx), np.array(vy), r, 9, kappa))) < 1e-9


def test_iris_blade_radius_is_physical_and_fixed(lens):
    """Blade-edge radius is the fixed 12.29 mm blade, so the opening gets straighter (not just smaller) when stopped down."""
    for f in (1.4, 2.8, 5.6, 11.0, 16.0):
        c = lens.copy()
        c.set_f_number(f)
        assert c.iris_blade_radius_mm == pytest.approx(12.29)
        assert c.r_stop == pytest.approx(12.29 * 1.4 / f, rel=1e-3)
        assert c.iris_curvature == pytest.approx(c.r_stop / 12.29)
    assert lens.iris_curvature == pytest.approx(0.25, rel=2e-3)


# ----------------------------------------------------------------------------------------------------------------------
# coatings / reflectance tables
# ----------------------------------------------------------------------------------------------------------------------

def test_tmm_sanity_and_coating_spec(lens, doc):
    n = float(oe.refractive_index("N-BK7", 550.0))
    assert oe.tmm_reflectance(1.0, n, 1.0, 550.0, oe.make_uncoated())[2] == pytest.approx(((n - 1) / (n + 1)) ** 2, rel=1e-6)
    wl = np.linspace(420.0, 680.0, 53)
    pack = gr.build_pack(lens, wl)
    checked = 0
    for k, (s, e) in enumerate(zip(lens.surfaces, doc["surfaces"])):
        if s.kind != "optical" or not s.coating.layers or s.group != "lens":
            continue
        r0 = [oe.tmm_reflectance(min(pack["nb"][i, k], pack["na"][i, k]), max(pack["nb"][i, k], pack["na"][i, k]), 1.0,
                                 float(lam), s.coating)[2] for i, lam in enumerate(wl)]
        rec = doc["coatings"][e["coating"]]["r_mean_0deg_pct"]
        assert 100.0 * np.mean(r0) == pytest.approx(rec, abs=0.02), (s.label, 100.0 * np.mean(r0), rec)   # JSON numbers are real
        assert 100.0 * np.mean(r0) <= 0.30 + 0.01                                  # designed multicoat spec
        checked += 1
    assert checked == 10                                                           # 10 air-glass lens surfaces; cemented ones uncoated
    ir = lens.surfaces[[s.label for s in lens.surfaces].index("S13_IRCUT_front")]
    r = lambda lam: float(oe.tmm_reflectance(1.0, float(oe.refractive_index(ir.glass, lam)), 1.0, lam, ir.coating)[2])  # noqa: E731
    assert r(550.0) < 0.03 and r(700.0) > 0.5                                    # short-wave-pass IR-cut: passes green, blocks 700 nm


def test_reflectance_table_matches_direct_tmm(lens):
    """513-node tables (cosine in the lower-index medium) vs the direct TMM: coated surfaces < 3e-4 (31-layer IR-cut worst); the sqrt-like
    rise of an uncoated cemented interface towards its critical angle is the worst case (< 3e-3 absolute)."""
    wl = np.array([420.0, 550.0, 680.0])
    pack = gr.build_pack(lens, wl)
    c = np.random.default_rng(0).uniform(0.0, 1.0, 400)
    worst_coated, worst = 0.0, 0.0
    for k, s in enumerate(lens.surfaces):
        if s.kind != "optical":
            continue
        for i, lam in enumerate(wl):
            n1, n2 = pack["nb"][i, k], pack["na"][i, k]
            if abs(n1 - n2) < 1e-12:
                continue
            direct = oe.tmm_reflectance(min(n1, n2), max(n1, n2), c, float(lam), s.coating)[2]
            tab = np.interp(c, np.linspace(0.0, 1.0, gr.N_C), pack["rtab"][pack["tab_id"][k], i])
            err = float(np.abs(tab - direct).max())
            worst = max(worst, err)
            if s.coating.layers:
                worst_coated = max(worst_coated, err)
    assert worst_coated < 3e-4 and worst < 3e-3
    assert np.all(pack["rtab"][pack["tab_id"][lens.sensor_index]] == 0.05)       # sensor: constant specular reflectance


# ----------------------------------------------------------------------------------------------------------------------
# tracer
# ----------------------------------------------------------------------------------------------------------------------

def test_numba_tracer_matches_numpy_reference(lens, lab):
    """Same surviving rays, same hit points (1e-9 mm), same weights (513-node table vs direct TMM, 0.8 %) on primary and ghosts."""
    d = oe.source_dir_from_image_xy(lens, 8.0, 3.0)
    th, psi = math.acos(d[2]), math.atan2(d[1], d[0])
    x0 = float(oe._chief_table(lens, 550.0)["x0_of_theta"](th))
    s, rng = lens.sensor_index, np.random.default_rng(5)
    half = 1.25 * lens.r_stop * lens.ep_mag + 0.5
    xi = x0 * math.cos(psi) + rng.uniform(-half, half, 10000)
    eta = x0 * math.sin(psi) + rng.uniform(-half, half, 10000)
    paths = [None, (s, lab["S13_IRCUT_front"]), (lab["S12_G7_rear"], lab["S03_G2_front"]),
             (lab["S11_G7_front"], lab["S06_G4_front"]), (s, lab["S02_G1_rear"])]
    for lam in (450.0, 650.0):
        ctx = gr._Ctx(lens, d, np.array([lam]), lens.stop_radius_for(5.6))
        for pair in paths:
            seq = gr.make_seq(lens, *(pair if pair else (None, None)))
            res = gr._scout_rays(ctx, seq, xi, eta, 0)
            px, py, pz, dx, dy, dz = oe.make_collimated_rays(lens, xi.copy(), eta.copy(), math.degrees(th), math.degrees(psi))
            if pair is None:
                X, Y, Wt, V = oe.trace_primary(lens, px, py, pz, dx, dy, dz, lam)
                idx = np.where(V & (Wt > 0))[0]
                xs, ys, ws = X[idx], Y[idx], Wt[idx]
            else:
                xs, ys, ws, idx = oe.trace_ghost_pair_compact(lens, *pair, px, py, pz, dx, dy, dz, lam,
                                                              return_survivor_indices=True)
                o = np.argsort(idx)
                xs, ys, ws, idx = xs[o], ys[o], ws[o], idx[o]
            nb = np.where(res["alive"] & (res["w"] > 0))[0]
            assert np.array_equal(idx, nb), (pair, lam)
            assert len(idx) > 100
            assert np.abs(xs - res["xs"][nb]).max() < 1e-9 and np.abs(ys - res["ys"][nb]).max() < 1e-9
            assert np.abs(ws / res["w"][nb] - 1.0).max() < 8e-3


# ----------------------------------------------------------------------------------------------------------------------
# energy normalisation
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("xy", [(0.0, 0.0), (8.0, 3.0), (17.0, 9.0)])
def test_primary_layer_energy_is_one(lens, xy):
    d = oe.source_dir_from_image_xy(lens, *xy)
    lay, _ = gr.render_primary_layer(lens, d, W, H, 5.6, n_wavelengths=NWL, rays=1e6, seed=2)
    assert lay.dtype == np.float32 and lay.shape == (H, W, 3)
    assert np.allclose(lay.sum(axis=(0, 1)), 1.0, atol=5e-3)
    # the primary lands where primary_image_xy says (picture mm -> pixel)
    px = (xy[0] + 18.0) / 36.0 * W - 0.5
    py = (10.125 - xy[1]) / 20.25 * H - 0.5
    g = lay.sum(axis=2)
    yy, xx = np.mgrid[:H, :W]
    assert abs((g * xx).sum() / g.sum() - px) < 0.5 and abs((g * yy).sum() / g.sum() - py) < 0.5


def test_ghost_energy_matches_independent_numpy_estimate(lens, lab):
    """Ghost energy relative to the primary (same wavelength) from the numba renderer vs the numpy reference tracer."""
    lam, pair = 550.0, (lens.sensor_index, lab["S13_IRCUT_front"])
    lay, info = gr.render_paths(lens, ON_AXIS, W, H, 5.6, [pair], quality="preview", rays_per_pair=3e5, seed=4,
                                wavelengths_nm=[lam])
    assert info["paths"][0]["status"] == "kept"
    half = 1.25 * lens.r_stop * lens.ep_mag + 0.5
    rng = np.random.default_rng(11)

    def energy(path, n):
        xi, eta = rng.uniform(-half, half, n), rng.uniform(-half, half, n)
        px, py, pz, dx, dy, dz = oe.make_collimated_rays(lens, xi, eta, 0.0, 0.0)
        if path is None:
            _, _, w, v = oe.trace_primary(lens, px, py, pz, dx, dy, dz, lam)
            return w[v].sum() * (2 * half) ** 2 / n
        return oe.trace_ghost_pair_compact(lens, *path, px, py, pz, dx, dy, dz, lam)[2].sum() * (2 * half) ** 2 / n
    ref = energy(pair, 60000) / energy(None, 30000)
    got = lay.sum(axis=(0, 1))
    assert np.allclose(got, got[0], rtol=1e-3)                         # one wavelength: all channels equal
    assert float(got[0]) == pytest.approx(ref, rel=0.04)
    assert 1e-5 < ref < 5e-3                                           # a sensor/filter ghost is a few 1e-4 of the source


# ----------------------------------------------------------------------------------------------------------------------
# full-frame accounting, symmetry, continuity, shapes
# ----------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def on_axis_full(lens):
    return gr.render_ghost_layer(lens, ON_AXIS, W, H, 5.6, n_wavelengths=NWL, quality="preview", seed=1,
                                 return_info=True)


def test_all_paths_are_accounted_for_and_skips_are_reported(on_axis_full):
    lay, info = on_axis_full
    assert info["n_paths"] == 136
    assert info["n_kept"] + info["n_skipped"] + info["n_dead"] == 136
    assert info["n_kept"] > 30
    for p in info["paths"]:
        if p["status"] == "skipped":
            assert p.get("reason") == "off frame" or p["peak_irradiance"] < 1e-9
        if p["status"] == "kept":
            assert p["energy_rel"] > 0 and p["peak_irradiance"] >= 1e-9
    assert lay.dtype == np.float32 and lay.shape == (H, W, 3)
    assert np.isfinite(lay).all() and lay.min() > -0.01 * lay.max()      # only tiny out-of-gamut negatives
    tot = lay.sum(axis=(0, 1))
    assert (tot > 1e-5).all() and (tot < 2e-2).all()                   # ghosts total a fraction of a percent of the source
    assert max(p["energy_rel"] for p in info["paths"] if p["status"] == "kept") < 1e-2
    assert info["skipped_energy_rel"] < 0.2 * float(tot @ oe.REC709_LUMA)     # skipped = faint veil (measured ~7 %)


def test_on_axis_layer_is_mirror_symmetric(on_axis_full, lens, lab):
    lay, _ = on_axis_full
    a, b = _blur(lay), _blur(lay[:, ::-1])
    assert np.abs(a - b).sum() / np.abs(a).sum() < 0.12                # quasi-MC noise only (preview rays)
    s = lens.sensor_index
    pairs = [(s, lab["S13_IRCUT_front"]), (s, lab["S02_G1_rear"]), (s, lab["S11_G7_front"]), (lab["S12_G7_rear"], lab["S03_G2_front"])]
    sub, _ = gr.render_paths(lens, ON_AXIS, W, H, 5.6, pairs, n_wavelengths=NWL, quality="preview", rays_per_pair=4e5, seed=2)
    g = sub.sum(axis=2)
    cx = (g * np.arange(W)[None, :]).sum() / g.sum()
    assert abs(cx - 0.5 * (W - 1)) < 0.4                               # centroid on the optical axis column


def test_theta_vs_theta_plus_0p05_degrees_is_continuous(lens, lab):
    s = lens.sensor_index
    pairs = [(s, lab["S13_IRCUT_front"]), (s, lab["S02_G1_rear"]), (s, lab["S11_G7_front"]), (lab["S12_G7_rear"], lab["S03_G2_front"]),
             (s, lab["S12_G7_rear"])]
    out = {}
    for dth in (0.0, 0.05, 1.0):
        out[dth] = gr.render_paths(lens, _dir_at(lens, 8.0, 3.0, dth), W, H, 5.6, pairs, n_wavelengths=NWL, quality="preview",
                                   seed=3)
    img0 = _blur(out[0.0][0])
    d_small = np.abs(_blur(out[0.05][0]) - img0).sum() / np.abs(img0).sum()
    d_big = np.abs(_blur(out[1.0][0]) - img0).sum() / np.abs(img0).sum()
    assert d_small < 0.3 and d_small < 0.25 * d_big, (d_small, d_big)
    for k in range(len(pairs)):
        e = [out[t][1]["paths"][k]["energy_rel"] for t in (0.0, 0.05, 1.0)]
        assert abs(e[1] / e[0] - 1.0) < 0.25 * abs(e[2] / e[0] - 1.0) + 0.01, (pairs[k], e)


def _solidity(img, frac=0.3):
    g = img.sum(axis=2)
    plateau = np.median(g[g > 0.25 * g.max()])
    m = g > frac * plateau
    lbl, n = ndimage.label(m)
    if n > 1:
        m = lbl == 1 + int(np.argmax(ndimage.sum(m, lbl, range(1, n + 1))))
    m = ndimage.binary_fill_holes(m)
    yy, xx = np.nonzero(m)
    return m.sum() / ConvexHull(np.c_[xx, yy]).volume


@pytest.mark.parametrize("label", ["S02_G1_rear", "S03_G2_front", "S09_G6_front", "S12_G7_rear"])
def test_ghost_shapes_are_convex_rounded_nonagons(lens, lab, label):
    im, info = gr.render_paths(lens, ON_AXIS, W, H, 5.6, [(lens.sensor_index, lab[label])], n_wavelengths=NWL,
                               quality="preview", rays_per_pair=3e5, seed=1)
    assert info["paths"][0]["status"] == "kept"
    assert _solidity(im) > 0.97


# ----------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------

def test_image_position_helpers_round_trip(lens):
    assert np.allclose(oe.source_dir_from_image_xy(lens, 0.0, 0.0), [0, 0, 1], atol=1e-12)
    for xy in [(8.0, 3.0), (-12.0, 5.5), (17.9, 10.0), (3.0, -9.0), (-17.0, -9.5)]:
        d = oe.source_dir_from_image_xy(lens, *xy)
        assert np.linalg.norm(d) == pytest.approx(1.0, abs=1e-12) and d[2] > 0
        assert np.allclose(oe.primary_image_xy(lens, d), xy, atol=1e-5)        # mm
        assert d[0] * xy[0] <= 0 and d[1] * xy[1] <= 0                          # the lens inverts: travel opposite the picture offset
    h = math.hypot(*oe.primary_image_xy(lens, [math.sin(math.radians(12)), 0.0, math.cos(math.radians(12))]))
    assert h == pytest.approx(lens.efl_mm * math.tan(math.radians(12)), rel=0.02)   # real chief ray: f tan(theta) + small distortion
    with pytest.raises(ValueError):
        oe.source_dir_from_image_xy(lens, 40.0, 0.0)


def test_relative_illumination_map(lens):
    ri = oe.relative_illumination(lens, W, H, 5.6, n_nodes=(17, 9), rays_per_node=2048)
    assert ri.shape == (H, W) and ri.dtype == np.float32
    assert ri[H // 2, W // 2] == pytest.approx(1.0, abs=0.01) and ri.max() < 1.01
    row = ri[H // 2]
    assert np.all(np.diff(row[W // 2:]) < 0.01) and np.all(np.diff(row[:W // 2]) > -0.01)       # falls off to the edges
    assert np.allclose(row, row[::-1], atol=0.03)
    assert 0.6 < ri[0, 0] < 0.95 and ri[0, 0] < ri[H // 2, 0] < ri[H // 2, W // 2]


def test_lateral_color_map(lens):
    lc = oe.lateral_color_map(lens)
    s = lc["rgb_scale"]
    assert s.shape == (3, 64) and np.isfinite(s).all()
    assert np.allclose(s, 1.0, atol=5e-3)                              # a corrected 50 mm: lateral colour well below 0.5 %
    assert abs(s[0, -1] - s[2, -1]) > 5e-5                             # ... but not zero
    assert np.allclose(s[:, 0], 1.0, atol=2e-3)


# ----------------------------------------------------------------------------------------------------------------------
# Fresnel ringing
# ----------------------------------------------------------------------------------------------------------------------

def test_fresnel_edge_profile_properties():
    v = np.array([-60.0, -3.0, 0.0, 1.2, 60.0])
    f = gr.fresnel_edge_profile(v)
    assert f[2] == pytest.approx(0.25, abs=1e-12)                      # I/I0 = 1/4 on the geometric edge
    assert f[4] == pytest.approx(1.0, abs=1e-2) and f[0] < 1e-3          # ripple ~ 1/(pi v) decays slowly
    assert f[3] == pytest.approx(1.370, abs=2e-3)                      # first bright fringe (overshoot ~ 37 %)
    # energy conservation: the profile integrates to the same energy as the geometric step (tail error ~ 1/(pi^2 L))
    vn, vp = np.linspace(-400.0, 0.0, 200001), np.linspace(0.0, 400.0, 200001)
    assert abs(trapezoid(gr.fresnel_edge_profile(vn), vn) + trapezoid(gr.fresnel_edge_profile(vp) - 1.0, vp)) < 1e-3


def _load_validation():
    path = ROOT / "research" / "optics_v3" / "validate_ringing.py"
    if not path.exists():
        pytest.skip("research/optics_v3/validate_ringing.py not present")
    spec = importlib.util.spec_from_file_location("validate_ringing", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ringing_matches_direct_fresnel_propagation():
    """Nonagon (apothem 0.5 mm, 19 Fresnel units) 2.5 mm in front of the sensor: the ray renderer with the ringing model
    vs a direct FFT Fresnel/Collins propagation of the same aperture, both tent-filtered at the pixel pitch."""
    vr = _load_validation()
    res, _ = vr.run("free", 0.5, 220, 2e7, [550.0], dq=1e-3, pitch_factor=9, n=2048, z_mm=2.5)
    ring, geo = res["ringing"], res["geometric"]
    lam, z = 550e-6, 2.5
    assert res["fringe_scale_stop_mm"] == pytest.approx(math.sqrt(lam * z / 2.0), rel=0.01)    # derived scale = analytic
    assert ring["edge_zone"]["rms"] < 0.03                              # measured 0.013 (plateau-normalised intensity)
    assert ring["edge_zone"]["rms"] < 0.2 * geo["edge_zone"]["rms"]    # >= 5x better than the hard-edged ghost
    assert ring["lit_area"]["rms"] < 0.04 and ring["edge_zone"]["max"] < 0.25
    assert res["image_sum_G"]["ringing"] == pytest.approx(1.0, abs=0.01)               # energy kept (leak margin 4 units)
