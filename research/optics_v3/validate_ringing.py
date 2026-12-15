#!/usr/bin/env python3
"""Validate the Fresnel-ringing model of ghost_renderer against a direct scalar Fresnel (Collins) propagation of the
nonagon iris.

Two synthetic systems rendered by the production kernel (``render_paths`` on the primary path, so the ringing code is
exactly the one the ghosts use) and compared with a single-FFT Fresnel/Collins integral of the same aperture:
  free : plane wave -> nonagon (apothem 1.0 mm) -> 5 mm of free space.  N_F(apothem) = a^2 / (lam z) = 364.
  lens : plane wave -> nonagon (apothem 1.5 mm) at a thin biconvex f = 50 mm lens -> sensor 100 mm behind the focus
         (magnification 2, inverted, curvature term in the Collins kernel).
Reference: U(x) ~ FFT{ A(q) exp(i pi A q^2 / (lam B)) },  (A, B) = paraxial stop -> sensor matrix, tent-filtered with the
renderer's splat filter (1 px radius) and sampled at the pixel centres.  The aperture mask is anti-aliased from the
signed distance (no raster speckle).  Metrics (all on the plateau-normalised intensity):
  edge zone : -1 <= v <= 6 Fresnel units from the nearest edge, > 3 Fresnel units from any vertex (the straight-edge
              fringes the model is built to reproduce)
  lit area  : everything with reference > 5 % of the plateau (includes the inter-edge moire and the vertices, which the
              nearest-edge model does not reproduce)
The lens case is run monochromatic (550 nm, stress test) and polychromatic (13 wavelengths 450-650 nm, G channel, how the
renderer is used).  Run:  python research/optics_v3/validate_ringing.py [--png fig.png]  -> ringing_validation.json (+ figure)
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import warnings

import numpy as np
from scipy.ndimage import convolve1d, map_coordinates

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import ghost_renderer as gr  # noqa: E402
from physical_lens_flare import optics_engine as oe  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
LAM_NM = 550.0


# ----------------------------------------------------------------------------------------------------------------------
def make_system(kind: str, a_mm: float, z_mm: float = 5.0):
    air = dict(glass="AIR", coating=oe.make_uncoated())
    stop = lambda t: oe.Surface(R=float("inf"), t=t, semi_diam=a_mm, is_stop=True, label="STOP", kind="stop", **air)  # noqa: E731
    sens = oe.Surface(R=float("inf"), t=0.0, semi_diam=50.0, label="SENSOR", kind="sensor", r_const=0.0, group="sensor",
                      **air)
    common = dict(sensor_width_mm=2.0, sensor_height_mm=2.0, die_half_mm=(50.0, 50.0), iris_blade_radius_mm=12.29)
    if kind == "free":
        lens = oe.LensSystem("free", [stop(z_mm), sens], **common)
        lens.efl_mm = 1e12                       # no power: stop_radius_for() keeps the apothem
        return lens, dict(z=z_mm, f=None)
    f_target, delta = 50.0, 100.0                # defocus >> longitudinal spherical aberration: paraxial reference exact
    r1 = 2.0 * f_target * (float(oe.refractive_index("N-BK7", LAM_NM)) - 1.0)

    def build(t_back):
        return oe.LensSystem("lens", [
            stop(1.0), oe.Surface(R=r1, t=2.0, glass="N-BK7", semi_diam=20.0, coating=oe.make_uncoated(), label="L1"),
            oe.Surface(R=-r1, t=t_back, semi_diam=20.0, label="L2", **air), sens], **common)
    probe = build(10.0)
    lens = build(probe.bfl_mm + delta)
    return lens, dict(z=None, f=probe.efl_mm, t_back=probe.bfl_mm + delta, delta=delta)


def abcd(lens, geo, lam_nm: float) -> np.ndarray:
    """Paraxial stop -> sensor transfer matrix (position, angle)."""
    if not geo["f"]:
        return np.array([[1.0, geo["z"]], [0.0, 1.0]])
    M = lens.paraxial_abcd(lam_nm, n_entries=len(lens.surfaces) - 1)
    return np.array([[1.0, geo["t_back"]], [0.0, 1.0]]) @ M


def aperture_mask(lens, a_mm, n, dq):
    """Anti-aliased aperture (pixel coverage from the signed distance: no raster speckle), evaluated only on the window
    that holds the opening and zero-padded to n x n. Returns (mask, q^2 grid)."""
    q = (np.arange(n) - n // 2) * dq
    m = min(n // 2, int(math.ceil(1.15 * a_mm / dq)) + 4)
    c = n // 2
    Xs, Ys = np.meshgrid(q[c - m:c + m], q[c - m:c + m])
    kap = min(1.0, a_mm / lens.iris_blade_radius_mm)
    mask = np.zeros((n, n))
    mask[c - m:c + m, c - m:c + m] = np.clip(0.5 - oe.iris_sdf(Xs, Ys, a_mm, 9, kap, lens.iris_rotation_rad) / dq, 0.0, 1.0)
    return mask, q[None, :] ** 2 + q[:, None] ** 2


def fft_reference(M: np.ndarray, aper, r2, lam_nm: float, n: int, dq: float):
    """Collins integral by one FFT. -> (sensor coordinate grid (mm, 1-D), unit-energy irradiance (per mm^2))."""
    lam = lam_nm * 1e-6
    A_, B_ = M[0, 0], M[0, 1]
    U = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(aper * np.exp(1j * math.pi * A_ * r2 / (lam * B_)))))
    inten = np.abs(U) ** 2
    dxs = lam * abs(B_) / (n * dq)
    inten /= inten.sum() * dxs * dxs
    return (np.arange(n) - n // 2) * dxs * (1.0 if B_ > 0 else -1.0), inten


def tent_sample(xs, inten, pitch, width, extent):
    """Tent filter of 1 pixel radius, sampled at the pixel centres of the renderer's picture frame -> energy per pixel."""
    dx = abs(xs[1] - xs[0])
    m = max(1, int(round(pitch / dx)))
    k = np.maximum(0.0, 1.0 - np.abs(np.arange(-m, m + 1)) / m)
    k /= k.sum()
    f = convolve1d(convolve1d(inten, k, axis=0, mode="constant"), k, axis=1, mode="constant")
    cols, rows = np.meshgrid(np.arange(width), np.arange(width))
    x_s = 0.5 * extent - (cols + 0.5) * pitch                # sensor x of the pixel centre (picture x = -sensor x)
    y_s = (rows + 0.5) * pitch - 0.5 * extent
    sgn = 1.0 if xs[1] > xs[0] else -1.0
    cx = (x_s * sgn - xs[0] * sgn) / dx
    cy = (y_s * sgn - xs[0] * sgn) / dx
    return map_coordinates(f, [cy, cx], order=1, mode="constant") * pitch * pitch


def vertices(a_mm, kap, rot):
    al = math.pi / 9.0
    R = 1.0 / kap if kap < 1.0 else 1e9
    rho = -(R - 1.0) * math.cos(al) + math.sqrt((R - 1.0) ** 2 * math.cos(al) ** 2 + 2.0 * R - 1.0)
    ang = rot + 2.0 * math.pi * np.arange(9) / 9.0 + al
    return a_mm * rho * np.cos(ang), a_mm * rho * np.sin(ang)


def metrics(img, ref, lens, a_mm, M, lam_nm, pitch, extent):
    """Plateau-normalised error statistics (edge zone and whole lit area)."""
    n = img.shape[0]
    cols, rows = np.meshgrid(np.arange(n), np.arange(n))
    xp = (cols + 0.5) * pitch - 0.5 * extent                 # picture frame, y up
    yp = 0.5 * extent - (rows + 0.5) * pitch
    g = -M[0, 0]                                             # picture = g * q (stop-plane position q)
    qx, qy = xp / g, yp / g
    kap = min(1.0, a_mm / lens.iris_blade_radius_mm)
    sdf = oe.iris_sdf(qx, qy, a_mm, 9, kap, lens.iris_rotation_rad)
    s = math.sqrt(2.0 * abs(M[0, 0] / M[0, 1]) / (lam_nm * 1e-6))     # Fresnel units per mm, stop plane
    v = -sdf * s
    vx, vy = vertices(a_mm, kap, lens.iris_rotation_rad)
    dv = np.min([np.hypot(qx - x0, qy - y0) for x0, y0 in zip(vx, vy)], axis=0) * s
    cen = np.hypot(qx, qy) < 0.4 * a_mm
    a_n, b_n = img / img[cen].mean(), ref / ref[cen].mean()
    out = {}
    for name, m in (("edge_zone", (v >= -1.0) & (v <= 6.0) & (dv > 3.0)), ("lit_area", b_n > 0.05)):
        d = (a_n - b_n)[m]
        out[name] = dict(rms=float(np.sqrt(np.mean(d ** 2))), max=float(np.abs(d).max()), n=int(m.sum()))
    return out, a_n, b_n, s


def render(lens, width, rays, lams, ringing, seed=0):
    img, info = gr.render_paths(lens, np.array([0.0, 0.0, 1.0]), width, width, 1.0, [None], rays_per_pair=rays, seed=seed,
                                ringing=ringing, wavelengths_nm=lams, skip_threshold=1e-12)
    return img, info


def run(kind, a_mm, width, rays, lams, dq, pitch_factor, n=4096, z_mm=5.0):
    lens, geo = make_system(kind, a_mm, z_mm)
    M0 = abcd(lens, geo, LAM_NM)
    dxs = LAM_NM * 1e-6 * abs(M0[0, 1]) / (n * dq)
    pitch = pitch_factor * dxs
    extent = pitch * width
    lens.sensor_width_mm = lens.sensor_height_mm = extent
    aper, r2 = aperture_mask(lens, a_mm, n, dq)
    w_g = oe.spectral_rgb_weights(np.asarray(lams, float))[:, 1]
    ref = np.zeros((width, width))
    for lam, w in zip(lams, w_g):
        xs, inten = fft_reference(abcd(lens, geo, lam), aper, r2, lam, n, dq)
        ref += w * tent_sample(xs, inten, pitch, width, extent)
    res = {}
    for ring in (True, False):
        img, info = render(lens, width, rays, lams, ring)
        st, a_n, b_n, s = metrics(img[..., 1].astype(np.float64), ref, lens, a_mm, M0, LAM_NM, pitch, extent)
        res["ringing" if ring else "geometric"] = st
        res.setdefault("image_sum_G", {})["ringing" if ring else "geometric"] = float(img[..., 1].sum())
        if ring:
            ring_prof = a_n[width // 2].copy()
            ring_img = a_n
            res["fringe_scale_stop_mm"] = info["paths"][0].get("ring_fringe_mm")
            res["fresnel_units_per_apothem"] = float(a_mm * s)
        else:
            geo_prof = a_n[width // 2].copy()
    res["pixel_pitch_mm"] = pitch
    xx = (np.arange(width) + 0.5) * pitch - 0.5 * extent
    return res, dict(ref=b_n, ray=ring_img, xx=xx, ref_prof=b_n[width // 2], ring_prof=ring_prof, geo_prof=geo_prof)


def profile_plot(xx, curves, size=(520, 300), ymax=1.8):
    from PIL import Image, ImageDraw
    w, h = size
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    l, r, t, b = 40, w - 10, 10, h - 30
    d.rectangle([l, t, r, b], outline=(0, 0, 0))
    for yv in (0.5, 1.0, 1.5):
        y = b - (b - t) * yv / ymax
        d.line([l, y, r, y], fill=(220, 220, 220))
        d.text((4, y - 5), f"{yv:.1f}", fill=(0, 0, 0))
    x0, x1 = xx[0], xx[-1]
    for k, (vals, col, label) in enumerate(curves):
        pts = [(l + (r - l) * (x - x0) / (x1 - x0), b - (b - t) * min(max(v, 0.0), ymax) / ymax) for x, v in zip(xx, vals)]
        d.line(pts, fill=col, width=1)
        d.text((l + 8, t + 6 + 12 * k), label, fill=col)
    d.text((l, h - 20), f"picture x {x0:.2f} .. {x1:.2f} mm, central row", fill=(0, 0, 0))
    return im


if __name__ == "__main__":
    from PIL import Image
    lam13 = np.linspace(450.0, 650.0, 13)
    cases = [("free_mono", "free", 1.0, 440, 1.0e8, [LAM_NM], 1e-3, 9),
             ("lens_mono", "lens", 1.5, 480, 1.0e8, [LAM_NM], 4e-3, 3),
             ("lens_poly13", "lens", 1.5, 480, 1.0e8, lam13, 4e-3, 3)]
    results, tiles = {}, []
    for name, kind, a_mm, width, rays, lams, dq, pf in cases:
        res, pic = run(kind, a_mm, width, rays, lams, dq, pf)
        results[name] = res
        print(name, json.dumps(res, indent=1), flush=True)
        to8 = lambda m: Image.fromarray((np.clip(m / 1.6, 0, 1) * 255).astype(np.uint8)).resize((300, 300))  # noqa: E731
        tile = Image.new("RGB", (300 + 300 + 520, 300), "white")
        tile.paste(to8(pic["ref"]).convert("RGB"), (0, 0))
        tile.paste(to8(pic["ray"]).convert("RGB"), (300, 0))
        e = res["ringing"]["edge_zone"]["rms"]
        tile.paste(profile_plot(pic["xx"], [(pic["ref_prof"], (0, 0, 0), f"{name}: direct Fresnel (FFT)"),
                                            (pic["ring_prof"], (200, 0, 0), f"ray + ringing, edge-zone rms {e:.3f}"),
                                            (pic["geo_prof"], (0, 0, 200),
                                             f"geometric, edge-zone rms {res['geometric']['edge_zone']['rms']:.3f}")]),
                   (600, 0))
        tiles.append(tile)
    (ROOT / "research/optics_v3/ringing_validation.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    if "--png" in sys.argv:                     # figure on request only (keeps one PNG in the research folder)
        sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)), "white")
        y = 0
        for t in tiles:
            sheet.paste(t, (0, y))
            y += t.height
        out = pathlib.Path(sys.argv[sys.argv.index("--png") + 1])
        sheet.save(out)
        print("saved", out)
    print("saved ringing_validation.json")
