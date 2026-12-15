"""v3 imaging: physically scaled spectral PSF + veiling glare. 1 kernel pixel = 1 sensor pixel.

Constants and citations: research/imaging_v3/REPORT.md. Pipeline in short:
  near zone  : FFT of the real iris at one reference wavelength (sub-pixel samples), then each wavelength by the
               scaling theorem I_l(u) = s^2 I_0(s u), s = l0/l, integrated over the true pixel box (summed-area table).
  far zone   : asymptotic (stationary-phase) far field of any convex iris from its boundary alone: energy per pixel at
               (rho, phi) = lambda f / (4 pi^2 A p) * [L(phi) + L(phi+pi)] / (c rho^2), L = boundary length whose outward
               normal lies inside the pixel's angular footprint. Straight blades give exact thin spikes (2N lines for N
               blades), curved blades give fans; nothing is hand-drawn.
  scatter    : surface roughness (band-limited power-law PSD -> first-order TIS) and front-element dust
               (MIL-STD-1246C size distribution -> sum of opaque-disc Airy patterns). Both are ensemble averages, so a
               31-wavelength point source shows no speckle ("hair").
The wide-angle veil is a separate kernel (`veiling_psf`) whose total is solved from a cited ISO 9358/18844 VGI.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import fft as sfft
from scipy import ndimage, special

LAMBDA_REF_NM = 550.0
LAMBDA_BAND_NM = (400.0, 700.0)
SUM_DN2_PATENT = 4.7185  # sum over the 12 polished surfaces of (n_after - n_before)^2, research/lens/prescription.json
NEAR_FRAC = 0.12  # near zone ends at r = 0.12 * (image period): pupil-sampling aliasing < 2 % in amplitude
VGI_PCT = 1.0  # default lens veiling glare index [%]; published 50 mm primes 0.3-3 % (REPORT.md)
VGI_TRAP_FRAC, VGI_FIELD_FRAC = 0.10, 1.41  # ISO 18844-C geometry in frame widths (Imatest summary)

_XYZ_TO_RGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.969266, 1.8760108, 0.041556],
                        [0.0556434, -0.2040259, 1.0572252]])
_D65_TAB = np.array([49.9755, 54.6482, 82.7549, 91.486, 93.4318, 86.6823, 104.865, 117.008, 117.812, 114.861,
                     115.923, 108.811, 109.354, 107.802, 104.79, 107.689, 104.405, 104.046, 100.0, 96.3342,
                     95.788, 88.6856, 90.0062, 89.5991, 87.6987, 83.2886, 83.6992, 80.0268, 80.2146, 82.2778,
                     78.2842, 69.7213, 71.6091, 74.349, 61.604])  # CIE D65, 380..720 nm step 10


def _lobe(w, mu, s1, s2):
    t = (w - mu) * np.where(w < mu, s1, s2)
    return np.exp(-0.5 * t * t)


def spectral_rgb_weights(wl_nm) -> np.ndarray:
    """(n,3) D65-weighted CIE 1931 2deg -> linear Rec.709 weights (Wyman et al. 2013 fit), negative lobes clipped,
    each column normalised to 1 so a spectrally flat transfer gives exactly (1, 1, 1)."""
    w = np.asarray(wl_nm, float)
    x = 0.362 * _lobe(w, 442, .0624, .0374) + 1.056 * _lobe(w, 599.8, .0264, .0323) - 0.065 * _lobe(w, 501.1, .049, .0382)
    y = 0.821 * _lobe(w, 568.8, .0213, .0247) + 0.286 * _lobe(w, 530.9, .0613, .0322)
    z = 1.217 * _lobe(w, 437, .0845, .0278) + 0.681 * _lobe(w, 459, .0385, .0725)
    xyz = np.stack([x, y, z], -1) * np.interp(w, np.arange(380.0, 730.0, 10.0), _D65_TAB)[:, None]
    rgb = np.maximum(xyz @ _XYZ_TO_RGB.T, 0.0)
    return rgb / rgb.sum(0, keepdims=True)


# ------------------------------------------------------------------ iris adapters (the one-line swap point)
def default_iris(f_number, efl_mm=50.0, n_blades=9, rotation_deg=90.0):
    """SDF [mm] (negative inside, entrance-pupil space) of a straight-blade n-gon whose apothem circle has diameter
    EFL/N (the shared optics definition of the f-number; curvature 0 of `optics_engine.iris_sdf`)."""
    r = 0.5 * efl_mm / f_number
    if n_blades < 3:
        return lambda x, y: np.hypot(x, y) - r
    from .optics_engine import iris_sdf  # lazy: this module stays importable without the lens code
    return lambda x, y: iris_sdf(x, y, r, n_blades, 0.0, math.radians(rotation_deg))


def lens_iris(lens, f_number):
    """(sdf, efl_mm) of an `optics_engine.LensSystem` at f_number, in entrance-pupil space, curved blades included:
    pass as `spectral_psf(..., efl_mm=efl, iris_sdf=sdf)`."""
    lens = lens.copy()
    lens.set_f_number(f_number)
    m = lens.ep_mag
    return (lambda x, y: m * lens.iris_sdf(np.asarray(x) / m, np.asarray(y) / m)), lens.efl_mm


# ------------------------------------------------------------------ near zone (FFT)
def near_zone(sdf_mm, d_mm, efl_mm, lam_nm=LAMBDA_REF_NM, fft_size=4096, oversample=1.6):
    """Fraunhofer intensity of the iris at lam_nm, sum-normalised, sampled at delta = lam*N/oversample [mm].
    The pupil array is oversample*D wide, so the image-plane period is fft_size*delta."""
    delta = lam_nm * 1e-6 * (efl_mm / d_mm) / oversample
    dx = oversample * d_mm / fft_size
    ax = (np.arange(fft_size) - fft_size // 2) * dx
    cov = np.clip(0.5 - sdf_mm(ax[None, :], ax[:, None]) / dx, 0.0, 1.0)  # linear-ramp edge coverage
    f = sfft.fftshift(sfft.fft2(sfft.ifftshift(cov), workers=-1))
    g = np.arange(fft_size) - fft_size // 2
    kk = np.hypot(g[None, :], g[:, None]) / fft_size
    f *= np.where(kk < 0.35, 1.0 / np.sinc(kk), 1.0)  # undo the edge-ramp prefilter (box of width dx), exact along edge normals
    inten = f.real ** 2 + f.imag ** 2
    return inten / inten.sum(), delta


def make_sat(inten):
    sat = np.zeros((inten.shape[0] + 1, inten.shape[1] + 1))
    sat[1:, 1:] = inten.cumsum(0).cumsum(1)
    return sat


def pixel_integrate(sat, delta, lam_ref_nm, lam_nm, pitch_mm, r_px):
    """Energy in each of the (2r+1)^2 sensor-pixel boxes at lam_nm (row index grows with +v). Scaling theorem: the
    integral over a pixel box of I_l equals the integral over the box scaled by s = l0/l of I_0 (summed-area table)."""
    s = lam_ref_nm / lam_nm
    c = (sat.shape[0] - 1) // 2
    e = (np.arange(-r_px, r_px + 2) - 0.5) * pitch_mm * s / delta + c + 0.5
    v = ndimage.map_coordinates(sat, np.meshgrid(e, e, indexing="ij"), order=1, mode="nearest")
    return v[1:, 1:] - v[:-1, 1:] - v[1:, :-1] + v[:-1, :-1]


# ------------------------------------------------------------------ far zone (from the iris boundary alone)
def boundary_profile(sdf_mm, r_hi_mm, m=20000):
    """Cumulative boundary length vs outward-normal angle of a convex iris, plus its area. Star-shaped about the
    origin, edge found by bisection on the SDF. Returns dict(nu0, nodes, cum, perimeter, area)."""
    psi = np.linspace(0.0, 2 * np.pi, m, endpoint=False)
    c, s = np.cos(psi), np.sin(psi)
    lo, hi = np.zeros(m), np.full(m, float(r_hi_mm))
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        inside = sdf_mm(mid * c, mid * s) <= 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    x, y = 0.5 * (lo + hi) * c, 0.5 * (lo + hi) * s
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    ell = np.hypot(xn - x, yn - y)
    nu = np.maximum.accumulate(np.unwrap(np.arctan2(-(xn - x), yn - y)))  # CCW polyline: outward normal (ey, -ex)
    cum = np.cumsum(ell)
    return dict(nu0=nu[0], nodes=np.append(nu - nu[0], 2 * np.pi), cum=np.append(cum, cum[-1] + cum[0]),
                perimeter=cum[-1], area=0.5 * abs(np.sum(x * yn - xn * y)))


def _cumlen(bp, ang):
    t = (ang - bp["nu0"]) / (2 * np.pi)
    n = np.floor(t)
    return n * bp["perimeter"] + np.interp((t - n) * 2 * np.pi, bp["nodes"], bp["cum"])


def far_zone(shape, r0_px, bp, efl_mm, pitch_mm, rows=256):
    """float32 (ky, kx) far-field energy per pixel per unit wavelength [1/mm]; multiply by lambda [mm]. Row 0 = +y,
    optical axis at (ky//2, kx//2). value = f/(4 pi^2 A p) * [L(phi)+L(phi+pi)] / (c rho^2); zero inside r0_px."""
    ky, kx = shape
    cy, cx = ky // 2, kx // 2
    k = efl_mm / (4 * np.pi ** 2 * bp["area"] * pitch_mm)
    out = np.zeros(shape, np.float32)
    x = (np.arange(kx) - cx)[None, :].astype(np.float64)
    for j0 in range(0, ky, rows):
        y = (cy - np.arange(j0, min(j0 + rows, ky)))[:, None].astype(np.float64)
        rho = np.maximum(np.hypot(x, y), 1.0)
        phi = np.arctan2(y, x)
        c = np.abs(np.cos(phi)) + np.abs(np.sin(phi))  # pixel footprint perpendicular to the radial direction [px]
        h = 0.5 * c / rho
        s = sum(_cumlen(bp, phi + q + h) - _cumlen(bp, phi + q - h) for q in (0.0, np.pi))
        out[j0:j0 + y.shape[0]] = np.where(rho >= r0_px, k * s / (c * rho ** 2), 0.0)
    return out


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ scatter (ensemble averages)
def roughness_profile(r_mm, lam_nm, efl_mm, sigma_nm, sum_dn2=SUM_DN2_PATENT, m=2.5, lam_max_mm=1.0):
    """Energy fraction per mm^2 scattered by polished-surface roughness. Surface height PSD P(xi) = K xi^-m on
    [1/lam_max, 1/lam] (xi in cycles/mm), phase = 2 pi dn h / lam, first order: I(u) = P_phi(u/(lam f))/(lam f)^2.
    Returns (profile, total fraction) with total = (2 pi sigma/lam)^2 * sum dn^2 (TIS, Stover)."""
    lam, f = lam_nm * 1e-6, efl_mm
    xi, x1, x2 = np.asarray(r_mm) / (lam * f), 1.0 / lam_max_mm, 1.0 / lam
    tis = (2 * math.pi * sigma_nm * 1e-6 / lam) ** 2 * sum_dn2
    k = tis * (m - 2) / (2 * math.pi * (x1 ** (2 - m) - x2 ** (2 - m)))
    prof = np.where((xi >= x1) & (xi <= x2), k * np.maximum(xi, 1e-9) ** (-m), 0.0) / (lam * f) ** 2
    return prof, tis


def mil1246_density(level, d_um):
    """Cumulative particles larger than d_um per 0.1 m^2, MIL-STD-1246C: log N = 0.926 (log^2 L - log^2 d)."""
    return 10 ** (0.926 * (np.log10(level) ** 2 - np.log10(d_um) ** 2))


def dust_profile(r_mm, lam_nm, efl_mm, level, d_min_um=2.0, d_max_um=1000.0, nbin=160):
    """Energy fraction per mm^2 from opaque discs on the front element, summed over the size distribution.
    One disc: a^2/(A (lam f)^2) [2 J1(x)/x]^2, x = pi d r/(lam f); with number density per mm^2 the beam area A cancels.
    Returns (profile, total diffracted fraction = area coverage)."""
    lam, f = lam_nm * 1e-6, efl_mm
    edges = np.logspace(math.log10(d_min_um), math.log10(d_max_um), nbin + 1)
    dens = (mil1246_density(level, edges[:-1]) - mil1246_density(level, edges[1:])) / 1e5  # per mm^2
    d = np.sqrt(edges[:-1] * edges[1:]) * 1e-3
    area = math.pi * d ** 2 / 4
    x = math.pi * d[None, :] * np.asarray(r_mm)[:, None] / (lam * f)
    airy = np.where(x < 1e-6, 1.0, (2 * special.j1(x) / np.maximum(x, 1e-12)) ** 2)
    return (airy * (dens * area ** 2)[None, :]).sum(1) / (lam * f) ** 2, float((dens * area).sum())


def _radial_map(log_r, r_px, prof):
    """Radial table (energy per pixel vs r [px], log-log interpolated, zero where the table is zero) on a grid."""
    lg = np.log(r_px)
    val = np.exp(np.interp(log_r, lg, np.log(np.maximum(prof, 1e-300))))
    return np.where(np.interp(log_r, lg, (prof > 0).astype(float)) > 0.999, val, 0.0)


# ------------------------------------------------------------------ public: PSF
def _shape(width_px, height_px, kernel_px):
    if kernel_px:
        return (int(kernel_px) | 1,) * 2
    return 2 * int(height_px or width_px) - 1, 2 * int(width_px) - 1


def monochromatic_psf(lam_nm, pixel_pitch_mm, f_number, efl_mm=50.0, r_px=16, iris_sdf=None, n_blades=0,
                      fft_size=2048, oversample=1.6):
    """Pixel-integrated diffraction PSF of the iris at one wavelength, (2r+1)^2, row 0 = +y. Near zone only."""
    d = efl_mm / f_number
    sdf = iris_sdf or default_iris(f_number, efl_mm, n_blades)
    inten, delta = near_zone(sdf, d, efl_mm, lam_nm, fft_size, oversample)
    return pixel_integrate(make_sat(inten), delta, lam_nm, lam_nm, pixel_pitch_mm, r_px)[::-1]


def spectral_psf(width_px, pixel_pitch_mm, f_number, efl_mm=50.0, n_wavelengths=31, kernel_px=None, dust=300.0,
                 roughness_nm_rms=1.5, *, height_px=None, n_blades=9, iris_rotation_deg=90.0, iris_sdf=None,
                 psd_exponent=2.5, fft_size=4096, oversample=1.6, return_info=False):
    """float32 PSF (ky, kx, 3), per-channel sum = 1, pixel (ky//2, kx//2) = optical axis, row 0 = +y. Default size
    (2*height-1, 2*width-1) = every offset inside the frame (square 2*width-1 when height_px is None);
    kernel_px forces a square kernel. dust: MIL-STD-1246C cleanliness level (None = clean).
    iris_sdf: (x_mm, y_mm) -> mm, negative inside, entrance-pupil space; default straight-blade n-gon, or lens_iris()."""
    dk, ctx = diffraction_kernel(width_px, pixel_pitch_mm, f_number, efl_mm, n_wavelengths, kernel_px, height_px=height_px,
                                 n_blades=n_blades, iris_rotation_deg=iris_rotation_deg, iris_sdf=iris_sdf,
                                 fft_size=fft_size, oversample=oversample)
    return add_scatter(dk, ctx, dust, roughness_nm_rms, psd_exponent=psd_exponent, return_info=return_info)


def diffraction_kernel(width_px, pixel_pitch_mm, f_number, efl_mm=50.0, n_wavelengths=31, kernel_px=None, *,
                       height_px=None, n_blades=9, iris_rotation_deg=90.0, iris_sdf=None, fft_size=4096, oversample=1.6):
    """The aperture's diffraction pattern alone (near + far zone, per-channel sum 1) and what add_scatter needs.
    -> (dk float32 (ky, kx, 3), ctx). Dust and roughness do not change it: spectral_psf = add_scatter(diffraction_kernel)."""
    if n_wavelengths < 31:
        raise ValueError("n_wavelengths must be >= 31")
    ky, kx = _shape(width_px, height_px, kernel_px)
    cy, cx = ky // 2, kx // 2
    p, d = pixel_pitch_mm, efl_mm / f_number
    wl = np.linspace(*LAMBDA_BAND_NM, n_wavelengths)
    wgt = spectral_rgb_weights(wl)  # (n, 3)
    sdf = iris_sdf or default_iris(f_number, efl_mm, n_blades, iris_rotation_deg)
    inten, delta = near_zone(sdf, d, efl_mm, LAMBDA_REF_NM, fft_size, oversample)
    r_n = min(min(cy, cx), int(NEAR_FRAC * fft_size * delta / p))
    if r_n < 8:
        raise ValueError("pixel pitch too coarse for this f-number (or kernel too small): near zone < 8 px")
    # near zone, per channel, blended out over [0.75, 1] r_n
    sat = make_sat(inten)
    near = np.zeros((2 * r_n + 1, 2 * r_n + 1, 3))
    for w, lam in zip(wgt, wl):
        near += pixel_integrate(sat, delta, LAMBDA_REF_NM, lam, p, r_n)[::-1, :, None] * w
    del sat, inten
    yy, xx = np.ogrid[-r_n:r_n + 1, -r_n:r_n + 1]
    dk = np.zeros((ky, kx, 3), np.float32)
    dk[cy - r_n:cy + r_n + 1, cx - r_n:cx + r_n + 1] = near * (1 - _smooth((np.hypot(xx, yy) - 0.75 * r_n) / (0.25 * r_n)))[..., None]
    # far zone: one pattern, scaled per channel by its mean wavelength (spike/fan strength ~ lambda)
    bp = boundary_profile(sdf, 0.8 * d)
    yk, xk = np.ogrid[-cy:ky - cy, -cx:kx - cx]
    r_px = np.hypot(xk, yk)
    far = far_zone((ky, kx), 0.75 * r_n, bp, efl_mm, p) * _smooth((r_px - 0.75 * r_n) / (0.25 * r_n)).astype(np.float32)
    lam_c = (wgt * wl[:, None]).sum(0) * 1e-6
    for ch in range(3):
        dk[..., ch] += far * np.float32(lam_c[ch])
    del far
    dk /= dk.sum((0, 1), keepdims=True, dtype=np.float64).astype(np.float32)
    ctx = dict(cy=cy, cx=cx, p=p, efl_mm=efl_mm, wl=wl, wgt=wgt,
               info={"R_near_px": r_n, "aperture_area_mm2": bp["area"], "perimeter_mm": bp["perimeter"]})
    return dk, ctx


def add_scatter(dk, ctx, dust=300.0, roughness_nm_rms=1.5, *, psd_exponent=2.5, return_info=False):
    """Diffraction kernel + isotropic surface scatter (roughness) and dust scatter -> the PSF (per-channel sum 1)."""
    ky, kx = dk.shape[:2]
    cy, cx, p, efl_mm, wl, wgt = (ctx[k] for k in ("cy", "cx", "p", "efl_mm", "wl", "wgt"))
    yk, xk = np.ogrid[-cy:ky - cy, -cx:kx - cx]
    log_r = np.log(np.maximum(np.hypot(xk, yk), 0.5))
    # isotropic scatter (energy per pixel), per channel
    r_grid = np.geomspace(0.5, math.hypot(cy, cx) + 1, 500)
    sc = np.zeros((ky, kx, 3), np.float32)
    info = dict(ctx["info"])
    for name, on in (("roughness", bool(roughness_nm_rms)), ("dust", dust is not None)):
        if not on:
            continue
        prof, tot = np.zeros((len(r_grid), 3)), np.zeros(3)
        for w, lam in zip(wgt, wl):
            pr, t = (roughness_profile(r_grid * p, lam, efl_mm, roughness_nm_rms, m=psd_exponent) if name == "roughness"
                     else dust_profile(r_grid * p, lam, efl_mm, dust))
            prof += pr[:, None] * w
            tot += t * w
        before = sc.sum((0, 1), dtype=np.float64)
        for ch in range(3):
            sc[..., ch] += _radial_map(log_r, r_grid, prof[:, ch] * p * p).astype(np.float32)
        info[f"eps_{name}_total"] = [float(v) for v in tot]
        info[f"eps_{name}_in_kernel"] = [float(v) for v in sc.sum((0, 1), dtype=np.float64) - before]
    eps = sc.sum((0, 1), dtype=np.float64)
    psf = dk * (1 - eps).astype(np.float32) + sc
    psf /= psf.sum((0, 1), keepdims=True, dtype=np.float64).astype(np.float32)
    info["eps_scatter_in_kernel"] = [float(v) for v in eps]
    return (psf, info) if return_info else psf


# ------------------------------------------------------------------ veil + VGI
def measure_vgi(kernel, width_px):
    """ISO 9358 / ISO 18844-C style veiling glare index [%]: a black disc (diameter 0.10 W) in a uniform bright square
    field (side 1.41 W): the image of the disc centre sees the kernel summed over the bright part (limited to the
    kernel's own extent). RGB kernels are reduced to Rec.709 luminance."""
    kk = np.asarray(kernel, dtype=np.float64)
    y_ = kk @ np.array([0.2126, 0.7152, 0.0722]) if kk.ndim == 3 else kk
    cy, cx = y_.shape[0] // 2, y_.shape[1] // 2
    h = int(0.5 * VGI_FIELD_FRAC * width_px)
    hy, hx = min(h, cy), min(h, cx)
    yy, xx = np.ogrid[-hy:hy + 1, -hx:hx + 1]
    far = yy * yy + xx * xx > (0.5 * VGI_TRAP_FRAC * width_px) ** 2
    return 100.0 * float(y_[cy - hy:cy + hy + 1, cx - hx:cx + hx + 1][far].sum())


def veiling_psf(width_px, pixel_pitch_mm, efl_mm=50.0, kernel_px=None, *, height_px=None, psf=None, vgi_pct=VGI_PCT,
                core_deg=1.0):
    """float32 (ky, kx, 3) wide-angle veil (barrel, lens-edge, sensor-stack scatter), neutral colour, sums to its energy
    fraction eps (use K = (1-eps) psf + veil). Shape: CIE/Stiles-Holladay glare law 1/theta^2 flattened inside core_deg.
    Amplitude: the ISO field integral (size set by the frame width, not by the kernel) equals vgi_pct minus the VGI
    already carried by `psf` (diffraction tails, roughness, dust)."""
    ky, kx = _shape(width_px, height_px, kernel_px)
    cy, cx = ky // 2, kx // 2
    r_c2 = (efl_mm * math.tan(math.radians(core_deg)) / pixel_pitch_mm) ** 2
    h, step = int(0.5 * VGI_FIELD_FRAC * width_px), 4
    g = np.arange(-h, h + 1, step, dtype=np.float64)
    r2 = g[None, :] ** 2 + g[:, None] ** 2
    n_field = step ** 2 * float((1.0 / (r2 + r_c2))[r2 > (0.5 * VGI_TRAP_FRAC * width_px) ** 2].sum())
    base = measure_vgi(psf, width_px) if psf is not None else 0.0
    amp = max(vgi_pct - base, 0.0) / 100.0 / n_field
    yk, xk = np.ogrid[-cy:ky - cy, -cx:kx - cx]
    veil = (amp / (xk * xk + yk * yk + r_c2)).astype(np.float32)
    return np.repeat(veil[..., None], 3, axis=2)


def main() -> None:
    """Self-check: `python -m physical_lens_flare.diffraction_engine`. The v2 kernels in assets/kernels are NOT overwritten."""
    w, h = 480, 270  # a 480 x 270 window of the hero sensor (18.75 um pixels)
    p = 36.0 / 1920
    psf, info = spectral_psf(w, p, 5.6, height_px=h, fft_size=2048, return_info=True)
    veil = veiling_psf(w, p, height_px=h, psf=psf)
    print("v3 PSF", psf.shape, psf.sum((0, 1), dtype=np.float64), "veil eps", veil[..., 1].sum(dtype=np.float64),
          "R_near", info["R_near_px"])


if __name__ == "__main__":
    main()
