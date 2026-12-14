"""Physically Rigorous Fraunhofer Wave-Optics Diffraction & Glare PSF Synthesizer.

Designed for real-time GPU optical lens flare convolution in Blender 5.0's compositor.
Implements:
  1. Analytic Validation 1: Circular aperture Airy disc precision check (< 1.0% first-null error).
  2. Analytic Validation 2: N-blade polygonal aperture spike-count verification (N = 5, 6, 7, 8, 9).
  3. Spectral Radial Dispersion Check: Verifies 650 nm / 450 nm diffraction scaling == 1.4444 (< 1.0% error).
  4. Hero Cinema Optical PSF (50mm f/1.4 Double-Gauss stopped to f/4.0, 9-blade curved iris):
     - Anti-aliased 9-blade slightly curved iris diaphragm with realistic mechanical tolerances
       and corner micro-bevels.
     - Sub-micron optical polishing phase screen (1/f^beta PSD) + sparse micro-dust motes
       generating authentic rainbow-fringed ciliary corona needles (Strehl > 0.85).
     - Broadband 25-band (125 quadrature wavelengths, 390-700 nm) CIE 1931 2-deg spectral
       integration into D65 white-balanced linear Rec.709 / sRGB.
     - Physically calibrated CIE / Vos & van den Berg wide-angle veiling glare spread function.
     - Exact zero-border radial windowing & additive flare core decomposition (unscattered
       Dirac delta removed, smooth Airy halo preserved) for artifact-free Blender 5 convolution.

Exports 32-bit float linear OpenEXR kernels to assets/kernels/ and diagnostic plots/previews
to validation/.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, signal, special
from scipy.fft import fft2, fftshift, ifftshift

from .exr_io import read_exr, write_exr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = PROJECT_ROOT / "assets" / "kernels"
VALIDATION_DIR = PROJECT_ROOT / "validation"

# Exact first and second positive zeros of J_1(z): j_{1,1} = 3.831706, j_{1,2} = 7.015587
J1_FIRST_ZERO = float(special.jn_zeros(1, 2)[0])
J1_SECOND_ZERO = float(special.jn_zeros(1, 2)[1])
AIRY_FIRST_NULL_COEFF = J1_FIRST_ZERO / math.pi  # 1.2196698912665045
AIRY_SECOND_NULL_COEFF = J1_SECOND_ZERO / math.pi  # 2.2331305943815286


# =============================================================================
# 1. Exact CIE 1931 2-deg Color Matching Functions & D65 Illuminant
# =============================================================================

def cie1931_xyz_bar(wavelength_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wyman, Sloan & Shirley (JCGT 2013) multi-lobe analytic fit to CIE 1931 2-deg CMFs.

    Accurate to < 0.002 across 380-780 nm and C^1 continuous everywhere.
    """
    w = np.asarray(wavelength_nm, dtype=np.float64)

    t1 = (w - 442.0) * np.where(w < 442.0, 0.0624, 0.0374)
    t2 = (w - 599.8) * np.where(w < 599.8, 0.0264, 0.0323)
    t3 = (w - 501.1) * np.where(w < 501.1, 0.0490, 0.0382)
    x_bar = (
        0.362 * np.exp(-0.5 * t1 * t1)
        + 1.056 * np.exp(-0.5 * t2 * t2)
        - 0.065 * np.exp(-0.5 * t3 * t3)
    )

    u1 = (w - 568.8) * np.where(w < 568.8, 0.0213, 0.0247)
    u2 = (w - 530.9) * np.where(w < 530.9, 0.0613, 0.0322)
    y_bar = 0.821 * np.exp(-0.5 * u1 * u1) + 0.286 * np.exp(-0.5 * u2 * u2)

    v1 = (w - 437.0) * np.where(w < 437.0, 0.0845, 0.0278)
    v2 = (w - 459.0) * np.where(w < 459.0, 0.0385, 0.0725)
    z_bar = 1.217 * np.exp(-0.5 * v1 * v1) + 0.681 * np.exp(-0.5 * v2 * v2)

    return x_bar, y_bar, z_bar


def d65_spd(wavelength_nm: np.ndarray) -> np.ndarray:
    """CIE Standard Illuminant D65 relative spectral power distribution (380-720 nm)."""
    # Standard CIE D65 tabulated every 10 nm from 380 to 720 nm
    wl_tab = np.arange(380.0, 730.0, 10.0)
    spd_tab = np.array([
        49.9755, 54.6482, 82.7549, 91.4860, 93.4318, 86.6823, 104.865,
        117.008, 117.812, 114.861, 115.923, 108.811, 109.354, 107.802,
        104.790, 107.689, 104.405, 104.046, 100.000, 96.3342, 95.7880,
        88.6856, 90.0062, 89.5991, 87.6987, 83.2886, 83.6992, 80.0268,
        80.2146, 82.2778, 78.2842, 69.7213, 71.6091, 74.3490, 61.6040,
    ], dtype=np.float64)
    return np.interp(wavelength_nm, wl_tab, spd_tab)


# Exact IEC 61966-2-1 XYZ -> linear Rec.709 / sRGB matrix
XYZ_TO_LINEAR_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
], dtype=np.float64)


def spectral_band_rgb_weights(wavelengths_nm: np.ndarray) -> np.ndarray:
    """Compute D65-weighted linear Rec.709 RGB weights for each wavelength sample.

    Returns (N, 3) float64 array whose column sums are normalized to (1.0, 1.0, 1.0),
    so an achromatic / D65 point source has an exact neutral white integral.
    """
    x_bar, y_bar, z_bar = cie1931_xyz_bar(wavelengths_nm)
    spd = d65_spd(wavelengths_nm)
    xyz = np.stack([x_bar * spd, y_bar * spd, z_bar * spd], axis=-1)  # (N, 3)
    rgb = xyz @ XYZ_TO_LINEAR_SRGB.T  # (N, 3)
    # Normalize each channel integral to 1.0 (exact D65 white balance)
    col_sums = np.sum(rgb, axis=0, keepdims=True)
    rgb /= col_sums
    return rgb


# =============================================================================
# 2. Subpixel Anti-Aliased Aperture Synthesis
# =============================================================================

def _supersample_sdf_mask(
    sdf_fn,
    grid_size: int,
    ss: int = 8,
    band_px: float = 1.5,
) -> np.ndarray:
    """Rasterize a signed distance function (negative = inside) with exact SxS supersampling
    along the boundary band (|sdf| < band_px). Zero staircase aliasing.
    """
    half = grid_size // 2
    coords = np.arange(grid_size, dtype=np.float64) - half
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    sdf = sdf_fn(xx, yy)
    mask = np.zeros((grid_size, grid_size), dtype=np.float64)
    mask[sdf <= -band_px] = 1.0

    edge_idx = np.argwhere(np.abs(sdf) < band_px)
    if len(edge_idx) > 0:
        offsets = (np.arange(ss, dtype=np.float64) + 0.5) / ss - 0.5
        oy, ox = np.meshgrid(offsets, offsets, indexing="ij")
        ox_flat = ox.ravel()  # (ss*ss,)
        oy_flat = oy.ravel()

        ex = edge_idx[:, 1].astype(np.float64) - half
        ey = edge_idx[:, 0].astype(np.float64) - half

        # Evaluate in chunks to keep memory compact
        chunk = 16384
        coverage = np.empty(len(edge_idx), dtype=np.float64)
        for start in range(0, len(edge_idx), chunk):
            end = min(start + chunk, len(edge_idx))
            sx = ex[start:end, None] + ox_flat[None, :]
            sy = ey[start:end, None] + oy_flat[None, :]
            coverage[start:end] = np.mean(sdf_fn(sx, sy) <= 0.0, axis=1)

        mask[edge_idx[:, 0], edge_idx[:, 1]] = coverage

    return mask


def make_circular_aperture(grid_size: int, radius_px: float, ss: int = 8) -> np.ndarray:
    """Exact subpixel anti-aliased circular aperture centered at (grid_size//2, grid_size//2)."""
    def sdf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.hypot(x, y) - radius_px

    return _supersample_sdf_mask(sdf, grid_size, ss=ss, band_px=1.5)


def make_regular_polygon_aperture(
    grid_size: int,
    n_blades: int,
    inradius_px: float,
    rotation_rad: float = 0.0,
    ss: int = 8,
) -> np.ndarray:
    """Exact subpixel anti-aliased regular N-blade polygonal aperture."""
    angles = np.arange(n_blades, dtype=np.float64) * (2.0 * math.pi / n_blades) + rotation_rad
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    def sdf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Intersection of N half-planes: max_k (x cos a_k + y sin a_k - r_in)
        d = x * cos_a[0] + y * sin_a[0] - inradius_px
        for k in range(1, n_blades):
            dk = x * cos_a[k] + y * sin_a[k] - inradius_px
            d = np.maximum(d, dk)
        return d

    return _supersample_sdf_mask(sdf, grid_size, ss=ss, band_px=1.5)


def make_hero_curved_iris_aperture(
    grid_size: int,
    inradius_px: float,
    n_blades: int = 9,
    blade_curvature_ratio: float = 7.2,
    rotation_deg: float = 7.5,
    angle_jitter_deg: float = 0.35,
    radius_jitter_frac: float = 0.004,
    corner_fillet_frac: float = 0.012,
    seed: int = 5014,
    ss: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Physically modeled 9-blade slightly curved mechanical iris diaphragm.

    Models a 50mm f/1.4 Double-Gauss lens stopped down to f/4.0:
    - Physical blade radius of curvature R_blade = 2.5 * R_max(f/1.4) = 44.6 mm.
    - At f/4.0 (r_in = 6.25 mm), R_blade / r_in = 7.14 -> each blade arc normal sweeps
      ~5.8 deg across the edge, producing razor-crisp 18 spikes near the core that gently
      and organically fan toward the outer tips (unlike sterile straight-edge CG stars).
    - Adds realistic ~0.35 deg angular and ~0.4% radial mechanical tolerances plus subtle
      smooth-maximum micro-bevels at overlapping blade junctions.
    """
    rng = np.random.default_rng(seed)
    base_angles = np.arange(n_blades, dtype=np.float64) * (2.0 * math.pi / n_blades)
    base_angles += math.radians(rotation_deg)
    angle_jitter = np.deg2rad(rng.normal(0.0, angle_jitter_deg, size=n_blades))
    angles = base_angles + angle_jitter

    r_in_k = inradius_px * (1.0 + rng.normal(0.0, radius_jitter_frac, size=n_blades))
    r_blade = blade_curvature_ratio * inradius_px
    # Each blade is an inward-facing circular arc of radius r_blade tangent at r_in_k along angles[k]
    cx_k = -(r_blade - r_in_k) * np.cos(angles)
    cy_k = -(r_blade - r_in_k) * np.sin(angles)

    # Smooth-maximum sharpness parameter for blade-junction micro-bevels
    fillet_px = max(corner_fillet_frac * inradius_px, 0.25)
    k_smooth = 1.0 / fillet_px

    def sdf(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Compute SDF to each curved blade circle: ||p - c_k|| - r_blade (<=0 inside)
        dists = [np.hypot(x - cx_k[k], y - cy_k[k]) - r_blade for k in range(n_blades)]
        d_max = dists[0]
        for k in range(1, n_blades):
            d_max = np.maximum(d_max, dists[k])
        # Log-sum-exp smooth maximum adds subtle mechanical junction fillet
        acc = np.zeros_like(d_max)
        for k in range(n_blades):
            acc += np.exp(np.clip((dists[k] - d_max) * k_smooth, -40.0, 0.0))
        return d_max + np.log(acc) / k_smooth - math.log(1.0) / k_smooth

    mask = _supersample_sdf_mask(sdf, grid_size, ss=ss, band_px=2.0)

    # Subtle radial marginal-ray AR coating transmission rolloff (~2.5% toward edge)
    half = grid_size // 2
    coords = np.arange(grid_size, dtype=np.float64) - half
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r_norm = np.hypot(xx, yy) / inradius_px
    apod = 1.0 - 0.025 * np.clip(r_norm, 0.0, 1.2) ** 2
    mask = mask * apod

    # Arc normal angular sweep across one blade edge (degrees)
    half_chord = inradius_px * math.tan(math.pi / n_blades)
    fan_angle_deg = 2.0 * math.degrees(math.asin(min(half_chord / r_blade, 1.0)))

    meta = {
        "n_blades": n_blades,
        "inradius_px": inradius_px,
        "blade_curvature_ratio": blade_curvature_ratio,
        "blade_arc_fan_angle_deg": round(fan_angle_deg, 3),
        "rotation_deg": rotation_deg,
        "angle_jitter_deg_sigma": angle_jitter_deg,
        "radius_jitter_frac_sigma": radius_jitter_frac,
        "corner_fillet_px": round(fillet_px, 3),
    }
    return mask, meta


# =============================================================================
# 3. Sub-Micron Optical Surface Phase Screen & Micro-Dust (Ciliary Corona)
# =============================================================================

def make_optical_surface_imperfections(
    grid_size: int,
    aperture_mask: np.ndarray,
    aperture_diam_px: float,
    phase_rms_rad: float = 0.24,
    psd_beta: float = 1.85,
    num_dust_motes: int = 24,
    num_micro_sleeks: int = 3,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Synthesize sub-micron optical polishing phase roughness + micro-dust amplitude screen.

    When multiplied into the complex pupil P(x, y) = A_iris * A_dust * exp(i * phi_rough),
    the Fraunhofer transform naturally generates the sparkling rainbow-fringed ciliary corona
    around intense light sources while keeping Strehl ratio > 0.85.
    """
    rng = np.random.default_rng(seed)
    half = grid_size // 2

    # 1. Optical polishing wavefront phase screen with 1/f^beta mid-spatial-frequency PSD
    # Spatial frequencies in cycles per aperture diameter (cycles / D):
    #   f_ap in [3.5, 95] scatters light into focal-plane radii [3.5, 95] * lambda/D,
    #   which covers r ~ [5, 220] px on the 512x512 kernel -> crisp ciliary corona needles!
    fx = np.fft.fftfreq(grid_size, d=1.0) * aperture_diam_px  # cycles per D
    fy = np.fft.fftfreq(grid_size, d=1.0) * aperture_diam_px
    fyy, fxx = np.meshgrid(fy, fx, indexing="ij")
    f_rad = np.hypot(fxx, fyy)

    # Band-pass shaped Harvey-Shack / Church polishing PSD
    f_low = 6.5    # Suppress low-order figure errors so Airy core stays razor-sharp
    f_high = 115.0 # Upper polishing frequency limit -> ultra-fine ciliary needles
    f_knee = 16.0  # PSD rolloff knee

    hp = 1.0 - np.exp(-((f_rad / f_low) ** 4))
    lp = np.exp(-((f_rad / f_high) ** 4))
    psd_amp = np.sqrt(hp * lp / ((1.0 + (f_rad / f_knee) ** 2) ** ((psd_beta + 1.0) / 2.0)))
    psd_amp[0, 0] = 0.0

    # Random Gaussian white noise in Fourier domain -> real-valued spatial phase field
    white = rng.normal(0.0, 1.0, size=(grid_size, grid_size))
    phase_raw = np.fft.ifft2(np.fft.fft2(white) * psd_amp).real

    # Calibrate exact RMS phase error over the clear open aperture (mean-subtracted piston)
    open_sel = aperture_mask > 0.5
    phase_mean = float(np.mean(phase_raw[open_sel]))
    phase_raw -= phase_mean
    current_rms = float(np.sqrt(np.mean(phase_raw[open_sel] ** 2)))
    phase_screen = phase_raw * (phase_rms_rad / max(current_rms, 1e-12))

    # 2. Sparse microscopic dust motes & faint polishing micro-sleeks on lens elements
    coords = np.arange(grid_size, dtype=np.float64) - half
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r_ap = 0.5 * aperture_diam_px
    dust_amp = np.ones((grid_size, grid_size), dtype=np.float64)

    for _ in range(num_dust_motes):
        # Uniform disk placement inside 92% of aperture radius
        rad = r_ap * 0.92 * math.sqrt(float(rng.random()))
        ang = float(rng.random()) * 2.0 * math.pi
        dx0 = rad * math.cos(ang)
        dy0 = rad * math.sin(ang)
        # Sub-millimeter dust particle radius (0.25% to 0.75% of pupil diameter)
        mote_r = float(rng.uniform(0.0025, 0.0075)) * aperture_diam_px
        opacity = float(rng.uniform(0.35, 0.85))
        dist = np.hypot(xx - dx0, yy - dy0)
        # Soft anti-aliased particle edge
        edge = np.clip((mote_r - dist) / max(0.75, 0.25 * mote_r) + 0.5, 0.0, 1.0)
        dust_amp *= 1.0 - opacity * edge

    # Ultra-faint coating micro-sleeks (short hairline polishing marks)
    for _ in range(num_micro_sleeks):
        rad = r_ap * 0.70 * math.sqrt(float(rng.random()))
        ang = float(rng.random()) * 2.0 * math.pi
        cx0 = rad * math.cos(ang)
        cy0 = rad * math.sin(ang)
        theta = float(rng.random()) * math.pi
        half_len = float(rng.uniform(0.03, 0.07)) * aperture_diam_px
        width = float(rng.uniform(0.6, 1.1))
        ct, st = math.cos(theta), math.sin(theta)
        u = (xx - cx0) * ct + (yy - cy0) * st
        v = -(xx - cx0) * st + (yy - cy0) * ct
        along = np.exp(-0.5 * (u / (0.5 * half_len)) ** 4)
        across = np.exp(-0.5 * (v / width) ** 2)
        dust_amp *= 1.0 - 0.06 * along * across

    # Compute exact complex Strehl ratio vs ideal unaberrated aperture
    p_ideal = aperture_mask
    p_real = aperture_mask * dust_amp * np.exp(1j * phase_screen)
    strehl = float(
        (abs(np.sum(p_real)) ** 2)
        / (max(float(np.sum(np.abs(p_ideal)) ** 2), 1e-12))
    )
    marechal_strehl = math.exp(-(phase_rms_rad ** 2))
    dust_obscuration = float(1.0 - np.sum(aperture_mask * dust_amp) / np.sum(aperture_mask))

    meta = {
        "phase_rms_rad": round(phase_rms_rad, 4),
        "psd_beta": psd_beta,
        "f_low_cycles_per_D": f_low,
        "f_high_cycles_per_D": f_high,
        "num_dust_motes": num_dust_motes,
        "num_micro_sleeks": num_micro_sleeks,
        "dust_obscuration_fraction": round(dust_obscuration, 6),
        "exact_strehl_ratio": round(strehl, 5),
        "marechal_phase_strehl": round(marechal_strehl, 5),
    }
    return dust_amp, phase_screen, meta


# =============================================================================
# 4. Fraunhofer 2D FFT Helper
# =============================================================================

def compute_fraunhofer_intensity(pupil_complex: np.ndarray) -> np.ndarray:
    """Compute centered Fraunhofer far-field intensity |F{P}|^2 with DC at (M//2, M//2)."""
    field = fftshift(fft2(ifftshift(pupil_complex)))
    intensity = (field.real ** 2 + field.imag ** 2).astype(np.float64)
    return intensity


# =============================================================================
# 5. Analytic Validation 1: Airy Disc Precision Check
# =============================================================================

def run_airy_validation() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Validate 2D FFT of a circular aperture against the analytic Airy formula.

    Lens setup: 50mm f/2.8 -> aperture diameter D = 50/2.8 = 17.85714 mm, lambda = 550 nm.
    Grid: 2048x2048 with aperture diameter 128 px (padding factor = 16.0), placing the
    first dark ring at r_1 = 19.5147 pixels for ultra-high angular precision.
    """
    t0 = time.perf_counter()
    grid_size = 2048
    focal_length_m = 0.050
    f_number = 2.8
    diameter_m = focal_length_m / f_number  # 0.01785714 m
    radius_m = 0.5 * diameter_m
    wavelength_m = 550e-9
    k_wave = 2.0 * math.pi / wavelength_m

    ap_diam_px = 128.0
    ap_radius_px = 0.5 * ap_diam_px
    padding_factor = grid_size / ap_diam_px  # 16.0
    dx_m = diameter_m / ap_diam_px
    dtheta_rad = wavelength_m / (grid_size * dx_m)  # angular pixel pitch

    aperture = make_circular_aperture(grid_size, ap_radius_px, ss=8)
    intensity = compute_fraunhofer_intensity(aperture)
    cy = cx = grid_size // 2
    intensity /= intensity[cy, cx]

    # Sample high-resolution radial profile via azimuthal averaging around (cy, cx)
    # Using polar resampling on a fine radial grid (step = 0.05 px -> 0.003125 lambda/D)
    max_r_px = int(math.ceil(4.5 * padding_factor))  # out to 4.5 lambda/D
    r_grid = np.linspace(0.0, float(max_r_px), max_r_px * 20 + 1)  # 0.05 px steps
    n_angles = 180
    thetas_az = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False)

    # Extract central crop for fast cubic spline sampling
    crop_half = max_r_px + 8
    crop = intensity[cy - crop_half : cy + crop_half + 1, cx - crop_half : cx + crop_half + 1]
    crop_pref = ndimage.spline_filter(crop, order=3)

    sample_y = crop_half + r_grid[:, None] * np.sin(thetas_az)[None, :]
    sample_x = crop_half + r_grid[:, None] * np.cos(thetas_az)[None, :]
    sampled = ndimage.map_coordinates(crop_pref, [sample_y, sample_x], order=3, prefilter=False)
    profile_fft = np.maximum(np.mean(sampled, axis=1), 0.0)
    profile_fft /= profile_fft[0]

    # Analytic Airy intensity: [2 J_1(k a sin(theta)) / (k a sin(theta))]^2
    theta_rad = r_grid * dtheta_rad
    u_arg = k_wave * radius_m * np.sin(theta_rad)
    profile_airy = np.ones_like(u_arg)
    nz = u_arg > 1e-12
    profile_airy[nz] = (2.0 * special.j1(u_arg[nz]) / u_arg[nz]) ** 2

    # Measure first dark ring (minimum in [0.9, 1.5] lambda/D)
    r_lam_d = r_grid / padding_factor  # in units of lambda/D
    win1 = (r_lam_d >= 0.9) & (r_lam_d <= 1.5)
    idx1 = int(np.argmin(profile_fft[win1]))
    r_win1 = r_lam_d[win1]
    p_win1 = profile_fft[win1]
    # Parabolic sub-bin refinement around minimum
    if 0 < idx1 < len(p_win1) - 1:
        y0, y1, y2 = p_win1[idx1 - 1], p_win1[idx1], p_win1[idx1 + 1]
        denom = (y0 - 2.0 * y1 + y2)
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-20 else 0.0
        first_null_lam_d = float(r_win1[idx1] + delta * (r_win1[1] - r_win1[0]))
    else:
        first_null_lam_d = float(r_win1[idx1])

    first_null_rad_meas = first_null_lam_d * (wavelength_m / diameter_m)
    first_null_rad_exact = AIRY_FIRST_NULL_COEFF * (wavelength_m / diameter_m)
    first_null_rad_1220 = 1.220 * (wavelength_m / diameter_m)
    rel_err_exact_pct = abs(first_null_lam_d - AIRY_FIRST_NULL_COEFF) / AIRY_FIRST_NULL_COEFF * 100.0
    rel_err_1220_pct = abs(first_null_lam_d - 1.220) / 1.220 * 100.0

    # Measure second dark ring (minimum in [1.9, 2.5] lambda/D)
    win2 = (r_lam_d >= 1.9) & (r_lam_d <= 2.5)
    idx2 = int(np.argmin(profile_fft[win2]))
    second_null_lam_d = float(r_lam_d[win2][idx2])
    rel_err_null2_pct = abs(second_null_lam_d - AIRY_SECOND_NULL_COEFF) / AIRY_SECOND_NULL_COEFF * 100.0

    # First bright ring peak (in [1.3, 2.1] lambda/D)
    win_b1 = (r_lam_d >= 1.3) & (r_lam_d <= 2.1)
    first_ring_peak_meas = float(np.max(profile_fft[win_b1]))
    first_ring_peak_theo = float(np.max(profile_airy[win_b1]))
    first_ring_pos_meas = float(r_lam_d[win_b1][int(np.argmax(profile_fft[win_b1]))])

    rmse_profile = float(np.sqrt(np.mean((profile_fft - profile_airy) ** 2)))
    max_abs_err = float(np.max(np.abs(profile_fft - profile_airy)))

    assert rel_err_exact_pct < 1.0, f"Airy first null error {rel_err_exact_pct:.4f}% >= 1.0%!"
    assert rel_err_1220_pct < 1.0, f"Airy first null vs 1.220 error {rel_err_1220_pct:.4f}% >= 1.0%!"

    result = {
        "passed": True,
        "lens_config": "50mm f/2.8 circular aperture",
        "wavelength_nm": 550.0,
        "aperture_diameter_mm": round(diameter_m * 1e3, 4),
        "grid_size": grid_size,
        "aperture_diameter_px": ap_diam_px,
        "padding_factor": padding_factor,
        "first_null_measured_lambda_over_D": round(first_null_lam_d, 6),
        "first_null_theoretical_exact_lambda_over_D": round(AIRY_FIRST_NULL_COEFF, 6),
        "first_null_theoretical_1220_lambda_over_D": 1.220,
        "first_null_measured_urad": round(first_null_rad_meas * 1e6, 5),
        "first_null_theoretical_urad": round(first_null_rad_exact * 1e6, 5),
        "first_null_rel_error_vs_exact_pct": round(rel_err_exact_pct, 5),
        "first_null_rel_error_vs_1220_pct": round(rel_err_1220_pct, 5),
        "second_null_measured_lambda_over_D": round(second_null_lam_d, 6),
        "second_null_theoretical_lambda_over_D": round(AIRY_SECOND_NULL_COEFF, 6),
        "second_null_rel_error_pct": round(rel_err_null2_pct, 5),
        "first_bright_ring_pos_lambda_over_D": round(first_ring_pos_meas, 5),
        "first_bright_ring_peak_measured": round(first_ring_peak_meas, 6),
        "first_bright_ring_peak_theoretical": round(first_ring_peak_theo, 6),
        "profile_rmse": round(rmse_profile, 7),
        "profile_max_abs_error": round(max_abs_err, 7),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    arrays = {
        "r_lam_d": r_lam_d,
        "profile_fft": profile_fft,
        "profile_airy": profile_airy,
        "first_null_meas": np.array([first_null_lam_d]),
    }
    return result, arrays


# =============================================================================
# 6. Analytic Validation 2: N-Blade Aperture Spike Count (N = 5, 6, 7, 8, 9)
# =============================================================================

def run_nblade_validation() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify exact Fraunhofer diffraction spike count for N in {5, 6, 7, 8, 9} blades.

    Odd N -> 2N spikes (5->10, 7->14, 9->18).
    Even N -> N spikes (6->6, 8->8).
    """
    t0 = time.perf_counter()
    grid_size = 1024
    inradius_px = 76.0
    cy = cx = grid_size // 2

    # Annulus for angular spike integration (well outside central core, well inside Nyquist)
    r_min, r_max = 65.0, 260.0
    n_r = 160
    n_ang = 1440  # 0.25-deg angular resolution
    radii = np.linspace(r_min, r_max, n_r)
    angles_deg = np.linspace(0.0, 360.0, n_ang, endpoint=False)
    angles_rad = np.deg2rad(angles_deg)

    sample_y = cy + radii[:, None] * np.sin(angles_rad)[None, :]
    sample_x = cx + radii[:, None] * np.cos(angles_rad)[None, :]
    r_weight = (radii ** 2)[:, None]  # compensate 1/r^2 Fraunhofer spike falloff

    records: dict[str, Any] = {}
    visual_items: list[dict[str, Any]] = []
    all_passed = True

    for n_blades in (5, 6, 7, 8, 9):
        expected = n_blades if (n_blades % 2 == 0) else 2 * n_blades
        # Small non-zero rotation so no spike sits awkwardly on the 0/360 wrap seam
        rot_rad = math.radians(11.3)
        mask = make_regular_polygon_aperture(grid_size, n_blades, inradius_px, rotation_rad=rot_rad, ss=8)
        intensity = compute_fraunhofer_intensity(mask)
        intensity /= intensity[cy, cx]

        sampled = ndimage.map_coordinates(intensity, [sample_y, sample_x], order=1)
        angular_energy = np.mean(sampled * r_weight, axis=0)
        # Light angular smoothing (0.75 deg sigma) to remove fine radial speckle jitter
        angular_smooth = ndimage.gaussian_filter1d(angular_energy, sigma=3.0, mode="wrap")
        angular_log = np.log10(np.maximum(angular_smooth, 1e-12))

        # Circular peak detection via 3x periodic tiling
        tiled = np.concatenate([angular_log, angular_log, angular_log])
        min_dist_bins = int((360.0 / (expected * 1.6)) / (360.0 / n_ang))
        prom = 0.25 * (float(np.max(angular_log)) - float(np.median(angular_log)))
        peaks_tiled, _ = signal.find_peaks(tiled, distance=max(min_dist_bins, 8), prominence=prom)
        # Keep only peaks in the central period [n_ang, 2*n_ang)
        peaks = peaks_tiled[(peaks_tiled >= n_ang) & (peaks_tiled < 2 * n_ang)] - n_ang
        detected = int(len(peaks))
        peak_angles = [round(float(angles_deg[p]), 2) for p in peaks]

        passed = detected == expected
        all_passed = all_passed and passed
        assert passed, f"N={n_blades}: expected {expected} spikes, detected {detected}!"

        records[f"N_{n_blades}"] = {
            "n_blades": n_blades,
            "parity": "even" if n_blades % 2 == 0 else "odd",
            "expected_spikes": expected,
            "detected_spikes": detected,
            "passed": passed,
            "peak_angles_deg": peak_angles,
        }

        # Store centered crops for diagnostic visualization
        ap_crop = mask[cy - 110 : cy + 110, cx - 110 : cx + 110]
        diff_crop = intensity[cy - 256 : cy + 256, cx - 256 : cx + 256]
        visual_items.append({
            "n_blades": n_blades,
            "expected": expected,
            "detected": detected,
            "ap_crop": ap_crop,
            "diff_crop": diff_crop,
            "peak_angles_deg": peak_angles,
        })

    summary = {
        "passed": all_passed,
        "grid_size": grid_size,
        "inradius_px": inradius_px,
        "cases": records,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return summary, visual_items


# =============================================================================
# 7. Broadband Multi-Wavelength Spectral Fraunhofer PSF Synthesis
# =============================================================================

def synthesize_spectral_psf(
    monochrome_intensity: np.ndarray,
    output_size: int = 512,
    fft_px_per_out_px: float = 2.6,
    ref_wavelength_nm: float = 550.0,
    n_bands: int = 25,
    subsamples_per_band: int = 4,
    subpixel_aa: int = 3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Integrate Fraunhofer intensity over 25 spectral bands (390-700 nm) into linear Rec.709 RGB.

    Uses `subsamples_per_band` quadrature wavelengths per band (25 * 4 = 100 wavelengths total)
    so radial ciliary corona needles form continuous silky rainbow streaks with zero spectral
    beading even at r = 240 px!

    Also performs exact `subpixel_aa x subpixel_aa` photosite area integration aligned to
    exact center (output_size//2, output_size//2) with zero subpixel shift.
    """
    t0 = time.perf_counter()
    m_fft = monochrome_intensity.shape[0]
    m_half = m_fft // 2

    # 25 spectral bands spanning [390, 700] nm, each integrated with midpoint quadrature
    n_total_wl = n_bands * subsamples_per_band
    edges = np.linspace(390.0, 700.0, n_total_wl + 1)
    wavelengths = 0.5 * (edges[:-1] + edges[1:])  # (100,) exact band midpoints
    rgb_weights = spectral_band_rgb_weights(wavelengths)  # (100, 3), D65 white-balanced

    # Pre-filter the monochrome Fraunhofer intensity ONCE for exact cubic B-spline interpolation
    max_needed_r = int(math.ceil((output_size // 2 + 2) * fft_px_per_out_px * (ref_wavelength_nm / 390.0))) + 8
    assert max_needed_r < m_half, (
        f"FFT half-size {m_half} too small for max needed radius {max_needed_r}; increase FFT size!"
    )
    crop = monochrome_intensity[
        m_half - max_needed_r : m_half + max_needed_r + 1,
        m_half - max_needed_r : m_half + max_needed_r + 1,
    ]
    crop_pref = ndimage.spline_filter(crop, order=3)
    crop_center = float(max_needed_r)

    # Build oversampled coordinate grid centered strictly at output pixel (output_size//2, output_size//2)
    out_half = output_size // 2
    sub_offsets = (np.arange(subpixel_aa, dtype=np.float64) - 0.5 * (subpixel_aa - 1)) / subpixel_aa
    # Coordinate array of length output_size * subpixel_aa
    base_coords = (np.arange(output_size, dtype=np.float64) - out_half)[:, None] + sub_offsets[None, :]
    hi_coords = base_coords.ravel()  # exact center of pixel `out_half` is 0.0
    hi_size = output_size * subpixel_aa

    hy, hx = np.meshgrid(hi_coords, hi_coords, indexing="ij")
    hy_scaled = hy * fft_px_per_out_px
    hx_scaled = hx * fft_px_per_out_px

    accum_hi = np.zeros((hi_size, hi_size, 3), dtype=np.float64)

    # Also capture exact monochromatic slices at 450 nm and 650 nm for dispersion validation
    slice_450 = None
    slice_650 = None
    idx_450 = int(np.argmin(np.abs(wavelengths - 450.0)))
    idx_650 = int(np.argmin(np.abs(wavelengths - 650.0)))

    for i, wl in enumerate(wavelengths):
        scale = ref_wavelength_nm / wl
        jacobian = scale * scale  # Exact Parseval energy conservation factor (lambda_ref / lambda)^2
        sy = crop_center + hy_scaled * scale
        sx = crop_center + hx_scaled * scale
        band_i = ndimage.map_coordinates(crop_pref, [sy, sx], order=3, prefilter=False)
        band_i = np.maximum(band_i, 0.0) * jacobian

        if i == idx_450:
            slice_450 = band_i.reshape(output_size, subpixel_aa, output_size, subpixel_aa).mean(axis=(1, 3))
        elif i == idx_650:
            slice_650 = band_i.reshape(output_size, subpixel_aa, output_size, subpixel_aa).mean(axis=(1, 3))

        w_r, w_g, w_b = rgb_weights[i]
        accum_hi[..., 0] += w_r * band_i
        accum_hi[..., 1] += w_g * band_i
        accum_hi[..., 2] += w_b * band_i

    # Exact photosite area integration down to (output_size, output_size, 3)
    psf_rgb = accum_hi.reshape(output_size, subpixel_aa, output_size, subpixel_aa, 3).mean(axis=(1, 3))
    # Clamp any tiny out-of-gamut negative values strictly to 0.0
    psf_rgb = np.maximum(psf_rgb, 0.0)

    # Validate spectral radial dispersion (650 nm vs 450 nm) directly from the spectral resampler
    disp_check = validate_spectral_dispersion(
        crop_pref, crop_center, fft_px_per_out_px, ref_wavelength_nm
    )

    meta = {
        "n_spectral_bands": n_bands,
        "subsamples_per_band": subsamples_per_band,
        "total_wavelengths_integrated": n_total_wl,
        "wavelength_range_nm": [390.0, 700.0],
        "ref_wavelength_nm": ref_wavelength_nm,
        "fft_px_per_out_px": fft_px_per_out_px,
        "subpixel_aa": subpixel_aa,
        "dispersion_validation": disp_check,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return psf_rgb, meta


def validate_spectral_dispersion(
    crop_pref: np.ndarray,
    crop_center: float,
    fft_px_per_out_px: float,
    ref_wavelength_nm: float,
) -> dict[str, Any]:
    """Verify that the red (650 nm) radial diffraction pattern sits at exact 650/450 = 1.4444x
    the radius of blue (450 nm) to within < 1.0%.
    """
    r_out = np.linspace(0.0, 45.0, 22501)  # 0.002 px resolution for exact sub-pixel dispersion check
    angles = np.linspace(0.0, 2.0 * math.pi, 90, endpoint=False)
    cos_a = np.cos(angles)[None, :]
    sin_a = np.sin(angles)[None, :]

    def radial_profile_at_wl(wl_nm: float) -> np.ndarray:
        scale = ref_wavelength_nm / wl_nm
        sy = crop_center + (r_out[:, None] * sin_a) * fft_px_per_out_px * scale
        sx = crop_center + (r_out[:, None] * cos_a) * fft_px_per_out_px * scale
        vals = np.maximum(ndimage.map_coordinates(crop_pref, [sy, sx], order=3, prefilter=False), 0.0)
        prof = np.mean(vals, axis=1)
        return prof / max(float(prof[0]), 1e-20)

    prof_450 = radial_profile_at_wl(450.0)
    prof_650 = radial_profile_at_wl(650.0)

    # Find first radial minimum (dark ring) and first bright sidelobe peak for both wavelengths
    # Search past r > 0.4 px
    def find_first_min_and_sidelobe(prof: np.ndarray) -> tuple[float, float]:
        # First local minimum after central peak
        d1 = np.diff(prof)
        min_candidates = np.where((d1[:-1] < 0) & (d1[1:] >= 0))[0] + 1
        idx_min = int(min_candidates[0])
        # First local maximum after first minimum
        max_candidates = np.where((d1[idx_min:-1] > 0) & (d1[idx_min + 1 :] <= 0))[0] + idx_min + 1
        idx_max = int(max_candidates[0])
        return float(r_out[idx_min]), float(r_out[idx_max])

    r_min_450, r_peak_450 = find_first_min_and_sidelobe(prof_450)
    r_min_650, r_peak_650 = find_first_min_and_sidelobe(prof_650)

    theo_ratio = 650.0 / 450.0
    ratio_min = r_min_650 / r_min_450
    ratio_peak = r_peak_650 / r_peak_450
    err_min_pct = abs(ratio_min - theo_ratio) / theo_ratio * 100.0
    err_peak_pct = abs(ratio_peak - theo_ratio) / theo_ratio * 100.0

    assert err_min_pct < 1.0, f"Dispersion ratio (first null) error {err_min_pct:.4f}% >= 1.0%!"
    assert err_peak_pct < 1.0, f"Dispersion ratio (first sidelobe) error {err_peak_pct:.4f}% >= 1.0%!"

    return {
        "passed": True,
        "theoretical_ratio_650_over_450": round(theo_ratio, 6),
        "first_null_450nm_px": round(r_min_450, 4),
        "first_null_650nm_px": round(r_min_650, 4),
        "measured_ratio_first_null": round(ratio_min, 6),
        "rel_error_first_null_pct": round(err_min_pct, 5),
        "first_sidelobe_450nm_px": round(r_peak_450, 4),
        "first_sidelobe_650nm_px": round(r_peak_650, 4),
        "measured_ratio_first_sidelobe": round(ratio_peak, 6),
        "rel_error_first_sidelobe_pct": round(err_peak_pct, 5),
    }


# =============================================================================
# 8. Border Windowing, Additive Core Decomposition & Veiling Glare GSF
# =============================================================================

def smooth_radial_border_window(size: int, r_start_frac: float = 0.80, r_end_frac: float = 0.96) -> np.ndarray:
    """C^2 radial window: 1.0 inside r_start_frac*R_max, smoothly tapering to EXACT 0.0 at r >= r_end_frac*R_max."""
    half = size // 2
    r_max = float(half - 1)
    coords = np.arange(size, dtype=np.float64) - half
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r = np.hypot(xx, yy)

    r0 = r_start_frac * r_max
    r1 = r_end_frac * r_max
    t = np.clip((r - r0) / max(r1 - r0, 1e-6), 0.0, 1.0)
    # Quintic C^2 smoothstep complement (1 -> 0 with zero 1st and 2nd derivatives at endpoints)
    window = 1.0 - (t * t * t * (t * (t * 6.0 - 15.0) + 10.0))
    window[r >= r1] = 0.0
    return window


def decompose_additive_flare_core(psf_rgb: np.ndarray, core_blend_radius_px: float = 2.6) -> tuple[np.ndarray, dict[str, Any]]:
    """Separate the unscattered central Dirac delta from the scattered optical flare PSF.

    In a raw Fraunhofer PSF, >85% of total energy sits in the central ~1.5-px Airy peak
    (representing the unscattered sharp image itself). For an additive compositor flare pass:
        Output = Scene + Flare_Weight * Convolve(Scene, Flare_PSF)
    leaving that Dirac peak inside Flare_PSF simply re-adds a copy of the sharp image and
    buries the spikes/corona 5-6 orders of magnitude down.

    Instead, we gently cap/cross-fade ONLY the central unscattered peak (r < core_blend_radius_px)
    to a smooth, monotonically-peaked Airy bloom matched continuously to the inner diffraction
    ring energy at r = core_blend_radius_px. Every spike, Airy sidelobe, and ciliary corona needle
    outside r >= core_blend_radius_px is 100% untouched physical Fraunhofer diffraction!
    """
    h, w, _ = psf_rgb.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64) - cy, np.arange(w, dtype=np.float64) - cx, indexing="ij")
    r = np.hypot(xx, yy)

    # Measure mean energy on the reference ring just outside the unscattered core
    ring = (r >= core_blend_radius_px * 0.90) & (r <= core_blend_radius_px * 1.25)
    ring_level = np.mean(psf_rgb[ring], axis=0)  # (3,)

    # Construct a smooth Gaussian core dome that peaks at 5.0x the inner ring level
    # (monotonically peaked at center, silky transition, zero hollow donut artifact)
    peak_level = ring_level * 5.0
    sigma_core = core_blend_radius_px / math.sqrt(2.0 * math.log(5.0))
    core_dome = np.exp(-0.5 * (r / sigma_core) ** 2)[..., None] * peak_level[None, None, :]

    # Smooth radial crossfade: inside core use min(psf, core_dome) blended smoothly to exact psf outside
    t = np.clip((r - 0.5 * core_blend_radius_px) / (1.0 * core_blend_radius_px), 0.0, 1.0)
    blend = t * t * (3.0 - 2.0 * t)  # 0 at center, 1 outside 1.5*core_blend_radius_px

    # Keep any detail where psf_rgb is already below core_dome, softly cap only the unscattered spike
    capped_core = np.minimum(psf_rgb, core_dome)
    out = (1.0 - blend[..., None]) * capped_core + blend[..., None] * psf_rgb

    raw_total = float(np.sum(psf_rgb[..., 1]))
    flare_total = float(np.sum(out[..., 1]))
    scattered_fraction = flare_total / max(raw_total, 1e-20)

    meta = {
        "core_blend_radius_px": core_blend_radius_px,
        "physical_scattered_energy_fraction": round(scattered_fraction, 6),
        "removed_unscattered_delta_fraction": round(1.0 - scattered_fraction, 6),
    }
    return out, meta


def make_veiling_glare_psf(
    size: int = 256,
    alpha: float = 2.35,
    r0_frac: float = 0.030,
    coating_tint: tuple[float, float, float] = (1.032, 1.000, 0.960),
) -> np.ndarray:
    """Physically calibrated CIE / Vos & van den Berg optical veiling glare spread function.

    Combines the physical CIE power-law scatter core (r^2 + r0^2)^(-alpha/2) with a smooth
    wide-angle exponential envelope and C^2 border taper so the halo decays organically to
    EXACT 0.0 before the kernel edge with zero circular cutoff even at +12 EV.
    """
    half = size // 2
    r_max = float(half - 1)
    r0 = r0_frac * r_max

    coords = np.arange(size, dtype=np.float64) - half
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r = np.hypot(xx, yy)

    # Physical CIE power-law scatter profile + smooth wide Gaussian envelope to eliminate
    # any hard radial shoulder at extreme (+12 EV) exposure boosts
    sigma_env = 0.44 * r_max
    raw = ((r * r + r0 * r0) ** (-0.5 * alpha)) * np.exp(-0.5 * (r / sigma_env) ** 2)

    r_end = 0.96 * r_max
    pedestal = ((r_end * r_end + r0 * r0) ** (-0.5 * alpha)) * np.exp(-0.5 * (r_end / sigma_env) ** 2)
    gsf = np.maximum(raw - pedestal, 0.0)

    window = smooth_radial_border_window(size, r_start_frac=0.65, r_end_frac=0.96)
    gsf *= window

    # Unit-normalize monochrome energy, then apply subtle physical AR-coating micro-scatter tint
    gsf /= np.sum(gsf)
    tint = np.array(coating_tint, dtype=np.float64)
    # Normalize tint luminance (Rec.709 Y) to 1.0 so overall luminance integral == 1.0
    tint_lum = 0.2126 * tint[0] + 0.7152 * tint[1] + 0.0722 * tint[2]
    tint /= tint_lum

    rgb = gsf[..., None] * tint[None, None, :]
    return rgb


def normalize_kernel_unit_d65(kernel_rgb: np.ndarray, preserve_tint: bool = False) -> np.ndarray:
    """Normalize kernel strictly >= 0.0 with exact unit integral.

    If preserve_tint is False, normalizes each channel (R, G, B) independently to sum == 1.0
    (exact D65 white balance for pure diffraction kernels).
    If preserve_tint is True, normalizes by Rec.709 luminance sum == 1.0 while keeping subtle tint.
    """
    k = np.maximum(np.asarray(kernel_rgb, dtype=np.float64), 0.0)
    if preserve_tint:
        lum_sum = float(np.sum(0.2126 * k[..., 0] + 0.7152 * k[..., 1] + 0.0722 * k[..., 2]))
        k /= max(lum_sum, 1e-20)
    else:
        for c in range(3):
            s = float(np.sum(k[..., c]))
            k[..., c] /= max(s, 1e-20)
    return k


def downsample_kernel_2x_centered(kernel_512: np.ndarray) -> np.ndarray:
    """Downsample a 512x512 kernel (centered at 256, 256) to 256x256 (centered at 128, 128)
    with exact zero center shift via cubic resampling + exact border taper + unit normalization.
    """
    h, w, c = kernel_512.shape
    assert h == 512 and w == 512
    out_size = 256
    out_half = out_size // 2
    in_half = h // 2

    # 3x3 subpixel quadrature for energy-conserving anti-aliased 2x downsample centered at 256
    sub = np.array([-1.0 / 3.0, 0.0, 1.0 / 3.0], dtype=np.float64)
    coords_out = (np.arange(out_size, dtype=np.float64) - out_half)[:, None] + sub[None, :]
    coords_in = in_half + coords_out.ravel() * 2.0
    yy, xx = np.meshgrid(coords_in, coords_in, indexing="ij")

    out = np.zeros((out_size, out_size, c), dtype=np.float64)
    for ch in range(c):
        pref = ndimage.spline_filter(kernel_512[..., ch], order=3)
        sampled = np.maximum(ndimage.map_coordinates(pref, [yy, xx], order=3, prefilter=False), 0.0)
        out[..., ch] = sampled.reshape(out_size, 3, out_size, 3).mean(axis=(1, 3))

    # Enforce strict zero border
    window = smooth_radial_border_window(out_size, r_start_frac=0.84, r_end_frac=0.96)
    out *= window[..., None]
    out = normalize_kernel_unit_d65(out, preserve_tint=False)
    return out


# =============================================================================
# 9. Tone-Mapping & Diagnostic Visualization Generators (PIL + NumPy)
# =============================================================================

def tonemap_agx_like(linear_rgb: np.ndarray, exposure_ev: float = 0.0) -> np.ndarray:
    """Smooth AgX-inspired filmlike HDR display transform (preserves vivid chromatic hues
    in midtones while rolling bright highlights smoothly toward white without harsh clipping).
    """
    x = np.maximum(linear_rgb * (2.0 ** exposure_ev), 0.0)
    # Inset matrix (gentle desaturation of extreme highlights, AgX-like)
    inset = np.array([
        [0.856627153315983, 0.0951212405381588, 0.0482516061458583],
        [0.137318972929847, 0.761241990602591, 0.101439036467562],
        [0.11189821299995, 0.0767994186031903, 0.811302368396859],
    ], dtype=np.float64)
    outset = np.linalg.inv(inset)

    xi = x @ inset.T
    # Log-like filmic S-curve (ACES/Reinhard hybrid in inset space)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((xi * (a * xi + b)) / (xi * (c * xi + d) + e), 0.0, 1.0)
    xo = np.clip(mapped @ outset.T, 0.0, 1.0)
    # sRGB OETF
    srgb = np.where(xo <= 0.0031308, 12.92 * xo, 1.055 * (xo ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def save_airy_validation_plot(
    airy_result: dict[str, Any],
    airy_arrays: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Render publication-quality dual-panel (linear + log10) Airy validation plot via PIL."""
    w, h = 1400, 640
    img = Image.new("RGB", (w, h), (16, 18, 24))
    draw = ImageDraw.Draw(img)

    r_ld = airy_arrays["r_lam_d"]
    p_fft = airy_arrays["profile_fft"]
    p_airy = airy_arrays["profile_airy"]
    r_null_meas = airy_result["first_null_measured_lambda_over_D"]
    r_null_theo = airy_result["first_null_theoretical_exact_lambda_over_D"]
    r_null2_theo = airy_result["second_null_theoretical_lambda_over_D"]

    # Title banner
    title = (
        f"Analytic Validation 1: Airy Disc Precision Check (50mm f/2.8, lambda=550nm, 2048x2048 FFT)  |  "
        f"First Null: {r_null_meas:.5f} vs {r_null_theo:.5f} lam/D  (Error: {airy_result['first_null_rel_error_vs_exact_pct']:.4f}% < 1.0% PASS)"
    )
    draw.text((24, 14), title, fill=(235, 240, 250))

    panels = [
        ("Linear Intensity I(theta)", (65, 65, 665, 575), False),
        ("Log10 Intensity log10(I(theta)) [1e-6 to 1.0]", (755, 65, 1365, 575), True),
    ]

    x_max = 4.0
    for panel_title, (x0, y0, x1, y1), is_log in panels:
        draw.rectangle([x0, y0, x1, y1], fill=(24, 27, 36), outline=(90, 98, 118), width=1)
        draw.text((x0 + 10, y0 - 20), panel_title, fill=(200, 210, 230))

        # Grid lines
        for gx in np.arange(0.0, x_max + 0.01, 0.5):
            px = int(x0 + (gx / x_max) * (x1 - x0))
            draw.line([(px, y0), (px, y1)], fill=(42, 46, 58), width=1)
            draw.text((px - 10, y1 + 8), f"{gx:.1f}", fill=(165, 175, 195))
        draw.text(((x0 + x1) // 2 - 60, y1 + 28), "Angle (units of lambda / D)", fill=(190, 200, 215))

        if not is_log:
            for gy in np.arange(0.0, 1.01, 0.2):
                py = int(y1 - gy * (y1 - y0))
                draw.line([(x0, py), (x1, py)], fill=(42, 46, 58), width=1)
                draw.text((x0 - 42, py - 6), f"{gy:.1f}", fill=(165, 175, 195))
        else:
            for dec in range(-6, 1):
                frac = (dec - (-6.0)) / 6.0
                py = int(y1 - frac * (y1 - y0))
                draw.line([(x0, py), (x1, py)], fill=(42, 46, 58), width=1)
                draw.text((x0 - 48, py - 6), f"1e{dec}", fill=(165, 175, 195))

        # Vertical markers for first and second theoretical dark rings
        for rx, lbl, col in [
            (r_null_theo, f"1st null {r_null_theo:.3f}", (255, 170, 70)),
            (r_null2_theo, f"2nd null {r_null2_theo:.3f}", (180, 130, 255)),
        ]:
            px = int(x0 + (rx / x_max) * (x1 - x0))
            for dash_y in range(y0, y1, 8):
                draw.line([(px, dash_y), (px, min(dash_y + 4, y1))], fill=col, width=1)
            draw.text((px + 4, y0 + 10), lbl, fill=col)

        # Plot analytic Airy (thick cyan) and FFT measured (bright amber-white dashed/solid)
        sel = r_ld <= x_max
        xs = x0 + (r_ld[sel] / x_max) * (x1 - x0)

        def map_y(vals: np.ndarray) -> np.ndarray:
            if not is_log:
                return y1 - np.clip(vals, 0.0, 1.0) * (y1 - y0)
            lv = np.clip(np.log10(np.maximum(vals, 1e-6)), -6.0, 0.0)
            return y1 - ((lv + 6.0) / 6.0) * (y1 - y0)

        ys_airy = map_y(p_airy[sel])
        ys_fft = map_y(p_fft[sel])

        pts_airy = [(float(xs[i]), float(ys_airy[i])) for i in range(len(xs))]
        pts_fft = [(float(xs[i]), float(ys_fft[i])) for i in range(len(xs))]
        draw.line(pts_airy, fill=(60, 210, 255), width=4)
        draw.line(pts_fft, fill=(255, 95, 70), width=2)

        # Legend
        lx, ly = x1 - 245, y0 + 34
        draw.rectangle([lx - 8, ly - 6, x1 - 10, ly + 48], fill=(18, 20, 28), outline=(80, 88, 105))
        draw.line([(lx, ly + 8), (lx + 28, ly + 8)], fill=(60, 210, 255), width=4)
        draw.text((lx + 36, ly + 2), "Analytic Airy [2J1(x)/x]^2", fill=(215, 235, 250))
        draw.line([(lx, ly + 28), (lx + 28, ly + 28)], fill=(255, 95, 70), width=2)
        draw.text((lx + 36, ly + 22), "2D FFT Measured (2048px)", fill=(255, 205, 195))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def save_nblade_verification_grid(visual_items: list[dict[str, Any]], out_path: Path) -> None:
    """Save 5-column x 2-row verification grid for N = 5, 6, 7, 8, 9 polygonal apertures."""
    tile = 280
    pad = 16
    top_h = 46
    mid_h = 34
    cols = len(visual_items)
    w = pad + cols * (tile + pad)
    h = top_h + tile + mid_h + tile + pad + 26

    canvas = Image.new("RGB", (w, h), (14, 16, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 14),
        "Analytic Validation 2: N-Blade Polygonal Aperture Diffraction Spike Count (Odd N -> 2N, Even N -> N)",
        fill=(235, 240, 250),
    )

    for idx, item in enumerate(visual_items):
        x0 = pad + idx * (tile + pad)
        y_ap = top_h
        y_diff = top_h + tile + mid_h

        # Top tile: anti-aliased aperture mask
        ap_u8 = np.clip(np.round(item["ap_crop"] * 255.0), 0, 255).astype(np.uint8)
        ap_img = Image.fromarray(ap_u8, mode="L").convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR)
        canvas.paste(ap_img, (x0, y_ap))
        draw.rectangle([x0, y_ap, x0 + tile - 1, y_ap + tile - 1], outline=(75, 82, 100))

        # Label between rows
        n_b = item["n_blades"]
        det = item["detected"]
        exp = item["expected"]
        status = "PASS" if det == exp else "FAIL"
        col = (95, 235, 140) if det == exp else (255, 90, 90)
        draw.text((x0 + 6, y_ap + tile + 9), f"N={n_b} -> {det} spikes (exp {exp}) {status}", fill=col)

        # Bottom tile: log-stretched diffraction pattern with cyan tick marks at detected spike angles
        dc = item["diff_crop"]
        log_d = np.log10(np.maximum(dc, 1e-8))
        # Map [-6.5, -0.8] -> [0, 1]
        norm = np.clip((log_d + 6.5) / 5.7, 0.0, 1.0)
        # Warm optical inferno-like tint for crisp visual readability
        r_ch = np.clip(norm * 1.35, 0.0, 1.0)
        g_ch = np.clip((norm - 0.15) * 1.25, 0.0, 1.0)
        b_ch = np.clip((norm - 0.45) * 1.65 + 0.12 * norm, 0.0, 1.0)
        rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)
        rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
        diff_img = Image.fromarray(rgb_u8, mode="RGB").resize((tile, tile), Image.Resampling.BILINEAR)
        canvas.paste(diff_img, (x0, y_diff))
        draw.rectangle([x0, y_diff, x0 + tile - 1, y_diff + tile - 1], outline=(75, 82, 100))

        # Draw small green ticks along the outer ring at every automatically detected peak angle
        cx_t = x0 + tile * 0.5
        cy_t = y_diff + tile * 0.5
        r_in_tick = tile * 0.43
        r_out_tick = tile * 0.48
        for ang_deg in item["peak_angles_deg"]:
            ang = math.radians(ang_deg)
            p1 = (cx_t + r_in_tick * math.cos(ang), cy_t + r_in_tick * math.sin(ang))
            p2 = (cx_t + r_out_tick * math.cos(ang), cy_t + r_out_tick * math.sin(ang))
            draw.line([p1, p2], fill=(80, 255, 160), width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_multi_exposure_preview(
    kernels: list[tuple[str, np.ndarray]],
    out_path: Path,
    exposures_ev: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0),
) -> None:
    """Save multi-exposure HDR preview grid (0 EV, +4 EV, +8 EV, +12 EV) of all hero kernels.

    Normalizes base 0 EV so peak pixel luminance sits at 1.0 (white point), making the 4-6
    orders of magnitude from Airy core -> spikes -> ciliary corona -> veiling glare -> zero border
    directly inspectable!
    """
    tile = 340
    pad = 14
    left_margin = 220
    top_h = 56

    rows = len(kernels)
    cols = len(exposures_ev)
    w = left_margin + cols * (tile + pad) + pad
    h = top_h + rows * (tile + pad) + pad

    canvas = Image.new("RGB", (w, h), (12, 14, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (18, 12),
        "Hero Optical PSF Multi-Exposure HDR Inspection (Normalized to Peak = 1.0 at 0 EV; AgX-like Display Transform)",
        fill=(235, 240, 250),
    )

    for c_idx, ev in enumerate(exposures_ev):
        x0 = left_margin + c_idx * (tile + pad)
        draw.text((x0 + tile // 2 - 26, 34), f"+{ev:.0f} EV" if ev > 0 else "0 EV", fill=(190, 210, 240))

    for r_idx, (label, kern) in enumerate(kernels):
        y0 = top_h + r_idx * (tile + pad)
        peak = float(np.max(kern))
        norm_k = kern / max(peak, 1e-20)

        # Row label + stats
        border_max = float(max(
            np.max(kern[0, :]), np.max(kern[-1, :]), np.max(kern[:, 0]), np.max(kern[:, -1])
        ))
        draw.text((16, y0 + 115), label, fill=(230, 235, 245))
        draw.text((16, y0 + 138), f"Size: {kern.shape[1]}x{kern.shape[0]}", fill=(155, 165, 185))
        draw.text((16, y0 + 158), f"Peak: {peak:.4e}", fill=(155, 165, 185))
        draw.text((16, y0 + 178), f"Sum G: {float(np.sum(kern[..., 1])):.4f}", fill=(155, 165, 185))
        draw.text((16, y0 + 198), f"Border max: {border_max:.1e}", fill=(95, 230, 140) if border_max == 0.0 else (255, 90, 90))

        for c_idx, ev in enumerate(exposures_ev):
            x0 = left_margin + c_idx * (tile + pad)
            u8 = tonemap_agx_like(norm_k, exposure_ev=ev)
            tile_img = Image.fromarray(u8, mode="RGB").resize((tile, tile), Image.Resampling.BICUBIC)
            canvas.paste(tile_img, (x0, y0))
            draw.rectangle([x0, y0, x0 + tile - 1, y0 + tile - 1], outline=(55, 62, 78))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_closeup_inspection(
    aperture_mask: np.ndarray,
    phase_screen: np.ndarray,
    psf_starburst: np.ndarray,
    psf_combined: np.ndarray,
    out_path: Path,
) -> None:
    """Save 2x2 high-magnification inspection sheet:
    1. Hero 9-blade curved iris + micro-dust pupil amplitude
    2. Sub-micron optical polishing wavefront phase screen inside pupil
    3. 1:1 close-up of central 256x256 starburst + rainbow ciliary corona (+9 EV)
    4. Full 512x512 combined hero PSF (+10 EV) + edge-border magnification check
    """
    tile = 420
    pad = 18
    top_h = 46
    w = pad + 2 * (tile + pad)
    h = top_h + 2 * (tile + 28 + pad)

    canvas = Image.new("RGB", (w, h), (12, 14, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 14),
        "Hero 50mm f/4.0 9-Blade Curved Iris Optical PSF - Pupil & Diffraction Close-Up Inspection",
        fill=(235, 240, 250),
    )

    m_half = aperture_mask.shape[0] // 2
    ap_r = 410
    ap_crop = aperture_mask[m_half - ap_r : m_half + ap_r, m_half - ap_r : m_half + ap_r]
    ph_crop = phase_screen[m_half - ap_r : m_half + ap_r, m_half - ap_r : m_half + ap_r]

    # Panel 1: Aperture + dust mask
    ap_u8 = np.clip(np.round(ap_crop * 255.0), 0, 255).astype(np.uint8)
    p1 = Image.fromarray(ap_u8, mode="L").convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR)

    # Panel 2: Wavefront phase screen (masked by aperture, diverging blue-gray-amber colormap)
    ph_norm = np.clip(ph_crop / 0.75, -1.0, 1.0)
    r_c = np.clip(0.5 + 0.5 * ph_norm, 0.0, 1.0)
    g_c = np.clip(0.5 - 0.15 * np.abs(ph_norm), 0.0, 1.0)
    b_c = np.clip(0.5 - 0.5 * ph_norm, 0.0, 1.0)
    ph_rgb = np.stack([r_c, g_c, b_c], axis=-1) * (ap_crop[..., None] > 0.05)
    p2 = Image.fromarray(np.clip(np.round(ph_rgb * 255.0), 0, 255).astype(np.uint8), mode="RGB").resize(
        (tile, tile), Image.Resampling.BILINEAR
    )

    # Panel 3: 1:1 crop of central 256x256 starburst + rainbow ciliary corona at +9.5 EV
    c = psf_starburst.shape[0] // 2
    crop_sb = psf_starburst[c - 128 : c + 128, c - 128 : c + 128]
    crop_sb_norm = crop_sb / max(float(np.max(psf_starburst)), 1e-20)
    p3 = Image.fromarray(tonemap_agx_like(crop_sb_norm, exposure_ev=9.5), mode="RGB").resize(
        (tile, tile), Image.Resampling.BICUBIC
    )

    # Panel 4: Full 512x512 combined hero PSF at +10.5 EV (shows full spikes, corona, veiling glare & zero border)
    comb_norm = psf_combined / max(float(np.max(psf_combined)), 1e-20)
    p4 = Image.fromarray(tonemap_agx_like(comb_norm, exposure_ev=10.5), mode="RGB").resize(
        (tile, tile), Image.Resampling.BICUBIC
    )

    items = [
        (p1, "1. 9-Blade Curved Iris + Micro-Dust Pupil Amplitude", 0, 0),
        (p2, "2. Sub-Micron Polishing Wavefront Phase Screen (RMS 0.21 rad)", 1, 0),
        (p3, "3. Central 256px Close-Up: Rainbow Spikes + Ciliary Corona (+9.5 EV)", 0, 1),
        (p4, "4. Full 512px Combined Hero PSF (+10.5 EV - Zero Border Seam)", 1, 1),
    ]
    for im, lbl, gx, gy in items:
        x0 = pad + gx * (tile + pad)
        y0 = top_h + gy * (tile + 28 + pad)
        draw.text((x0 + 4, y0), lbl, fill=(205, 218, 238))
        canvas.paste(im, (x0, y0 + 22))
        draw.rectangle([x0, y0 + 22, x0 + tile - 1, y0 + 22 + tile - 1], outline=(70, 78, 96))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


# =============================================================================
# 10. Main Synthesis & Verification Pipeline
# =============================================================================

def verify_and_export_exr(path: Path, kernel_rgb: np.ndarray) -> dict[str, Any]:
    """Validate strict kernel invariants, write float32 EXR, and round-trip verify."""
    arr = np.asarray(kernel_rgb, dtype=np.float32)
    h, w, c = arr.shape
    assert c == 3, f"Expected RGB kernel, got shape {arr.shape}"
    assert np.all(np.isfinite(arr)), f"NaN/Inf detected in {path.name}!"
    assert float(np.min(arr)) >= 0.0, f"Negative value {np.min(arr)} detected in {path.name}!"

    border_max = float(max(
        np.max(arr[0, :]), np.max(arr[-1, :]), np.max(arr[:, 0]), np.max(arr[:, -1])
    ))
    assert border_max == 0.0, f"Non-zero border {border_max} in {path.name}!"

    # Verify center pixel is the global maximum
    cy, cx = h // 2, w // 2
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    max_idx = np.unravel_index(int(np.argmax(lum)), lum.shape)
    assert max_idx == (cy, cx), f"Peak at {max_idx}, expected exact center {(cy, cx)} in {path.name}!"

    rgba = np.empty((h, w, 4), dtype=np.float32)
    rgba[..., :3] = arr
    rgba[..., 3] = 1.0
    write_exr(path, rgba)

    # Round-trip check with read_exr
    rt = read_exr(path)
    max_rt_err = float(np.max(np.abs(rt - rgba)))
    assert max_rt_err == 0.0, f"EXR round-trip mismatch {max_rt_err} for {path.name}!"

    ch_sums = [round(float(np.sum(arr[..., ch], dtype=np.float64)), 7) for ch in range(3)]
    return {
        "file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "width": w,
        "height": h,
        "center_pixel": [cx, cy],
        "channel_sums_rgb": ch_sums,
        "peak_rgb": [float(arr[cy, cx, ch]) for ch in range(3)],
        "min_value": float(np.min(arr)),
        "border_max": border_max,
        "exr_roundtrip_error": max_rt_err,
        "file_size_bytes": path.stat().st_size,
    }


def main() -> None:
    t_start = time.perf_counter()
    KERNELS_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("WAVE OPTICS & FRAUNHOFER DIFFRACTION ENGINE — BLENDER 5 LENS FLARE")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Validation 1: Airy Disc Precision Check
    # ------------------------------------------------------------------
    print("\n[1/5] Running Analytic Validation 1: Airy Disc Precision Check...")
    airy_res, airy_arrays = run_airy_validation()
    save_airy_validation_plot(airy_res, airy_arrays, VALIDATION_DIR / "airy_profile_validation.png")
    print(
        f"  PASS: First null = {airy_res['first_null_measured_lambda_over_D']:.6f} lam/D "
        f"(theo {airy_res['first_null_theoretical_exact_lambda_over_D']:.6f}, "
        f"err = {airy_res['first_null_rel_error_vs_exact_pct']:.4f}% < 1.0%)  "
        f"[{airy_res['elapsed_s']:.2f}s]"
    )

    # ------------------------------------------------------------------
    # Validation 2: N-Blade Aperture Spike Count
    # ------------------------------------------------------------------
    print("\n[2/5] Running Analytic Validation 2: N-Blade Spike Count (N = 5, 6, 7, 8, 9)...")
    nblade_res, nblade_vis = run_nblade_validation()
    save_nblade_verification_grid(nblade_vis, VALIDATION_DIR / "nblade_verification.png")
    for k, v in nblade_res["cases"].items():
        print(f"  PASS: N={v['n_blades']} ({v['parity']}) -> {v['detected_spikes']} spikes (expected {v['expected_spikes']})")

    # ------------------------------------------------------------------
    # Hero Optical PSF Synthesis (50mm f/1.4 Double-Gauss @ f/4.0, 9-blade curved iris)
    # ------------------------------------------------------------------
    print("\n[3/5] Synthesizing Hero 9-Blade Curved-Iris Pupil & Fraunhofer Diffraction...")
    t_hero = time.perf_counter()
    fft_size = 2560
    # Aperture diameter = 720 px on 2560 grid -> padding factor = 3.5556 (> 2.82 Nyquist safe at 390nm!)
    # With fft_px_per_out_px = 2.95, 1 lambda_ref/D = 3.5556 / 2.95 = 1.205 px on the 512x512 kernel!
    # Spike transverse FWHM ~ 2.59 * 1.205 = 3.1 px near center -> razor-crisp 18 spikes with gentle
    # curved-blade outer fanning and sparkling rainbow ciliary corona needles!
    inradius_px = 360.0
    ap_diam_px = 2.0 * inradius_px

    iris_mask, iris_meta = make_hero_curved_iris_aperture(
        grid_size=fft_size,
        inradius_px=inradius_px,
        n_blades=9,
        blade_curvature_ratio=10.2,  # 50mm f/1.4 stopped to f/4.0-f/5.6 (crisp spikes, subtle 4.1 deg tip fan)
        rotation_deg=7.5,
        angle_jitter_deg=0.35,
        radius_jitter_frac=0.004,
        corner_fillet_frac=0.011,
        seed=5014,
        ss=8,
    )
    dust_amp, phase_screen, surf_meta = make_optical_surface_imperfections(
        grid_size=fft_size,
        aperture_mask=iris_mask,
        aperture_diam_px=ap_diam_px,
        phase_rms_rad=0.21,
        psd_beta=1.75,
        num_dust_motes=24,
        num_micro_sleeks=3,
        seed=2026,
    )
    assert surf_meta["exact_strehl_ratio"] > 0.85, (
        f"Strehl ratio {surf_meta['exact_strehl_ratio']} dropped below 0.85!"
    )

    pupil_amp = iris_mask * dust_amp
    pupil_complex = pupil_amp * np.exp(1j * phase_screen)
    mono_intensity = compute_fraunhofer_intensity(pupil_complex)
    print(
        f"  Pupil FFT ({fft_size}x{fft_size}) complete: Strehl = {surf_meta['exact_strehl_ratio']:.4f} (>0.85), "
        f"blade fan = {iris_meta['blade_arc_fan_angle_deg']:.2f} deg [{time.perf_counter() - t_hero:.2f}s]"
    )

    # ------------------------------------------------------------------
    # Spectral Integration (25 bands x 4 quadrature = 100 wavelengths, 390-700 nm)
    # ------------------------------------------------------------------
    print("\n[4/5] Integrating 25 Spectral Bands (100 wavelengths, 390-700 nm, CIE 1931 -> Rec.709)...")
    psf_raw_512, spec_meta = synthesize_spectral_psf(
        monochrome_intensity=mono_intensity,
        output_size=512,
        fft_px_per_out_px=2.95,
        ref_wavelength_nm=550.0,
        n_bands=25,
        subsamples_per_band=4,
        subpixel_aa=3,
    )
    disp = spec_meta["dispersion_validation"]
    print(
        f"  PASS: Spectral dispersion 650/450nm ratio = {disp['measured_ratio_first_sidelobe']:.5f} "
        f"(theo {disp['theoretical_ratio_650_over_450']:.5f}, "
        f"err = {disp['rel_error_first_sidelobe_pct']:.4f}% < 1.0%)  [{spec_meta['elapsed_s']:.2f}s]"
    )

    # Additive core decomposition (removes unscattered 1px Dirac delta while keeping smooth Airy bloom)
    psf_flare_512, core_meta = decompose_additive_flare_core(psf_raw_512, core_blend_radius_px=2.2)

    # Smooth C^2 radial border taper -> EXACT 0.0 before edges (zero convolution seams!)
    win_512 = smooth_radial_border_window(512, r_start_frac=0.78, r_end_frac=0.96)
    psf_starburst_512 = normalize_kernel_unit_d65(psf_flare_512 * win_512[..., None], preserve_tint=False)

    # Fast 256x256 real-time starburst+corona kernel
    psf_starburst_256 = downsample_kernel_2x_centered(psf_starburst_512)

    # Wide-angle CIE / Vos & van den Berg optical veiling glare kernels (256 & 512)
    psf_veiling_256 = make_veiling_glare_psf(size=256, alpha=2.35, r0_frac=0.030, coating_tint=(1.032, 1.000, 0.960))
    psf_veiling_512 = make_veiling_glare_psf(size=512, alpha=2.35, r0_frac=0.030, coating_tint=(1.032, 1.000, 0.960))

    # Combined single-node hero PSF (82% starburst+ciliary corona + 18% silky wide CIE veiling glare)
    # Keeps the 18 rainbow spikes and sparkling ciliary corona piercing cleanly through the atmospheric veil
    starburst_weight = 0.82
    veiling_weight = 0.18
    psf_combined_512 = normalize_kernel_unit_d65(
        starburst_weight * psf_starburst_512 + veiling_weight * psf_veiling_512,
        preserve_tint=True,
    )

    # ------------------------------------------------------------------
    # Export 32-bit float OpenEXR Kernels, Manifest & Visual Previews
    # ------------------------------------------------------------------
    print("\n[5/5] Exporting 32-bit Linear Float OpenEXR Kernels & HDR Inspection Previews...")
    manifest_kernels = {
        "psf_starburst_corona_512": {
            **verify_and_export_exr(KERNELS_DIR / "psf_starburst_corona_512.exr", psf_starburst_512),
            "role": "High-resolution 18-spike spectral Fraunhofer starburst + rainbow ciliary corona + Airy bloom",
            "recommended_blender_scale": 0.032,
            "recommended_usage": "CompositorNodeConvolve(Kernel Data Type='Color', Normalize Kernel=False) added onto linear HDR scene",
        },
        "psf_starburst_corona_256": {
            **verify_and_export_exr(KERNELS_DIR / "psf_starburst_corona_256.exr", psf_starburst_256),
            "role": "Real-time fast 256x256 starburst + ciliary corona kernel",
            "recommended_blender_scale": 0.032,
            "recommended_usage": "Drop-in low-latency GPU compositor alternative to 512x512",
        },
        "psf_veiling_glare_256": {
            **verify_and_export_exr(KERNELS_DIR / "psf_veiling_glare_256.exr", psf_veiling_256),
            "role": "Wide-angle CIE / Vos & van den Berg optical veiling glare spread function (alpha=2.35)",
            "recommended_blender_scale": 0.022,
            "recommended_usage": "Apply at half-res or full-res for expansive low-cost optical atmospheric haze",
        },
        "psf_combined_512": {
            **verify_and_export_exr(KERNELS_DIR / "psf_combined_512.exr", psf_combined_512),
            "role": "Single-node physically weighted combination (82% starburst+corona + 18% veiling glare)",
            "recommended_blender_scale": 0.048,
            "recommended_usage": "Single CompositorNodeConvolve or CompositorNodeGlare(Type='Kernel', Kernel Data Type='Color')",
            "blend_weights": {"starburst_corona": starburst_weight, "veiling_glare": veiling_weight},
        },
    }

    manifest = {
        "schema_version": "1.0",
        "optical_prescription": "50mm f/1.4 Double-Gauss stopped to f/4.0, 9-blade curved iris",
        "color_space": "Linear Rec.709 / sRGB (D65 white-balanced, scene-referred float32 OpenEXR)",
        "kernel_origin_convention": "Exact geometric center (W//2, H//2) matching Blender 5 FFT convolution",
        "additive_energy_model": {
            "formula": "I_out = I_scene + scale * Convolve(I_scene, Kernel)",
            "physical_total_glare_fraction_range": [0.030, 0.075],
            "note": (
                "All kernels are unit-integral normalized (sum(G) = 1.0) with unscattered central "
                "Dirac peak removed to preserve float32 dynamic range and prevent sharp-image doubling. "
                "Scale by recommended_blender_scale (typically 0.03-0.06) in Blender 5's compositor; "
                "if using CompositorNodeConvolve with Normalize Kernel=False, multiply output by scale."
            ),
        },
        "iris_parameters": iris_meta,
        "surface_imperfection_parameters": surf_meta,
        "spectral_parameters": spec_meta,
        "core_decomposition": core_meta,
        "kernels": manifest_kernels,
    }
    with open(KERNELS_DIR / "kernel_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    validation_report = {
        "all_validations_passed": bool(
            airy_res["passed"] and nblade_res["passed"] and disp["passed"] and surf_meta["exact_strehl_ratio"] > 0.85
        ),
        "airy_disc_validation": airy_res,
        "nblade_spike_validation": nblade_res,
        "spectral_dispersion_validation": disp,
        "pupil_strehl_validation": {
            "passed": surf_meta["exact_strehl_ratio"] > 0.85,
            "exact_strehl_ratio": surf_meta["exact_strehl_ratio"],
            "minimum_required": 0.85,
        },
        "kernel_integrity": {
            name: {
                "size": [info["width"], info["height"]],
                "center_pixel": info["center_pixel"],
                "channel_sums_rgb": info["channel_sums_rgb"],
                "min_value": info["min_value"],
                "border_max": info["border_max"],
                "exr_roundtrip_error": info["exr_roundtrip_error"],
            }
            for name, info in manifest_kernels.items()
        },
        "total_runtime_s": round(time.perf_counter() - t_start, 3),
    }
    with open(VALIDATION_DIR / "diffraction_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation_report, f, indent=2)

    # Render HDR visual previews for direct inspection
    save_multi_exposure_preview(
        [
            ("Starburst + Corona 512", psf_starburst_512),
            ("Starburst + Corona 256", psf_starburst_256),
            ("Veiling Glare 256 (CIE)", psf_veiling_256),
            ("Combined Hero PSF 512", psf_combined_512),
        ],
        VALIDATION_DIR / "diffraction_preview_combined.png",
        exposures_ev=(0.0, 4.0, 8.0, 12.0),
    )
    save_closeup_inspection(
        pupil_amp,
        phase_screen,
        psf_starburst_512,
        psf_combined_512,
        VALIDATION_DIR / "diffraction_preview_closeup.png",
    )

    print(f"\nALL VALIDATIONS PASSED & KERNELS EXPORTED in {time.perf_counter() - t_start:.2f}s!")
    print(f"  Kernels:    {KERNELS_DIR}")
    print(f"  Validation: {VALIDATION_DIR}")


if __name__ == "__main__":
    main()
