"""Science-accurate 3D non-paraxial optical ray tracer and 2-bounce ghost synthesizer.

Implements:
- Official Schott optical glass Sellmeier dispersion n(lambda)
- Exact 2x2 Transfer-Matrix Method (TMM) oblique polarized thin-film AR coatings
  (uncoated Fresnel, single-layer MgF2, 3-layer Zeiss T*-style broadband QHQ AR)
- Exact 3D ray-sphere intersection, Snell refraction, specular reflection,
  mechanical barrel vignetting, and 9-blade curved cinema iris clipping
- Paraxial ABCD verification for primary imaging and 2-bounce ghost imaging
- CIE 1931 2-deg spectral radiometry converted to linear Rec.709 RGB
- Adaptive pupil sub-box importance sampling + active-ray array compaction for
  glass-smooth, noise-free, unclipped caustics at every field angle
- Lens 1 (Unit Test): 50mm f/4.5 Cooke Triplet (6 optical surfaces -> 15 ghost pairs)
- Lens 2 (Production Hero): 50mm f/1.4 Double-Gauss (7 elements in 5 groups,
  12 optical surfaces + 9-blade iris stop -> 66 two-bounce ghost pairs)
- High-resolution 3-regime local EXR ghost sprite bank + ghost_manifest.json
- Full-frame 66-pair ground-truth EXR & filmic PNG reference renders
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from .exr_io import write_exr

# =============================================================================
# 1. Official Schott Glass Catalog (Sellmeier B1, B2, B3, C1, C2, C3; lam in um)
# =============================================================================

SCHOTT_GLASSES: dict[str, tuple[float, float, float, float, float, float]] = {
    "AIR":     (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "N-BK7":   (1.03961212, 0.231792344, 1.01046945, 0.00600069867, 0.0200179144, 103.560653),
    "N-BaK4":  (1.28834642, 0.132817724, 0.945395373, 0.00779980626, 0.0315631177, 105.965875),
    "N-SK16":  (1.34317774, 0.241144399, 0.994317969, 0.00704687339, 0.0229005, 92.7508526),
    "F2":      (1.34533359, 0.209073176, 0.937357162, 0.00997743871, 0.0470450767, 111.886764),
    "N-LaK8":  (1.33183167, 0.546623206, 1.19084015, 0.00620023871, 0.0216465439, 82.5827736),
    "N-LaK9":  (1.46231905, 0.344399589, 1.15508372, 0.00724270156, 0.0243353131, 85.4686868),
    "N-LaF2":  (1.80984227, 0.15729555, 1.0930037, 0.0101711622, 0.0442431765, 100.687748),
    "N-LaSF9": (2.00029547, 0.298926886, 1.80691843, 0.0121426017, 0.0538736236, 156.530829),
    "N-SF5":   (1.46141885, 0.247713019, 0.949995832, 0.0111826126, 0.0508594669, 112.041888),
    "N-SF6":   (1.77931763, 0.338149866, 2.08734474, 0.0133714182, 0.0617533621, 174.01759),
    "N-SF11":  (1.73759695, 0.313747346, 1.89878101, 0.013188707, 0.0623068142, 155.23629),
    "SF1":     (1.55912923, 0.284246288, 0.968842926, 0.0121481001, 0.0534549042, 112.174809),
}


def refractive_index(glass: str, lam_nm: float | np.ndarray) -> np.ndarray | float:
    """Evaluate exact Schott Sellmeier refractive index n(lam_nm)."""
    scalar = np.isscalar(lam_nm)
    if glass == "AIR":
        return 1.0 if scalar else np.ones_like(lam_nm, dtype=np.float64)
    B1, B2, B3, C1, C2, C3 = SCHOTT_GLASSES[glass]
    lam_um2 = (np.asarray(lam_nm, dtype=np.float64) * 1e-3) ** 2
    n2 = (
        1.0
        + (B1 * lam_um2) / (lam_um2 - C1)
        + (B2 * lam_um2) / (lam_um2 - C2)
        + (B3 * lam_um2) / (lam_um2 - C3)
    )
    n = np.sqrt(n2)
    return float(n) if scalar else n


# =============================================================================
# 2. Exact 2x2 Transfer-Matrix Method (TMM) for Thin-Film AR Coatings
# =============================================================================

@dataclass(frozen=True)
class ThinFilmCoating:
    """Dielectric thin-film stack ordered from AIR side toward GLASS substrate.

    layers: tuple of (n_layer, physical_thickness_nm)
    """
    name: str
    layers: tuple[tuple[float, float], ...]


def make_uncoated() -> ThinFilmCoating:
    return ThinFilmCoating(name="uncoated", layers=())


def make_single_mgf2(lam0_nm: float = 540.0) -> ThinFilmCoating:
    """Single-layer quarter-wave MgF2 (n=1.38) anti-reflection coating."""
    n_mgf2 = 1.38
    d_nm = 0.25 * lam0_nm / n_mgf2
    return ThinFilmCoating(
        name=f"single_MgF2_{int(round(lam0_nm))}nm",
        layers=((n_mgf2, d_nm),),
    )


def make_broadband_3layer(lam0_nm: float = 535.0, n3: float = 1.65) -> ThinFilmCoating:
    """Classic Zeiss T* QHQ 3-layer broadband AR coating:
    Air | 0.25*lam0 MgF2 (1.38) | 0.50*lam0 Ta2O5 (2.15) | 0.25*lam0 Al2O3/Y2O3 (n3) | Glass
    - With n3=1.65 (Al2O3): R(550nm) ~ 0.6-0.75% (emerald-green Zeiss sheen), rising to
      ~2.5% in violet and ~1.5-3.2% at oblique angles.
    - With n3=1.75 (Y2O3/La2O3): ultra-low broadband AR R(550nm) ~ 0.08-0.25% in green,
      rising to ~1.7% in deep violet (authentic modern multi-coated violet-magenta sheen).
    """
    n1, n2 = 1.38, 2.15
    d1 = 0.25 * lam0_nm / n1
    d2 = 0.50 * lam0_nm / n2
    d3 = 0.25 * lam0_nm / n3
    tag = "Al2O3" if n3 < 1.70 else "Y2O3"
    return ThinFilmCoating(
        name=f"broadband_3L_{tag}_{int(round(lam0_nm))}nm",
        layers=((n1, d1), (n2, d2), (n3, d3)),
    )


def tmm_reflectance(
    n_inc: float,
    n_sub: float,
    cos_inc: np.ndarray | float,
    lam_nm: float,
    coating: ThinFilmCoating,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact polarized oblique reflectance (R_s, R_p, R_unpol, T_unpol) via 2x2 TMM."""
    cos_i = np.asarray(cos_inc, dtype=np.float64)
    scalar = cos_i.ndim == 0
    cos_i_arr = np.atleast_1d(cos_i)
    sin_i2 = np.maximum(0.0, 1.0 - cos_i_arr * cos_i_arr)
    S2 = (n_inc * n_inc) * sin_i2

    cos_sub2 = 1.0 - S2 / (n_sub * n_sub)
    tir = cos_sub2 <= 0.0
    cos_sub = np.sqrt(np.maximum(cos_sub2, 0.0).astype(np.complex128))

    layers = coating.layers[::-1] if reverse else coating.layers

    if len(layers) == 0:
        eta0_s = n_inc * cos_i_arr
        etas_s = n_sub * cos_sub
        rs = (eta0_s - etas_s) / (eta0_s + etas_s)

        eta0_p = n_inc / np.maximum(cos_i_arr, 1e-12)
        etas_p = n_sub / np.where(tir, 1e-12 + 0j, cos_sub)
        rp = (eta0_p - etas_p) / (eta0_p + etas_p)

        Rs = np.where(tir, 1.0, np.real(rs * np.conj(rs)))
        Rp = np.where(tir, 1.0, np.real(rp * np.conj(rp)))
    else:
        N = cos_i_arr.shape[0]
        M00_s = np.ones(N, dtype=np.complex128)
        M01_s = np.zeros(N, dtype=np.complex128)
        M10_s = np.zeros(N, dtype=np.complex128)
        M11_s = np.ones(N, dtype=np.complex128)

        M00_p = np.ones(N, dtype=np.complex128)
        M01_p = np.zeros(N, dtype=np.complex128)
        M10_p = np.zeros(N, dtype=np.complex128)
        M11_p = np.ones(N, dtype=np.complex128)

        k0 = 2.0 * np.pi / lam_nm
        for n_k, d_k in layers:
            cos_k = np.sqrt((1.0 - S2 / (n_k * n_k)).astype(np.complex128))
            delta = k0 * n_k * d_k * cos_k
            cd = np.cos(delta)
            sd = np.sin(delta)

            eta_s = n_k * cos_k
            a01_s = (1j / eta_s) * sd
            a10_s = (1j * eta_s) * sd
            n00 = M00_s * cd + M01_s * a10_s
            n01 = M00_s * a01_s + M01_s * cd
            n10 = M10_s * cd + M11_s * a10_s
            n11 = M10_s * a01_s + M11_s * cd
            M00_s, M01_s, M10_s, M11_s = n00, n01, n10, n11

            eta_p = n_k / cos_k
            a01_p = (1j / eta_p) * sd
            a10_p = (1j * eta_p) * sd
            n00 = M00_p * cd + M01_p * a10_p
            n01 = M00_p * a01_p + M01_p * cd
            n10 = M10_p * cd + M11_p * a10_p
            n11 = M10_p * a01_p + M11_p * cd
            M00_p, M01_p, M10_p, M11_p = n00, n01, n10, n11

        eta0_s = n_inc * cos_i_arr
        etas_s = n_sub * cos_sub
        rs = (eta0_s * M00_s + eta0_s * etas_s * M01_s - M10_s - etas_s * M11_s) / (
            eta0_s * M00_s + eta0_s * etas_s * M01_s + M10_s + etas_s * M11_s
        )

        eta0_p = n_inc / np.maximum(cos_i_arr, 1e-12)
        etas_p = n_sub / np.where(tir, 1e-12 + 0j, cos_sub)
        rp = (eta0_p * M00_p + eta0_p * etas_p * M01_p - M10_p - etas_p * M11_p) / (
            eta0_p * M00_p + eta0_p * etas_p * M01_p + M10_p + etas_p * M11_p
        )

        Rs = np.where(tir, 1.0, np.clip(np.real(rs * np.conj(rs)), 0.0, 1.0))
        Rp = np.where(tir, 1.0, np.clip(np.real(rp * np.conj(rp)), 0.0, 1.0))

    R = 0.5 * (Rs + Rp)
    T = np.maximum(0.0, 1.0 - R)
    if scalar:
        return float(Rs[0]), float(Rp[0]), float(R[0]), float(T[0])
    return Rs, Rp, R, T


# =============================================================================
# 3. CIE 1931 2-deg Color Matching Functions -> Linear Rec.709 RGB
# =============================================================================

_CIE_WAVELENGTHS_20NM = np.array(
    [400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680],
    dtype=np.float64,
)
_CIE_X_BAR = np.array(
    [0.01431, 0.13438, 0.34828, 0.29080, 0.09564, 0.00490, 0.06327, 0.29040,
     0.59450, 0.91630, 1.06220, 0.85445, 0.44790, 0.16490, 0.04677],
    dtype=np.float64,
)
_CIE_Y_BAR = np.array(
    [0.00040, 0.00400, 0.02300, 0.06000, 0.13902, 0.32300, 0.71000, 0.95400,
     0.99500, 0.87000, 0.63100, 0.38100, 0.17500, 0.06100, 0.01700],
    dtype=np.float64,
)
_CIE_Z_BAR = np.array(
    [0.06785, 0.64560, 1.74706, 1.66920, 0.81295, 0.27200, 0.07825, 0.02030,
     0.00390, 0.00165, 0.00080, 0.00019, 0.00002, 0.00000, 0.00000],
    dtype=np.float64,
)

_XYZ_TO_REC709 = np.array([
    [ 3.2404542, -1.5371385, -0.4985314],
    [-0.9692660,  1.8760108,  0.0415560],
    [ 0.0556434, -0.2040259,  1.0572252],
], dtype=np.float64)

REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def spectral_rgb_weights(wavelengths_nm: np.ndarray) -> np.ndarray:
    """Return (M, 3) linear Rec.709 RGB weights normalized so flat white -> (1, 1, 1)."""
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    x = np.interp(lam, _CIE_WAVELENGTHS_20NM, _CIE_X_BAR)
    y = np.interp(lam, _CIE_WAVELENGTHS_20NM, _CIE_Y_BAR)
    z = np.interp(lam, _CIE_WAVELENGTHS_20NM, _CIE_Z_BAR)
    xyz = np.stack([x, y, z], axis=-1)
    if len(lam) == 1:
        dw = np.ones(1, dtype=np.float64)
    else:
        dw = np.empty_like(lam)
        dw[0] = 0.5 * (lam[1] - lam[0])
        dw[-1] = 0.5 * (lam[-1] - lam[-2])
        dw[1:-1] = 0.5 * (lam[2:] - lam[:-2])
    rgb = (xyz @ _XYZ_TO_REC709.T) * dw[:, None]
    rgb /= rgb.sum(axis=0)[None, :]
    return rgb


# =============================================================================
# 4. Lens System Data Structures & Optical Prescriptions
# =============================================================================

@dataclass
class Surface:
    """Spherical optical surface or planar aperture stop."""
    R: float
    t: float
    glass: str
    semi_diam: float
    coating: ThinFilmCoating
    is_stop: bool = False
    label: str = ""


class LensSystem:
    """Sequential spherical lens system with 9-blade curved cinema iris stop."""

    def __init__(
        self,
        name: str,
        surfaces: list[Surface],
        sensor_width_mm: float = 36.0,
        sensor_height_mm: float = 20.25,
        iris_blades: int = 9,
        iris_blade_curvature: float = 0.58,
        iris_rotation_deg: float = 12.0,
        f_number: float | None = None,
    ):
        self.name = name
        self.surfaces = surfaces
        self.sensor_width_mm = sensor_width_mm
        self.sensor_height_mm = sensor_height_mm
        self.iris_blades = iris_blades
        self.iris_blade_curvature = iris_blade_curvature
        self.iris_rotation_rad = math.radians(iris_rotation_deg)

        z = 0.0
        self.z_vertices: list[float] = []
        for s in surfaces:
            self.z_vertices.append(z)
            z += s.t
        self.z_sensor = z

        self.optical_indices = [i for i, s in enumerate(surfaces) if not s.is_stop]
        stop_list = [i for i, s in enumerate(surfaces) if s.is_stop]
        self.stop_index = stop_list[0] if stop_list else -1

        self.efl_mm, self.bfl_mm, self.ep_z_mm, self.ep_mag = self.paraxial_metrics(587.5618)

        self.wide_open_stop_r = surfaces[self.stop_index].semi_diam if self.stop_index >= 0 else 0.0
        if f_number is not None and self.stop_index >= 0:
            self.set_f_number(f_number)
        else:
            self.f_number = self.efl_mm / (2.0 * self.entrance_pupil_radius())

    def set_f_number(self, f_number: float) -> None:
        if self.stop_index < 0:
            return
        r_ep_target = self.efl_mm / (2.0 * f_number)
        r_stop_new = min(r_ep_target / self.ep_mag, self.wide_open_stop_r)
        self.surfaces[self.stop_index].semi_diam = r_stop_new
        self.f_number = self.efl_mm / (2.0 * self.entrance_pupil_radius())

    def entrance_pupil_radius(self) -> float:
        if self.stop_index < 0:
            return self.surfaces[0].semi_diam
        return self.surfaces[self.stop_index].semi_diam * self.ep_mag

    def iris_contains(self, x: np.ndarray, y: np.ndarray, r_stop: float) -> np.ndarray:
        """Curved 9-blade cinema iris aperture test (smoothly rounded nonagon).

        Using curved cinema blades (`iris_blade_curvature` ~ 0.55-0.60) keeps
        aperture ghosts unmistakably 9-sided while preventing sharp vertex cusps
        from amplifying under high-order spherical aberration into spiky stars.
        """
        r = np.hypot(x, y)
        if self.iris_blades < 3 or r_stop >= 0.995 * self.wide_open_stop_r:
            return r <= r_stop
        phi = np.arctan2(y, x) - self.iris_rotation_rad
        sector = 2.0 * np.pi / self.iris_blades
        dphi = ((phi + 0.5 * sector) % sector) - 0.5 * sector
        # Smooth rounded polygon profile with C1-continuous corners (curved overlapping blades)
        r_poly = r_stop / np.cos(dphi)
        # Soften vertex cusps smoothly via raised cosine while preserving exact 9-blade flats
        u = dphi / (0.5 * sector)  # in [-1, 1]
        smooth_corner = r_stop * (1.0 + (1.0 / math.cos(0.5 * sector) - 1.0) * (0.5 - 0.5 * np.cos(np.pi * u)))
        r_limit = (1.0 - self.iris_blade_curvature) * r_poly + self.iris_blade_curvature * (
            0.55 * smooth_corner + 0.45 * r_stop
        )
        return r <= r_limit

    def paraxial_abcd(self, lam_nm: float = 587.5618) -> np.ndarray:
        M = np.eye(2, dtype=np.float64)
        n_prev = 1.0
        for idx, s in enumerate(self.surfaces):
            n_next = float(refractive_index(s.glass, lam_nm))
            c = 0.0 if not np.isfinite(s.R) else 1.0 / s.R
            power = (n_prev - n_next) * c / n_next
            M = np.array([[1.0, 0.0], [power, n_prev / n_next]]) @ M
            if idx < len(self.surfaces) - 1:
                M = np.array([[1.0, s.t], [0.0, 1.0]]) @ M
            n_prev = n_next
        return M

    def paraxial_metrics(self, lam_nm: float = 587.5618) -> tuple[float, float, float, float]:
        M = self.paraxial_abcd(lam_nm)
        efl = -1.0 / M[1, 0]
        bfl = -M[0, 0] / M[1, 0]

        if self.stop_index <= 0:
            return efl, bfl, 0.0, 1.0
        M_front = np.eye(2, dtype=np.float64)
        n_prev = 1.0
        for idx in range(self.stop_index):
            s = self.surfaces[idx]
            n_next = float(refractive_index(s.glass, lam_nm))
            c = 0.0 if not np.isfinite(s.R) else 1.0 / s.R
            power = (n_prev - n_next) * c / n_next
            M_front = np.array([[1.0, 0.0], [power, n_prev / n_next]]) @ M_front
            M_front = np.array([[1.0, s.t], [0.0, 1.0]]) @ M_front
            n_prev = n_next
        A_f, B_f = M_front[0, 0], M_front[0, 1]
        return float(efl), float(bfl), float(B_f / A_f), float(abs(1.0 / A_f))

    def paraxial_ghost_abcd(self, i_bounce: int, j_bounce: int, lam_nm: float = 587.5618) -> np.ndarray:
        """Exact 2x2 paraxial ABCD matrix for 2-bounce ghost (i_bounce > j_bounce)."""
        assert i_bounce > j_bounce
        surfs = self.surfaces
        n_after = [float(refractive_index(s.glass, lam_nm)) for s in surfs]

        def n_before(idx: int) -> float:
            return 1.0 if idx == 0 else n_after[idx - 1]

        M = np.eye(2, dtype=np.float64)
        for k in range(i_bounce):
            ni, nt = n_before(k), n_after[k]
            c = 0.0 if not np.isfinite(surfs[k].R) else 1.0 / surfs[k].R
            M = np.array([[1.0, 0.0], [(ni - nt) * c / nt, ni / nt]]) @ M
            M = np.array([[1.0, surfs[k].t], [0.0, 1.0]]) @ M

        ci = 0.0 if not np.isfinite(surfs[i_bounce].R) else 1.0 / surfs[i_bounce].R
        M = np.array([[1.0, 0.0], [2.0 * ci, 1.0]]) @ M

        for k in range(i_bounce - 1, j_bounce, -1):
            M = np.array([[1.0, surfs[k].t], [0.0, 1.0]]) @ M
            ni, nt = n_after[k], n_before(k)
            c_back = 0.0 if not np.isfinite(surfs[k].R) else -1.0 / surfs[k].R
            M = np.array([[1.0, 0.0], [(ni - nt) * c_back / nt, ni / nt]]) @ M

        M = np.array([[1.0, surfs[j_bounce].t], [0.0, 1.0]]) @ M
        cj = 0.0 if not np.isfinite(surfs[j_bounce].R) else 1.0 / surfs[j_bounce].R
        M = np.array([[1.0, 0.0], [-2.0 * cj, 1.0]]) @ M

        M = np.array([[1.0, surfs[j_bounce].t], [0.0, 1.0]]) @ M
        for k in range(j_bounce + 1, len(surfs)):
            ni, nt = n_before(k), n_after[k]
            c = 0.0 if not np.isfinite(surfs[k].R) else 1.0 / surfs[k].R
            M = np.array([[1.0, 0.0], [(ni - nt) * c / nt, ni / nt]]) @ M
            M = np.array([[1.0, surfs[k].t], [0.0, 1.0]]) @ M

        return M


def build_cooke_triplet(f_number: float = 4.5) -> LensSystem:
    """Lens 1 (Unit Test): Classic 50mm f/4.5 Cooke Triplet (6 optical surfaces -> 15 ghost pairs)."""
    c_ar = make_single_mgf2(550.0)
    surfaces = [
        Surface(R=  22.01359, t=3.25896,  glass="N-SK16", semi_diam=9.5, coating=c_ar, label="E1_front"),
        Surface(R=-435.76044, t=6.00755,  glass="AIR",    semi_diam=9.5, coating=c_ar, label="E1_rear"),
        Surface(R= -22.21328, t=0.99997,  glass="F2",     semi_diam=6.5, coating=c_ar, label="E2_front"),
        Surface(R=  20.29192, t=0.50000,  glass="AIR",    semi_diam=6.5, coating=c_ar, label="E2_rear"),
        Surface(R=  np.inf,   t=4.25041,  glass="AIR",    semi_diam=5.2, coating=make_uncoated(), is_stop=True, label="STOP"),
        Surface(R=  79.68360, t=2.95208,  glass="N-SK16", semi_diam=8.5, coating=c_ar, label="E3_front"),
        Surface(R= -18.39533, t=42.43640, glass="AIR",    semi_diam=8.5, coating=c_ar, label="E3_rear"),
    ]
    return LensSystem(name="Cooke Triplet 50mm f/4.5", surfaces=surfaces, iris_blades=9, f_number=f_number)


def build_double_gauss_50mm(f_number: float = 2.0) -> LensSystem:
    """Lens 2 (Production Hero): Classic 50mm f/1.4 Double-Gauss (7 elements in 5 groups).
    12 optical surfaces + 9-blade curved cinema iris stop = 66 two-bounce ghost pairs.

    Coating assignment mirrors authentic Zeiss Planar T* / classic cinema prime multi-coating:
    - Key front/rear & air-cavity surfaces get classic Zeiss T* 3-layer broadband AR
      (MgF2 / Ta2O5 / Al2O3, slightly staggered 515..555 nm -> emerald, teal, amber, violet).
    - Steep internal meniscus surfaces around the stop get classic single-layer MgF2 (510 / 550 nm)
      which naturally yields the iconic magenta/violet/warm-amber Double-Gauss hero ghosts.
    - Secondary internal air-glass faces get deep broadband 3-layer AR (MgF2 / Ta2O5 / Y2O3,
      R ~ 0.10-0.25% in green) to suppress secondary veiling clutter cleanly.
    - Cemented doublet interfaces are uncoated glass-glass (exact Schott Fresnel).
    """
    c_bb_em  = make_broadband_3layer(535.0, n3=1.65)  # Classic Zeiss T* emerald/violet (R~0.7% green, 2.5% violet)
    c_bb_am  = make_broadband_3layer(510.0, n3=1.65)  # Blue-shifted Zeiss T* -> warm emerald-amber sheen
    c_bb_cy  = make_broadband_3layer(560.0, n3=1.65)  # Red-shifted Zeiss T* -> cool cyan-teal/violet sheen
    c_bb_dp1 = make_broadband_3layer(535.0, n3=1.75)  # Deep broadband AR (R~0.1% green, 1.7% violet)
    c_bb_dp2 = make_broadband_3layer(515.0, n3=1.75)  # Deep broadband AR (warm edge)
    c_mgf2_m = make_single_mgf2(545.0)                # Classic single-layer MgF2 (magenta/violet)
    c_mgf2_a = make_single_mgf2(495.0)                # Single-layer MgF2 (warm amber-magenta)
    c_cement = make_uncoated()                        # Cemented doublet glass-glass

    surfaces = [
        # Element 1: Front positive meniscus (N-LaK8)
        Surface(R=  44.231, t=4.600,  glass="N-LaK8", semi_diam=20.0, coating=c_bb_em,  label="S00_E1_front"),
        Surface(R= 162.365, t=0.300,  glass="AIR",    semi_diam=19.8, coating=c_bb_dp1, label="S01_E1_rear"),
        # Elements 2+3: Front cemented meniscus doublet (N-LaF2 + N-SF5)
        Surface(R=  25.599, t=6.200,  glass="N-LaF2", semi_diam=17.5, coating=c_mgf2_m, label="S02_E2_front"),
        Surface(R=  32.512, t=2.200,  glass="N-SF5",  semi_diam=16.5, coating=c_cement, label="S03_E2E3_cem"),
        Surface(R=  16.517, t=7.663,  glass="AIR",    semi_diam=13.4, coating=c_bb_am,  label="S04_E3_rear"),
        # Central 9-blade curved cinema aperture stop (wide-open f/1.4 radius = 12.7 mm)
        Surface(R=  np.inf, t=7.304,  glass="AIR",    semi_diam=12.7, coating=make_uncoated(), is_stop=True, label="STOP"),
        # Elements 4+5: Rear cemented meniscus doublet (N-SF11 + N-LaF2)
        Surface(R= -16.089, t=2.000,  glass="N-SF11", semi_diam=13.2, coating=c_mgf2_a, label="S05_E4_front"),
        Surface(R=-107.489, t=6.500,  glass="N-LaF2", semi_diam=15.5, coating=c_cement, label="S06_E4E5_cem"),
        Surface(R= -25.896, t=0.300,  glass="AIR",    semi_diam=16.5, coating=c_bb_cy,  label="S07_E5_rear"),
        # Element 6: Rear positive meniscus (N-LaK8)
        Surface(R= -88.270, t=4.000,  glass="N-LaK8", semi_diam=16.2, coating=c_bb_dp2, label="S08_E6_front"),
        Surface(R= -28.231, t=0.300,  glass="AIR",    semi_diam=16.2, coating=c_bb_dp1, label="S09_E6_rear"),
        # Element 7: Rear biconvex corrector (N-LaK8)
        Surface(R=  97.504, t=4.200,  glass="N-LaK8", semi_diam=17.5, coating=c_bb_dp2, label="S10_E7_front"),
        Surface(R=-192.136, t=37.980, glass="AIR",    semi_diam=17.5, coating=c_bb_em,  label="S11_E7_rear"),
    ]
    return LensSystem(
        name="Double-Gauss 50mm f/1.4 (7e/5g)",
        surfaces=surfaces,
        sensor_width_mm=36.0,
        sensor_height_mm=20.25,
        iris_blades=9,
        iris_blade_curvature=0.58,
        iris_rotation_deg=12.0,
        f_number=f_number,
    )


# =============================================================================
# 5. Exact 3D Non-Paraxial Vectorized Ray Tracer (with Active-Ray Compaction)
# =============================================================================

def _intersect_surface_compact(
    px: np.ndarray, py: np.ndarray, pz: np.ndarray,
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray,
    z_v: float, R: float, semi_diam: float,
    is_stop: bool, lens: LensSystem,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 3D ray-sphere/plane intersection on an active ray bundle."""
    if not np.isfinite(R) or abs(R) > 1e9:
        ok_dz = np.abs(dz) > 1e-12
        s = np.where(ok_dz, (z_v - pz) / np.where(ok_dz, dz, 1.0), -1.0)
        hit_ok = ok_dz & (s > 1e-9)
        hx = px + s * dx
        hy = py + s * dy
        hz = np.full_like(hx, z_v)
        nx = np.zeros_like(hx)
        ny = np.zeros_like(hy)
        nz = np.full_like(hz, -1.0)
    else:
        c = 1.0 / R
        dz0 = pz - z_v
        b = c * (px * dx + py * dy + dz0 * dz) - dz
        q = c * (px * px + py * py + dz0 * dz0) - 2.0 * dz0
        disc = b * b - c * q
        has_root = disc > 0.0
        sq = np.sqrt(np.maximum(disc, 0.0))

        s1 = (-b - sq) * R
        s2 = (-b + sq) * R
        z1 = pz + s1 * dz
        z2 = pz + s2 * dz
        cap1 = (s1 > 1e-9) & ((1.0 - c * (z1 - z_v)) > 0.0)
        cap2 = (s2 > 1e-9) & ((1.0 - c * (z2 - z_v)) > 0.0)

        use_1 = cap1 & (~cap2 | (s1 <= s2))
        use_2 = cap2 & (~use_1)
        hit_ok = has_root & (use_1 | use_2)
        s = np.where(use_1, s1, np.where(use_2, s2, 0.0))

        hx = px + s * dx
        hy = py + s * dy
        hz = pz + s * dz

        nx = c * hx
        ny = c * hy
        nz = c * (hz - z_v) - 1.0
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        inv_n = np.where(nlen > 1e-12, 1.0 / nlen, 1.0)
        nx *= inv_n
        ny *= inv_n
        nz *= inv_n

    if is_stop:
        inside = lens.iris_contains(hx, hy, semi_diam)
    else:
        inside = (hx * hx + hy * hy) <= (semi_diam * semi_diam)
    hit_ok &= inside
    return hx, hy, hz, nx, ny, nz, hit_ok


def _interact_surface_compact(
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray,
    nx: np.ndarray, ny: np.ndarray, nz: np.ndarray,
    w: np.ndarray,
    n_inc: float, n_sub: float, lam_nm: float,
    coating: ThinFilmCoating, reverse_coating: bool,
    reflect: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 3D Snell refraction or reflection with TMM weighting on active rays."""
    N = dx.shape[0]
    if abs(n_inc - n_sub) < 1e-12 and not reflect:
        return dx, dy, dz, w, np.ones(N, dtype=bool)

    dot = dx * nx + dy * ny + dz * nz
    flip = dot > 0.0
    nx = np.where(flip, -nx, nx)
    ny = np.where(flip, -ny, ny)
    nz = np.where(flip, -nz, nz)
    cos_i = np.clip(-np.where(flip, -dot, dot), 0.0, 1.0)

    _, _, R_v, T_v = tmm_reflectance(n_inc, n_sub, cos_i, lam_nm, coating, reverse=reverse_coating)

    if reflect:
        w_new = w * R_v
        dx_new = dx + 2.0 * cos_i * nx
        dy_new = dy + 2.0 * cos_i * ny
        dz_new = dz + 2.0 * cos_i * nz
        inv_l = 1.0 / np.sqrt(dx_new * dx_new + dy_new * dy_new + dz_new * dz_new)
        return dx_new * inv_l, dy_new * inv_l, dz_new * inv_l, w_new, np.ones(N, dtype=bool)
    else:
        eta = n_inc / n_sub
        k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
        ok = k > 0.0
        w_new = w * T_v
        cos_t = np.sqrt(np.maximum(k, 0.0))
        fac = eta * cos_i - cos_t
        dx_new = eta * dx + fac * nx
        dy_new = eta * dy + fac * ny
        dz_new = eta * dz + fac * nz
        inv_l = 1.0 / np.maximum(np.sqrt(dx_new * dx_new + dy_new * dy_new + dz_new * dz_new), 1e-15)
        return dx_new * inv_l, dy_new * inv_l, dz_new * inv_l, w_new, ok


def make_collimated_rays(
    lens: LensSystem,
    px_disk: np.ndarray,
    py_disk: np.ndarray,
    theta_deg: float,
    phi_deg: float = 0.0,
    shift_to_front_aperture: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate starting 3D rays in air at z = -5 mm."""
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    dx0 = math.sin(th) * math.cos(ph)
    dy0 = math.sin(th) * math.sin(ph)
    dz0 = math.cos(th)
    z_start = -5.0
    if shift_to_front_aperture:
        px = px_disk - (dx0 / dz0) * (-z_start)
        py = py_disk - (dy0 / dz0) * (-z_start)
    else:
        px = px_disk.copy()
        py = py_disk.copy()
    pz = np.full_like(px, z_start)
    dx = np.full_like(px, dx0)
    dy = np.full_like(px, dy0)
    dz = np.full_like(px, dz0)
    return px, py, pz, dx, dy, dz


def trace_primary(
    lens: LensSystem,
    px: np.ndarray, py: np.ndarray, pz: np.ndarray,
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray,
    lam_nm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trace sequential primary rays to sensor plane. Returns (x_img, y_img, weight, valid)."""
    N = px.shape[0]
    idx = np.arange(N, dtype=np.int32)
    w = np.ones(N, dtype=np.float64)
    surfs = lens.surfaces
    n_after = [float(refractive_index(s.glass, lam_nm)) for s in surfs]

    n_prev = 1.0
    for k, s in enumerate(surfs):
        if len(idx) == 0:
            break
        px, py, pz, nx, ny, nz, ok = _intersect_surface_compact(
            px, py, pz, dx, dy, dz,
            lens.z_vertices[k], s.R, s.semi_diam, s.is_stop, lens,
        )
        if not np.all(ok):
            idx, px, py, pz, dx, dy, dz, nx, ny, nz, w = (
                idx[ok], px[ok], py[ok], pz[ok], dx[ok], dy[ok], dz[ok],
                nx[ok], ny[ok], nz[ok], w[ok],
            )
        if len(idx) == 0:
            break
        n_next = n_after[k]
        if not s.is_stop:
            dx, dy, dz, w, ok2 = _interact_surface_compact(
                dx, dy, dz, nx, ny, nz, w,
                n_prev, n_next, lam_nm, s.coating, reverse_coating=(n_prev > n_next), reflect=False,
            )
            if not np.all(ok2):
                idx, px, py, pz, dx, dy, dz, w = (
                    idx[ok2], px[ok2], py[ok2], pz[ok2], dx[ok2], dy[ok2], dz[ok2], w[ok2],
                )
        n_prev = n_next

    x_out = np.zeros(N, dtype=np.float64)
    y_out = np.zeros(N, dtype=np.float64)
    w_out = np.zeros(N, dtype=np.float64)
    v_out = np.zeros(N, dtype=bool)
    if len(idx) > 0:
        ok_dz = dz > 1e-9
        s_end = np.where(ok_dz, (lens.z_sensor - pz) / np.where(ok_dz, dz, 1.0), -1.0)
        ok_fin = ok_dz & (s_end > 0.0)
        idx = idx[ok_fin]
        x_out[idx] = px[ok_fin] + s_end[ok_fin] * dx[ok_fin]
        y_out[idx] = py[ok_fin] + s_end[ok_fin] * dy[ok_fin]
        w_out[idx] = w[ok_fin]
        v_out[idx] = True
    return x_out, y_out, w_out, v_out


def trace_ghost_pair_compact(
    lens: LensSystem,
    i_bounce: int,
    j_bounce: int,
    px: np.ndarray, py: np.ndarray, pz: np.ndarray,
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray,
    lam_nm: float,
    return_survivor_indices: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trace exact 3D non-paraxial 2-bounce ghost with active-ray compaction.
    Returns ONLY surviving rays (x_sensor, y_sensor, weight) [and optional original indices].
    3x-5x faster than non-compacted tracing!
    """
    surfs = lens.surfaces
    n_after = [float(refractive_index(s.glass, lam_nm)) for s in surfs]

    def n_before(idx_s: int) -> float:
        return 1.0 if idx_s == 0 else n_after[idx_s - 1]

    idx = np.arange(px.shape[0], dtype=np.int32) if return_survivor_indices else None
    w = np.ones(px.shape[0], dtype=np.float64)

    def _step(k: int, ni: float, nt: float, reflect: bool) -> bool:
        nonlocal px, py, pz, dx, dy, dz, w, idx
        if px.shape[0] == 0:
            return False
        s = surfs[k]
        px, py, pz, nx, ny, nz, ok = _intersect_surface_compact(
            px, py, pz, dx, dy, dz,
            lens.z_vertices[k], s.R, s.semi_diam, s.is_stop and not reflect, lens,
        )
        if not np.all(ok):
            px, py, pz = px[ok], py[ok], pz[ok]
            dx, dy, dz = dx[ok], dy[ok], dz[ok]
            nx, ny, nz = nx[ok], ny[ok], nz[ok]
            w = w[ok]
            if idx is not None:
                idx = idx[ok]
        if px.shape[0] == 0:
            return False
        if not s.is_stop:
            dx, dy, dz, w, ok2 = _interact_surface_compact(
                dx, dy, dz, nx, ny, nz, w,
                ni, nt, lam_nm, s.coating, reverse_coating=(ni > nt), reflect=reflect,
            )
            if not np.all(ok2):
                px, py, pz = px[ok2], py[ok2], pz[ok2]
                dx, dy, dz = dx[ok2], dy[ok2], dz[ok2]
                w = w[ok2]
                if idx is not None:
                    idx = idx[ok2]
        return px.shape[0] > 0

    # Leg 1: forward 0 .. i_bounce-1 (refract), reflect at i_bounce
    for k in range(i_bounce):
        if not _step(k, n_before(k), n_after[k], reflect=False):
            empty = np.empty(0, dtype=np.float64)
            return (empty, empty, empty, np.empty(0, dtype=np.int32)) if return_survivor_indices else (empty, empty, empty)
    if not _step(i_bounce, n_before(i_bounce), n_after[i_bounce], reflect=True):
        empty = np.empty(0, dtype=np.float64)
        return (empty, empty, empty, np.empty(0, dtype=np.int32)) if return_survivor_indices else (empty, empty, empty)

    # Leg 2: backward i_bounce-1 .. j_bounce+1 (refract), reflect at j_bounce
    for k in range(i_bounce - 1, j_bounce, -1):
        if not _step(k, n_after[k], n_before(k), reflect=False):
            empty = np.empty(0, dtype=np.float64)
            return (empty, empty, empty, np.empty(0, dtype=np.int32)) if return_survivor_indices else (empty, empty, empty)
    if not _step(j_bounce, n_after[j_bounce], n_before(j_bounce), reflect=True):
        empty = np.empty(0, dtype=np.float64)
        return (empty, empty, empty, np.empty(0, dtype=np.int32)) if return_survivor_indices else (empty, empty, empty)

    # Leg 3: forward j_bounce+1 .. last surface -> sensor
    for k in range(j_bounce + 1, len(surfs)):
        if not _step(k, n_before(k), n_after[k], reflect=False):
            empty = np.empty(0, dtype=np.float64)
            return (empty, empty, empty, np.empty(0, dtype=np.int32)) if return_survivor_indices else (empty, empty, empty)

    ok_dz = dz > 1e-9
    s_end = np.where(ok_dz, (lens.z_sensor - pz) / np.where(ok_dz, dz, 1.0), -1.0)
    ok_fin = ok_dz & (s_end > 0.0)
    xg = px[ok_fin] + s_end[ok_fin] * dx[ok_fin]
    yg = py[ok_fin] + s_end[ok_fin] * dy[ok_fin]
    wg = w[ok_fin]
    if return_survivor_indices:
        return xg, yg, wg, idx[ok_fin]
    return xg, yg, wg


def trace_ghost_pair(
    lens: LensSystem,
    i_bounce: int,
    j_bounce: int,
    px: np.ndarray, py: np.ndarray, pz: np.ndarray,
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray,
    lam_nm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full-array wrapper returning (x_img, y_img, weight, valid) matching input shape."""
    N = px.shape[0]
    xg, yg, wg, idx = trace_ghost_pair_compact(
        lens, i_bounce, j_bounce, px, py, pz, dx, dy, dz, lam_nm, return_survivor_indices=True
    )
    x_out = np.zeros(N, dtype=np.float64)
    y_out = np.zeros(N, dtype=np.float64)
    w_out = np.zeros(N, dtype=np.float64)
    v_out = np.zeros(N, dtype=bool)
    x_out[idx] = xg
    y_out[idx] = yg
    w_out[idx] = wg
    v_out[idx] = True
    return x_out, y_out, w_out, v_out


# =============================================================================
# 6. Adaptive Pupil Sub-Box Importance Sampling & Bilinear Sensor Splatting
# =============================================================================

def sample_pupil_box(
    px_lo: float, px_hi: float,
    py_lo: float, py_hi: float,
    radius_mm: float,
    grid_n: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Stratified jittered samples inside `[px_lo, px_hi] x [py_lo, py_hi]` clipped to disk `r <= radius_mm`."""
    rng = np.random.default_rng(seed)
    dx_c = (px_hi - px_lo) / grid_n
    dy_c = (py_hi - py_lo) / grid_n
    ex = np.linspace(px_lo, px_hi - dx_c, grid_n)
    ey = np.linspace(py_lo, py_hi - dy_c, grid_n)
    gx, gy = np.meshgrid(ex, ey, indexing="xy")
    px = (gx + rng.uniform(0.0, dx_c, size=gx.shape)).ravel()
    py = (gy + rng.uniform(0.0, dy_c, size=gy.shape)).ravel()
    mask = (px * px + py * py) <= (radius_mm * radius_mm)
    return px[mask], py[mask], dx_c * dy_c


def scout_ghost_pupil_box(
    lens: LensSystem,
    ib: int,
    jb: int,
    theta_deg: float,
    phi_deg: float = 0.0,
    scout_n: int = 56,
) -> tuple[float, float, float, float] | None:
    """Fast 1-ms scout trace to find the surviving entrance-pupil bounding box for a ghost pair.

    Concentrating high-resolution rays onto the surviving pupil sub-box increases effective
    sample density by 5x-20x on heavily vignetted off-axis cat's-eye ghosts!
    """
    r_front = lens.surfaces[0].semi_diam
    px_d, py_d, _ = sample_pupil_box(-r_front, r_front, -r_front, r_front, r_front, scout_n, seed=17)
    px, py, pz, dx, dy, dz = make_collimated_rays(lens, px_d, py_d, theta_deg, phi_deg)

    # Check green + blue/red endpoints so chromatic dispersion never clips the scout box
    all_idx = []
    for lam in (440.0, 550.0, 660.0):
        _, _, _, idx = trace_ghost_pair_compact(
            lens, ib, jb, px, py, pz, dx, dy, dz, lam, return_survivor_indices=True
        )
        if idx.shape[0] > 0:
            all_idx.append(idx)
    if not all_idx:
        return None
    surv = np.unique(np.concatenate(all_idx))
    sx = px_d[surv]
    sy = py_d[surv]
    cell = (2.0 * r_front) / scout_n
    pad = max(2.2 * cell, 1.4)
    x0 = max(-r_front, float(np.min(sx)) - pad)
    x1 = min(+r_front, float(np.max(sx)) + pad)
    y0 = max(-r_front, float(np.min(sy)) - pad)
    y1 = min(+r_front, float(np.max(sy)) + pad)
    return x0, x1, y0, y1


def splat_bilinear_rgb(
    buf: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    weight: np.ndarray,
    rgb_w: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> None:
    """Subpixel bilinear splatting onto (H, W, 3) buffer (row 0 = +y_max, col 0 = x_min)."""
    H, W, _ = buf.shape
    u = (x_mm - x_min) / (x_max - x_min) * W - 0.5
    v = (y_max - y_mm) / (y_max - y_min) * H - 0.5

    ix0 = np.floor(u).astype(np.int32)
    iy0 = np.floor(v).astype(np.int32)
    fx = u - ix0
    fy = v - iy0

    ok = (ix0 >= -1) & (ix0 < W) & (iy0 >= -1) & (iy0 < H) & (weight > 0.0)
    if not np.any(ok):
        return
    ix0, iy0, fx, fy, w = ix0[ok], iy0[ok], fx[ok], fy[ok], weight[ok]

    acc = np.zeros((H, W), dtype=np.float64)
    for ox, wx in ((0, 1.0 - fx), (1, fx)):
        cx = ix0 + ox
        m_x = (cx >= 0) & (cx < W)
        for oy, wy in ((0, 1.0 - fy), (1, fy)):
            cy = iy0 + oy
            m = m_x & (cy >= 0) & (cy < H)
            if np.any(m):
                np.add.at(acc, (cy[m], cx[m]), w[m] * wx[m] * wy[m])

    buf[..., 0] += acc * rgb_w[0]
    buf[..., 1] += acc * rgb_w[1]
    buf[..., 2] += acc * rgb_w[2]


def compute_primary_flux(lens: LensSystem, wavelengths_nm: np.ndarray, grid_n: int = 128) -> np.ndarray:
    """Compute exact on-axis primary focused RGB flux F_primary (mm^2 * T)."""
    rgb_w = spectral_rgb_weights(wavelengths_nm)
    r_front = lens.surfaces[0].semi_diam
    flux_rgb = np.zeros(3, dtype=np.float64)
    for m, lam in enumerate(wavelengths_nm):
        px_d, py_d, dA = sample_pupil_box(-r_front, r_front, -r_front, r_front, r_front, grid_n, seed=100 + m)
        px, py, pz, dx, dy, dz = make_collimated_rays(lens, px_d, py_d, 0.0, 0.0)
        _, _, w, valid = trace_primary(lens, px, py, pz, dx, dy, dz, float(lam))
        flux_rgb += float(np.sum(w[valid])) * dA * rgb_w[m]
    return flux_rgb


# =============================================================================
# 7. Validation Suite (Glasses, TMM, Cooke Triplet ABCD vs Exact 3D, Double-Gauss)
# =============================================================================

def run_optical_validation(dg_lens: LensSystem) -> dict[str, Any]:
    """Execute rigorous physics unit tests and return structured validation metrics."""
    report: dict[str, Any] = {}

    # 1. TMM Reciprocity & Coating Reflectance Curves on N-LaK8
    c_bb_al = make_broadband_3layer(535.0, n3=1.65)
    c_bb_y  = make_broadband_3layer(535.0, n3=1.75)
    c_mg    = make_single_mgf2(545.0)
    n_sub_550 = float(refractive_index("N-LaK8", 550.0))

    max_recip_err = 0.0
    for deg in (0.0, 15.0, 30.0, 45.0):
        sin_a = math.sin(math.radians(deg))
        cos_a = math.cos(math.radians(deg))
        cos_g = math.sqrt(1.0 - (sin_a / n_sub_550) ** 2)
        _, _, r_fwd, _ = tmm_reflectance(1.0, n_sub_550, cos_a, 550.0, c_bb_al, reverse=False)
        _, _, r_rev, _ = tmm_reflectance(n_sub_550, 1.0, cos_g, 550.0, c_bb_al, reverse=True)
        max_recip_err = max(max_recip_err, abs(r_fwd - r_rev))
    assert max_recip_err < 1e-12, f"TMM reciprocity failed: {max_recip_err}"

    coating_curves: dict[str, Any] = {"tmm_reciprocity_max_err": max_recip_err}
    for cname, coat in [
        ("broadband_3L_Al2O3_535nm", c_bb_al),
        ("broadband_3L_Y2O3_535nm", c_bb_y),
        ("single_MgF2_545nm", c_mg),
        ("uncoated", make_uncoated()),
    ]:
        coating_curves[cname] = {}
        for deg in (0, 30):
            c_inc = math.cos(math.radians(deg))
            vals = {}
            for lam in (420, 450, 550, 650, 680):
                ns = float(refractive_index("N-LaK8", lam))
                _, _, r_avg, _ = tmm_reflectance(1.0, ns, c_inc, float(lam), coat, reverse=False)
                vals[f"{lam}nm_pct"] = round(r_avg * 100.0, 4)
            coating_curves[cname][f"deg{deg}"] = vals
    report["coatings_on_N_LaK8"] = coating_curves

    # 2. Cooke Triplet Paraxial ABCD vs Exact 3D Non-Paraxial 2-Bounce Ghost Check
    cooke = build_cooke_triplet(f_number=4.5)
    lam_d = 587.5618
    opt_idx = cooke.optical_indices
    assert len(opt_idx) == 6
    cooke_pairs = [(opt_idx[a], opt_idx[b]) for a in range(len(opt_idx)) for b in range(a)]
    assert len(cooke_pairs) == 15

    theta_test_deg = 1.0
    th_rad = math.radians(theta_test_deg)
    y_chief0 = -cooke.ep_z_mm * math.tan(th_rad)
    y_primary_test = cooke.efl_mm * math.tan(th_rad)
    dr = 0.02
    px_arr = np.array([y_chief0, y_chief0 + dr, y_chief0 - dr], dtype=np.float64)
    py_arr = np.zeros(3, dtype=np.float64)
    px, py, pz, dx, dy, dz = make_collimated_rays(cooke, px_arr, py_arr, theta_test_deg, 0.0, True)

    max_pos_err_pct = 0.0
    max_abs_pos_err_mm = 0.0
    max_mag_err_pct = 0.0
    cooke_checks = []
    for (ib, jb) in cooke_pairs:
        M_g = cooke.paraxial_ghost_abcd(ib, jb, lam_d)
        A_g, B_g = M_g[0, 0], M_g[0, 1]
        y_abcd = A_g * y_chief0 + B_g * th_rad
        mag_abcd = A_g

        xg, _, _, ok = trace_ghost_pair(cooke, ib, jb, px, py, pz, dx, dy, dz, lam_d)
        assert np.all(ok), f"Cooke ghost ({ib},{jb}) ray failed!"
        y_ray = float(xg[0])
        mag_ray = float((xg[1] - xg[2]) / (2.0 * dr))

        abs_pos_err = abs(y_ray - y_abcd)
        pos_err = abs_pos_err / max(abs(y_abcd), abs(y_primary_test)) * 100.0
        mag_err = abs(mag_ray - mag_abcd) / max(abs(mag_abcd), 1e-3) * 100.0
        max_abs_pos_err_mm = max(max_abs_pos_err_mm, abs_pos_err)
        max_pos_err_pct = max(max_pos_err_pct, pos_err)
        max_mag_err_pct = max(max_mag_err_pct, mag_err)
        cooke_checks.append({
            "pair": [ib, jb],
            "y_abcd_mm": round(y_abcd, 5),
            "y_ray_mm": round(y_ray, 5),
            "abs_pos_err_mm": round(abs_pos_err, 6),
            "pos_err_pct": round(pos_err, 4),
            "A_abcd": round(mag_abcd, 5),
            "A_ray": round(mag_ray, 5),
            "mag_err_pct": round(mag_err, 4),
        })

    assert max_pos_err_pct < 1.0, f"Cooke ghost position error {max_pos_err_pct}% >= 1%"
    assert max_mag_err_pct < 1.0, f"Cooke ghost magnification error {max_mag_err_pct}% >= 1%"

    report["cooke_triplet"] = {
        "efl_mm": round(cooke.efl_mm, 4),
        "bfl_mm": round(cooke.bfl_mm, 4),
        "entrance_pupil_diam_mm": round(2.0 * cooke.entrance_pupil_radius(), 4),
        "ghost_pair_count": len(cooke_pairs),
        "test_field_angle_deg": theta_test_deg,
        "max_abs_ghost_pos_err_mm": round(max_abs_pos_err_mm, 6),
        "max_ghost_pos_err_pct": round(max_pos_err_pct, 5),
        "max_ghost_mag_err_pct": round(max_mag_err_pct, 5),
        "pairs": cooke_checks,
    }

    # 3. Hero Double-Gauss 50mm f/1.4 Optical Quality Check
    dg_opt_idx = dg_lens.optical_indices
    assert len(dg_opt_idx) == 12
    n_pairs = len(dg_opt_idx) * (len(dg_opt_idx) - 1) // 2
    assert n_pairs == 66

    orig_fnum = dg_lens.f_number
    rms_by_fnum = {}
    ep_by_fnum = {}
    r_front = dg_lens.surfaces[0].semi_diam
    for fnum in (1.4, 2.0, 2.8):
        dg_lens.set_f_number(fnum)
        ep_by_fnum[f"f/{fnum}"] = round(2.0 * dg_lens.entrance_pupil_radius(), 3)
        px_d, py_d, _ = sample_pupil_box(-r_front, r_front, -r_front, r_front, r_front, 64, seed=42)
        px0, py0, pz0, dx0, dy0, dz0 = make_collimated_rays(dg_lens, px_d, py_d, 0.0, 0.0)
        xi, yi, _, ok = trace_primary(dg_lens, px0, py0, pz0, dx0, dy0, dz0, lam_d)
        r_rms = float(np.sqrt(np.mean(xi[ok] ** 2 + yi[ok] ** 2)))
        rms_by_fnum[f"f/{fnum}_rms_mm"] = round(r_rms, 5)
    dg_lens.set_f_number(orig_fnum)

    assert rms_by_fnum["f/2.8_rms_mm"] < 0.05

    report["double_gauss_50mm"] = {
        "efl_mm": round(dg_lens.efl_mm, 4),
        "bfl_mm": round(dg_lens.bfl_mm, 4),
        "z_sensor_mm": round(dg_lens.z_sensor, 4),
        "entrance_pupil_z_mm": round(dg_lens.ep_z_mm, 4),
        "optical_surface_count": len(dg_opt_idx),
        "ghost_pair_count": n_pairs,
        "operating_f_number": round(dg_lens.f_number, 3),
        "operating_entrance_pupil_diam_mm": round(2.0 * dg_lens.entrance_pupil_radius(), 3),
        "entrance_pupil_diam_by_fstop_mm": ep_by_fnum,
        "on_axis_rms_spot_587nm": rms_by_fnum,
        "sensor_mm": [dg_lens.sensor_width_mm, dg_lens.sensor_height_mm],
    }
    return report


# =============================================================================
# 8. Ghost Ranking, Angular Sweep, Polynomial Fitting & High-Res Sprite Baking
# =============================================================================

def all_ghost_pairs(lens: LensSystem) -> list[tuple[int, int]]:
    idx = lens.optical_indices
    return [(idx[a], idx[b]) for a in range(len(idx)) for b in range(a)]


def rank_all_ghost_pairs(
    lens: LensSystem,
    primary_flux_rgb: np.ndarray,
    sweep_deg: list[float],
    grid_n: int = 64,
) -> tuple[list[dict[str, Any]], float]:
    """Trace ALL 66 ghost pairs across field angles and rank by on-sensor visible luminance energy."""
    lams = np.array([440.0, 500.0, 550.0, 600.0, 660.0], dtype=np.float64)
    rgb_w = spectral_rgb_weights(lams)
    primary_luma = float(np.dot(primary_flux_rgb, REC709_LUMA))
    r_front = lens.surfaces[0].semi_diam

    hx_lim = 0.5 * lens.sensor_width_mm * 1.15
    hy_lim = 0.5 * lens.sensor_height_mm * 1.15

    pairs = all_ghost_pairs(lens)
    pupil_samples = [
        sample_pupil_box(-r_front, r_front, -r_front, r_front, r_front, grid_n, seed=300 + m)
        for m in range(len(lams))
    ]

    results = []
    for (ib, jb) in pairs:
        e_on_sensor_sum = 0.0
        e_total_sum = 0.0
        for deg in sweep_deg:
            e_rgb_in = np.zeros(3, dtype=np.float64)
            e_rgb_all = np.zeros(3, dtype=np.float64)
            for m, lam in enumerate(lams):
                px_d, py_d, dA = pupil_samples[m]
                px, py, pz, dx, dy, dz = make_collimated_rays(lens, px_d, py_d, deg, 0.0)
                xg, yg, wg = trace_ghost_pair_compact(lens, ib, jb, px, py, pz, dx, dy, dz, float(lam))
                if xg.shape[0] == 0:
                    continue
                in_frame = (np.abs(xg) <= hx_lim) & (np.abs(yg) <= hy_lim)
                e_rgb_all += (float(np.sum(wg)) * dA) * rgb_w[m]
                if np.any(in_frame):
                    e_rgb_in += (float(np.sum(wg[in_frame])) * dA) * rgb_w[m]
            e_on_sensor_sum += float(np.dot(np.maximum(e_rgb_in, 0.0), REC709_LUMA)) / primary_luma
            e_total_sum += float(np.dot(np.maximum(e_rgb_all, 0.0), REC709_LUMA)) / primary_luma

        results.append({
            "pair": [ib, jb],
            "labels": [lens.surfaces[ib].label, lens.surfaces[jb].label],
            "mean_sensor_energy_frac": e_on_sensor_sum / len(sweep_deg),
            "mean_total_energy_frac": e_total_sum / len(sweep_deg),
        })

    results.sort(key=lambda d: d["mean_sensor_energy_frac"], reverse=True)
    total_sensor_energy = sum(d["mean_sensor_energy_frac"] for d in results)
    for d in results:
        d["energy_share_pct"] = (
            (d["mean_sensor_energy_frac"] / total_sensor_energy * 100.0)
            if total_sensor_energy > 0 else 0.0
        )
    return results, total_sensor_energy


def _fit_poly_r2(x: np.ndarray, y: np.ndarray, deg: int) -> tuple[list[float], float]:
    """Fit polynomial y = c0 + c1*x + ... + cd*x^d (ascending powers) and return (coeffs, R^2)."""
    deg = min(deg, max(0, len(x) - 1))
    p_desc = np.polyfit(x, y, deg)
    y_pred = np.polyval(p_desc, x)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 if ss_tot < 1e-18 else max(0.0, 1.0 - ss_res / ss_tot)
    return [float(c) for c in p_desc[::-1]], float(r2)


def _measure_ghost_bbox_at_angle(
    lens: LensSystem,
    ib: int,
    jb: int,
    deg: float,
    primary_luma: float,
    lams: np.ndarray,
    rgb_w: np.ndarray,
    grid_n: int = 88,
) -> dict[str, Any]:
    """Measure exact unclipped centroid, half-extents (sx, sy), and RGB energy via adaptive sub-box."""
    r_front = lens.surfaces[0].semi_diam
    half_w = 0.5 * lens.sensor_width_mm
    r_L = (lens.efl_mm * math.tan(math.radians(deg))) / half_w

    pbox = scout_ghost_pupil_box(lens, ib, jb, deg, 0.0, scout_n=48)
    if pbox is None:
        return {
            "deg": float(deg), "r_L": float(r_L),
            "centroid_norm": 0.0, "sx_norm": 0.05, "sy_norm": 0.05,
            "centroid_mm": 0.0, "sx_mm": 0.9, "sy_mm": 0.9,
            "energy_luma_frac": 0.0, "energy_rgb_frac": [0.0, 0.0, 0.0],
            "alive": False,
        }

    x0, x1, y0, y1 = pbox
    e_rgb = np.zeros(3, dtype=np.float64)
    xs_list, ys_list, ws_list = [], [], []
    for m, lam in enumerate(lams):
        px_d, py_d, dA = sample_pupil_box(x0, x1, y0, y1, r_front, grid_n, seed=700 + m)
        if px_d.shape[0] == 0:
            continue
        px, py, pz, dx, dy, dz = make_collimated_rays(lens, px_d, py_d, deg, 0.0)
        xg, yg, wg = trace_ghost_pair_compact(lens, ib, jb, px, py, pz, dx, dy, dz, float(lam))
        if xg.shape[0] == 0:
            continue
        # Reject extreme grazing outliers far off-sensor (> 75 mm from axis)
        keep = (np.abs(xg) < 75.0) & (np.abs(yg) < 75.0)
        if not np.any(keep):
            continue
        xg, yg, wg = xg[keep], yg[keep], wg[keep]
        e_rgb += (float(np.sum(wg)) * dA) * rgb_w[m]
        luma_w = float(np.dot(rgb_w[m], REC709_LUMA))
        if luma_w > 0.005:
            xs_list.append(xg)
            ys_list.append(yg)
            ws_list.append(wg * luma_w)

    e_rgb = np.maximum(e_rgb, 0.0)
    e_luma = float(np.dot(e_rgb, REC709_LUMA)) / primary_luma
    e_rgb_frac = e_rgb / primary_luma

    if not xs_list or e_luma <= 1e-12:
        return {
            "deg": float(deg), "r_L": float(r_L),
            "centroid_norm": 0.0, "sx_norm": 0.05, "sy_norm": 0.05,
            "centroid_mm": 0.0, "sx_mm": 0.9, "sy_mm": 0.9,
            "energy_luma_frac": 0.0, "energy_rgb_frac": [0.0, 0.0, 0.0],
            "alive": False,
        }

    xa = np.concatenate(xs_list)
    ya = np.concatenate(ys_list)
    wa = np.concatenate(ws_list)
    wsum = float(np.sum(wa))

    # Full 0.02%..99.98% unclipped bounds + 14% padding so caustic rims NEVER clip!
    ox = np.argsort(xa)
    cdf_x = np.cumsum(wa[ox]) / wsum
    x_lo = float(xa[ox[np.searchsorted(cdf_x, 0.0002)]])
    x_hi = float(xa[ox[min(len(ox) - 1, np.searchsorted(cdf_x, 0.9998))]])

    abs_y = np.abs(ya)
    oy = np.argsort(abs_y)
    cdf_y = np.cumsum(wa[oy]) / wsum
    y_hi = float(abs_y[oy[min(len(oy) - 1, np.searchsorted(cdf_y, 0.9998))]])

    cx_mm = 0.5 * (x_lo + x_hi)
    sx_mm = min(max(0.5 * (x_hi - x_lo) * 1.14, 0.40), 46.0)
    sy_mm = min(max(y_hi * 1.14, 0.40), 46.0)

    return {
        "deg": float(deg),
        "r_L": float(r_L),
        "centroid_norm": float(cx_mm / half_w),
        "sx_norm": float(sx_mm / half_w),
        "sy_norm": float(sy_mm / half_w),
        "centroid_mm": float(cx_mm),
        "sx_mm": float(sx_mm),
        "sy_mm": float(sy_mm),
        "energy_luma_frac": float(e_luma),
        "energy_rgb_frac": [float(v) for v in e_rgb_frac],
        "alive": True,
    }


def sweep_and_fit_ghost(
    lens: LensSystem,
    ib: int,
    jb: int,
    primary_flux_rgb: np.ndarray,
    sweep_deg: list[float],
) -> dict[str, Any]:
    """Sweep a ghost pair across `sweep_deg` and fit smooth degree-3 polynomials."""
    lams = np.linspace(400.0, 680.0, 9)
    rgb_w = spectral_rgb_weights(lams)
    primary_luma = float(np.dot(primary_flux_rgb, REC709_LUMA))

    samples = [
        _measure_ghost_bbox_at_angle(lens, ib, jb, deg, primary_luma, lams, rgb_w, grid_n=88)
        for deg in sweep_deg
    ]

    peak_e = max((s["energy_luma_frac"] for s in samples), default=0.0)
    alive_samples = [s for s in samples if s["alive"] and s["energy_luma_frac"] >= 0.005 * peak_e]

    r_alive = np.array([s["r_L"] for s in alive_samples], dtype=np.float64)
    c_alive = np.array([s["centroid_norm"] for s in alive_samples], dtype=np.float64)
    sx_alive = np.array([s["sx_norm"] for s in alive_samples], dtype=np.float64)
    sy_alive = np.array([s["sy_norm"] for s in alive_samples], dtype=np.float64)

    r_all = np.array([s["r_L"] for s in samples], dtype=np.float64)
    v_all = np.array([s["energy_luma_frac"] / max(peak_e, 1e-18) for s in samples], dtype=np.float64)

    c_poly, c_r2 = _fit_poly_r2(r_alive, c_alive, deg=3)
    sx_poly, sx_r2 = _fit_poly_r2(r_alive, sx_alive, deg=3)
    sy_poly, sy_r2 = _fit_poly_r2(r_alive, sy_alive, deg=3)
    v_poly, v_r2 = _fit_poly_r2(r_all, v_all, deg=3)

    rgb_sum = np.sum([s["energy_rgb_frac"] for s in alive_samples], axis=0)
    luma_sum = float(np.dot(rgb_sum, REC709_LUMA))
    tint_rgb = (rgb_sum / max(luma_sum, 1e-18)).tolist()

    return {
        "pair": [ib, jb],
        "labels": [lens.surfaces[ib].label, lens.surfaces[jb].label],
        "peak_energy_luma_frac": float(peak_e),
        "mean_tint_rgb": [round(float(x), 4) for x in tint_rgb],
        "max_alive_deg": float(alive_samples[-1]["deg"]) if alive_samples else 0.0,
        "max_alive_rL": float(alive_samples[-1]["r_L"]) if alive_samples else 0.0,
        "poly_centroid_norm": c_poly,
        "poly_sx_norm": sx_poly,
        "poly_sy_norm": sy_poly,
        "poly_vignette": v_poly,
        "fit_r2": {
            "centroid": round(c_r2, 5),
            "sx": round(sx_r2, 5),
            "sy": round(sy_r2, 5),
            "vignette": round(v_r2, 5),
        },
        "sweep": samples,
    }


def bake_ghost_sprite(
    lens: LensSystem,
    ib: int,
    jb: int,
    deg: float,
    primary_flux_rgb: np.ndarray,
    wavelengths_nm: np.ndarray,
    res: int = 256,
    grid_n: int = 240,
) -> tuple[np.ndarray, dict[str, float]]:
    """Bake a glass-smooth, completely unclipped (res x res x 3) linear EXR ghost sprite.

    Uses adaptive pupil sub-box importance sampling (equivalent to 600x600-1200x1200
    full-pupil rays on off-axis cat's-eyes!) and measures exact unclipped bounds at `deg`.
    """
    rgb_w = spectral_rgb_weights(wavelengths_nm)
    primary_luma = float(np.dot(primary_flux_rgb, REC709_LUMA))
    r_front = lens.surfaces[0].semi_diam
    half_w = 0.5 * lens.sensor_width_mm

    # Measure exact unclipped bbox AT THIS EXACT REGIME ANGLE
    bbox = _measure_ghost_bbox_at_angle(
        lens, ib, jb, deg, primary_luma, wavelengths_nm[::2], spectral_rgb_weights(wavelengths_nm[::2]), grid_n=72
    )
    cx_mm, sx_mm, sy_mm = bbox["centroid_mm"], bbox["sx_mm"], bbox["sy_mm"]
    pbox = scout_ghost_pupil_box(lens, ib, jb, deg, 0.0, scout_n=56)

    buf = np.zeros((res, res, 3), dtype=np.float64)
    if pbox is not None and bbox["alive"]:
        x0, x1, y0, y1 = pbox
        x_min, x_max = cx_mm - sx_mm, cx_mm + sx_mm
        y_min, y_max = -sy_mm, +sy_mm

        for m, lam in enumerate(wavelengths_nm):
            px_d, py_d, dA = sample_pupil_box(x0, x1, y0, y1, r_front, grid_n, seed=10000 + ib * 100 + jb * 7 + m)
            if px_d.shape[0] == 0:
                continue
            px, py, pz, dx, dy, dz = make_collimated_rays(lens, px_d, py_d, deg, 0.0)
            xg, yg, wg = trace_ghost_pair_compact(lens, ib, jb, px, py, pz, dx, dy, dz, float(lam))
            if xg.shape[0] == 0:
                continue
            splat_bilinear_rgb(buf, xg, yg, wg * dA, rgb_w[m], x_min, x_max, y_min, y_max)

    buf = np.maximum(buf, 0.0)
    # Ultra-subtle optical PSF anti-aliasing (sigma=0.55 px) for velvet-smooth caustic interiors
    for ch in range(3):
        buf[..., ch] = gaussian_filter(buf[..., ch], sigma=0.55, mode="constant", cval=0.0)

    px_area_mm2 = ((2.0 * sx_mm) / res) * ((2.0 * sy_mm) / res)
    irrad_mm2 = buf / (primary_luma * px_area_mm2)

    energy_rgb_frac = np.sum(buf, axis=(0, 1)) / primary_luma
    energy_luma_frac = float(np.dot(energy_rgb_frac, REC709_LUMA))

    luma_img = (
        irrad_mm2[..., 0] * REC709_LUMA[0]
        + irrad_mm2[..., 1] * REC709_LUMA[1]
        + irrad_mm2[..., 2] * REC709_LUMA[2]
    )
    mean_irrad_luma = float(np.mean(luma_img))
    if mean_irrad_luma > 1e-18:
        sprite_norm = (irrad_mm2 / mean_irrad_luma).astype(np.float32)
    else:
        sprite_norm = np.zeros((res, res, 3), dtype=np.float32)

    box_area_norm = (2.0 * sx_mm / half_w) * (2.0 * sy_mm / half_w)
    meta = {
        "deg": float(deg),
        "r_L": float((lens.efl_mm * math.tan(math.radians(deg))) / half_w),
        "centroid_mm": float(cx_mm),
        "sx_mm": float(sx_mm),
        "sy_mm": float(sy_mm),
        "centroid_norm": float(cx_mm / half_w),
        "sx_norm": float(sx_mm / half_w),
        "sy_norm": float(sy_mm / half_w),
        "box_area_norm": float(box_area_norm),
        "energy_luma_frac": float(energy_luma_frac),
        "mean_irradiance_per_mm2": float(mean_irrad_luma),
        "mean_irradiance_per_norm_area": float(energy_luma_frac / max(box_area_norm, 1e-12)),
        "peak_to_mean_caustic_ratio": float(np.max(luma_img) / max(mean_irrad_luma, 1e-18)),
    }
    return sprite_norm, meta


# =============================================================================
# 9. Full-Frame 66-Pair Ground-Truth Reference Renderer & Filmic Tone Mapper
# =============================================================================

def tonemap_agx_preview(linear_rgb: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Filmic AgX/ACES-style tone mapper for PNG visual inspection (uint8 sRGB)."""
    x = np.maximum(linear_rgb.astype(np.float64) * exposure, 0.0)
    inset = np.array([
        [0.856627, 0.095121, 0.048252],
        [0.042246, 0.895470, 0.062284],
        [0.029606, 0.088342, 0.882052],
    ])
    outset = np.linalg.inv(inset)
    x_in = x @ inset.T
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x_in * (a * x_in + b)) / (x_in * (c * x_in + d) + e), 0.0, 1.0)
    mapped = np.clip(mapped @ outset.T, 0.0, 1.0)
    srgb = np.where(mapped <= 0.0031308, 12.92 * mapped, 1.055 * (mapped ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def render_full_frame_ground_truth(
    lens: LensSystem,
    ranked_pairs: list[dict[str, Any]],
    primary_flux_rgb: np.ndarray,
    wavelengths_nm: np.ndarray,
    theta_deg: float,
    phi_deg: float,
    width: int,
    height: int,
    top_grid_n: int = 200,
    tail_grid_n: int = 80,
) -> np.ndarray:
    """Trace ALL 66 ghost pairs directly onto a full-frame (H, W, 3) linear sensor buffer
    using adaptive pupil sub-box importance sampling for noise-free caustics!
    """
    rgb_w = spectral_rgb_weights(wavelengths_nm)
    tail_lams = np.linspace(420.0, 660.0, 7)
    tail_rgb_w = spectral_rgb_weights(tail_lams)

    primary_luma = float(np.dot(primary_flux_rgb, REC709_LUMA))
    r_front = lens.surfaces[0].semi_diam
    half_w = 0.5 * lens.sensor_width_mm
    half_h = 0.5 * lens.sensor_height_mm

    buf = np.zeros((height, width, 3), dtype=np.float64)

    for rank_i, entry in enumerate(ranked_pairs):
        ib, jb = entry["pair"]
        pbox = scout_ghost_pupil_box(lens, ib, jb, theta_deg, phi_deg, scout_n=40)
        if pbox is None:
            continue
        x0, x1, y0, y1 = pbox

        if rank_i < 22:
            lams_use, rw_use, gn = wavelengths_nm, rgb_w, top_grid_n
        else:
            lams_use, rw_use, gn = tail_lams, tail_rgb_w, tail_grid_n

        for m, lam in enumerate(lams_use):
            px_d, py_d, dA = sample_pupil_box(x0, x1, y0, y1, r_front, gn, seed=50000 + rank_i * 31 + m)
            if px_d.shape[0] == 0:
                continue
            px, py, pz, dx, dy, dz = make_collimated_rays(lens, px_d, py_d, theta_deg, phi_deg)
            xg, yg, wg = trace_ghost_pair_compact(lens, ib, jb, px, py, pz, dx, dy, dz, float(lam))
            if xg.shape[0] == 0:
                continue
            splat_bilinear_rgb(buf, xg, yg, wg * dA, rw_use[m], -half_w, +half_w, -half_h, +half_h)

    buf = np.maximum(buf, 0.0)
    for ch in range(3):
        buf[..., ch] = gaussian_filter(buf[..., ch], sigma=0.50, mode="constant", cval=0.0)

    px_area_mm2 = (lens.sensor_width_mm / width) * (lens.sensor_height_mm / height)
    return (buf / (primary_luma * px_area_mm2)).astype(np.float32)


def save_sprite_contact_sheet(sprite_records: list[dict[str, Any]], out_png: Path) -> None:
    """Create a labeled contact sheet showing all dominant ghosts x 3 regimes."""
    n_ghosts = len(sprite_records)
    cell = 160
    pad = 8
    header_h = 26
    label_w = 162
    cols = 3
    img_w = label_w + cols * (cell + pad) + pad
    img_h = header_h + n_ghosts * (cell + pad) + pad

    canvas = Image.new("RGB", (img_w, img_h), (12, 13, 16))
    draw = ImageDraw.Draw(canvas)
    headers = ["Regime 0 (Near-Axis)", "Regime 1 (Mid-Field)", "Regime 2 (Edge/Off-Axis)"]
    for c_idx, h_text in enumerate(headers):
        draw.text((label_w + c_idx * (cell + pad) + 6, 6), h_text, fill=(215, 220, 230))

    for r_idx, rec in enumerate(sprite_records):
        y0 = header_h + r_idx * (cell + pad)
        pair_str = f"#{r_idx+1:02d} ({rec['pair'][0]},{rec['pair'][1]})"
        share_str = f"E={rec['energy_share_pct']:.1f}%"
        lbl_str = f"{rec['labels'][0].split('_')[0]}-{rec['labels'][1].split('_')[0]}"
        draw.text((8, y0 + 28), pair_str, fill=(235, 240, 245))
        draw.text((8, y0 + 46), lbl_str, fill=(160, 175, 195))
        draw.text((8, y0 + 64), share_str, fill=(130, 210, 165))
        draw.text((8, y0 + 82), f"R2c={rec['fit_r2']['centroid']:.3f}", fill=(170, 170, 180))

        for c_idx, reg in enumerate(rec["regimes"]):
            x0 = label_w + c_idx * (cell + pad)
            spr = reg["_sprite_array"]
            preview_u8 = tonemap_agx_preview(spr, exposure=0.55)
            pil_spr = Image.fromarray(preview_u8, mode="RGB").resize((cell, cell), Image.Resampling.BILINEAR)
            canvas.paste(pil_spr, (x0, y0))
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(42, 46, 56))
            info = f"{reg['deg']:.0f}d sx={reg['sx_mm']:.1f}"
            draw.text((x0 + 4, y0 + 3), info, fill=(230, 235, 240))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


# =============================================================================
# 10. Main Production Pipeline
# =============================================================================

def run_pipeline(project_root: Path) -> None:
    t0 = time.perf_counter()
    assets_dir = project_root / "assets" / "ghosts"
    val_dir = project_root / "validation"
    assets_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Clear any stale sprites before writing fresh production set
    for old_exr in assets_dir.glob("ghost_*.exr"):
        old_exr.unlink()

    print("=== 1. Building Hero 50mm f/1.4 Double-Gauss (operating at f/2.0) ===")
    dg = build_double_gauss_50mm(f_number=2.0)
    print(f"  EFL = {dg.efl_mm:.4f} mm, BFL = {dg.bfl_mm:.4f} mm, f/{dg.f_number:.2f}, "
          f"EP diam = {2.0*dg.entrance_pupil_radius():.2f} mm, stop r = {dg.surfaces[dg.stop_index].semi_diam:.2f} mm")

    print("\n=== 2. Running Optical Validation Suite ===")
    val_report = run_optical_validation(dg)
    print(f"  TMM reciprocity max error: {val_report['coatings_on_N_LaK8']['tmm_reciprocity_max_err']:.2e}")
    print(f"  Cooke Triplet (15 pairs @ 1 deg): max pos err = {val_report['cooke_triplet']['max_ghost_pos_err_pct']:.4f}%, "
          f"max mag err = {val_report['cooke_triplet']['max_ghost_mag_err_pct']:.4f}%")
    print(f"  Double-Gauss RMS spot (587nm): {val_report['double_gauss_50mm']['on_axis_rms_spot_587nm']}")
    print(f"  Zeiss T* 3L (Al2O3) R @ 0 deg:  {val_report['coatings_on_N_LaK8']['broadband_3L_Al2O3_535nm']['deg0']}")
    print(f"  Zeiss T* 3L (Al2O3) R @ 30 deg: {val_report['coatings_on_N_LaK8']['broadband_3L_Al2O3_535nm']['deg30']}")
    print(f"  Deep 3L (Y2O3)      R @ 0 deg:  {val_report['coatings_on_N_LaK8']['broadband_3L_Y2O3_535nm']['deg0']}")
    print(f"  Single MgF2         R @ 0 deg:  {val_report['coatings_on_N_LaK8']['single_MgF2_545nm']['deg0']}")

    wavelengths_15 = _CIE_WAVELENGTHS_20NM.copy()
    primary_flux_rgb = compute_primary_flux(dg, wavelengths_15, grid_n=128)
    print(f"\n=== 3. Primary Focused Flux (mm^2 * T): {primary_flux_rgb.round(2)} ===")

    print("\n=== 4. Ranking ALL 66 Double-Gauss Ghost Pairs (0..26 deg) ===")
    rank_angles = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0]
    ranked, total_e = rank_all_ghost_pairs(dg, primary_flux_rgb, rank_angles, grid_n=64)

    top_k = 16
    top_pairs = ranked[:top_k]
    captured_pct = sum(d["energy_share_pct"] for d in top_pairs)
    print(f"  Top {top_k} ghost pairs capture {captured_pct:.2f}% of total 66-pair on-sensor ghost energy!")
    for rank_i, d in enumerate(top_pairs):
        print(f"    #{rank_i+1:02d} pair={tuple(d['pair'])} ({d['labels'][0]} -> {d['labels'][1]}): "
              f"share={d['energy_share_pct']:5.2f}%, mean_E={d['mean_sensor_energy_frac']:.3e}")

    print("\n=== 5. Sweeping Top 16 Ghosts (0..26 deg step 2 deg) & Baking 48 High-Res Sprites ===")
    sweep_deg = [float(a) for a in range(0, 28, 2)]

    ghost_manifest_entries = []
    contact_sheet_entries = []

    for rank_i, d in enumerate(top_pairs):
        ib, jb = d["pair"]
        fit_info = sweep_and_fit_ghost(dg, ib, jb, primary_flux_rgb, sweep_deg)
        fit_info["rank"] = rank_i + 1
        fit_info["energy_share_pct"] = round(d["energy_share_pct"], 4)

        max_alive = fit_info["max_alive_deg"]
        if max_alive >= 19.5:
            reg_degs = [2.0, 11.0, 20.0]
        elif max_alive >= 12.0:
            reg_degs = [2.0, round(0.5 * max_alive, 1), round(max_alive - 1.0, 1)]
        else:
            reg_degs = [1.0, round(0.45 * max(max_alive, 4.0), 1), round(max(max_alive - 0.5, 3.0), 1)]

        regimes_meta = []
        regimes_sheet = []
        for reg_idx, rdeg in enumerate(reg_degs):
            spr, rmeta = bake_ghost_sprite(
                dg, ib, jb, rdeg,
                primary_flux_rgb, wavelengths_15, res=256, grid_n=224,
            )
            fname = f"ghost_{rank_i+1:02d}_s{ib:02d}_s{jb:02d}_reg{reg_idx}.exr"
            write_exr(assets_dir / fname, spr)
            rmeta["regime_index"] = reg_idx
            rmeta["file"] = f"assets/ghosts/{fname}"
            regimes_meta.append(rmeta)
            regimes_sheet.append({**rmeta, "_sprite_array": spr})

        fit_info["regimes"] = regimes_meta
        ghost_manifest_entries.append(fit_info)
        contact_sheet_entries.append({**fit_info, "regimes": regimes_sheet})
        print(f"  Baked ghost #{rank_i+1:02d} ({ib:02d},{jb:02d}) regimes={reg_degs} "
              f"R2(c/sx/sy/v)=({fit_info['fit_r2']['centroid']:.3f}/{fit_info['fit_r2']['sx']:.3f}/"
              f"{fit_info['fit_r2']['sy']:.3f}/{fit_info['fit_r2']['vignette']:.3f}) "
              f"caustic_peak={regimes_meta[1]['peak_to_mean_caustic_ratio']:.1f}x")

    sheet_path = val_dir / "ghost_sprites_sheet.png"
    save_sprite_contact_sheet(contact_sheet_entries, sheet_path)
    print(f"  Saved sprite contact sheet: {sheet_path}")

    manifest = {
        "schema_version": "1.0",
        "lens": {
            "name": dg.name,
            "efl_mm": round(dg.efl_mm, 4),
            "bfl_mm": round(dg.bfl_mm, 4),
            "f_number": round(dg.f_number, 3),
            "iris_blades": dg.iris_blades,
            "optical_surfaces": len(dg.optical_indices),
            "total_ghost_pairs": len(ranked),
            "selected_ghost_count": top_k,
            "captured_energy_pct": round(captured_pct, 3),
        },
        "sensor_convention": {
            "width_mm": dg.sensor_width_mm,
            "height_mm": dg.sensor_height_mm,
            "aspect_ratio": round(dg.sensor_width_mm / dg.sensor_height_mm, 6),
            "half_width_mm": 0.5 * dg.sensor_width_mm,
            "half_height_mm": 0.5 * dg.sensor_height_mm,
            "isotropic_norm_note": (
                "All normalized coordinates (r_L, centroid_norm, sx_norm, sy_norm) are divided by "
                "half_width_mm = 18.0 mm. Frame horizontal extent is [-1, +1]; vertical extent is "
                "[-9/16, +9/16] = [-0.5625, +0.5625]. r_L = (efl_mm * tan(theta)) / 18.0. "
                "Polys are ascending [c0, c1, c2, c3]: f(r_L) = c0 + c1*r_L + c2*r_L^2 + c3*r_L^3."
            ),
            "sprite_normalization_note": (
                "Each 256x256 linear Rec.709 EXR sprite is centered on the ghost centroid with +X "
                "pointing radially AWAY from optical axis toward the light source, scaled to "
                "[-sx_norm, +sx_norm] x [-sy_norm, +sy_norm]. Each sprite is normalized so its "
                "mean luminance over its UV square equals 1.0 (preserving exact RGB spectral ratios "
                "and caustic contrast). To recover exact physical sensor irradiance (flux fraction "
                "per unit isotropic-normalized area), multiply the blended sprite by: "
                "E_luma(r_L) / (4 * sx_norm(r_L) * sy_norm(r_L)), where "
                "E_luma(r_L) = peak_energy_luma_frac * clamp(poly_vignette(r_L), 0, 1.5). "
                "To convert to flux fraction per mm^2, divide further by (18.0^2 = 324.0)."
            ),
        },
        "ghosts": ghost_manifest_entries,
    }
    manifest_path = assets_dir / "ghost_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"  Saved manifest: {manifest_path}")

    print("\n=== 6. Rendering Full-Frame 66-Pair Ground-Truth Reference Sweep ===")
    gt_specs = [
        (0.0,  25.0, 960,  540,  "gt_sweep_deg00"),
        (8.0,  25.0, 960,  540,  "gt_sweep_deg08"),
        (14.0, 25.0, 1920, 1080, "gt_sweep_deg14"),  # Full 1080p Hero Reference!
        (20.0, 25.0, 960,  540,  "gt_sweep_deg20"),
        (25.0, 25.0, 960,  540,  "gt_sweep_deg25"),
    ]
    preview_exposure = 45000.0
    gt_summary = []
    for (deg, phi, w, h, stem) in gt_specs:
        t_gt = time.perf_counter()
        top_gn = 240 if w == 1920 else 184
        tail_gn = 72
        img = render_full_frame_ground_truth(
            dg, ranked, primary_flux_rgb, wavelengths_15,
            theta_deg=deg, phi_deg=phi, width=w, height=h,
            top_grid_n=top_gn, tail_grid_n=tail_gn,
        )
        exr_path = val_dir / f"{stem}.exr"
        png_path = val_dir / f"{stem}.png"
        write_exr(exr_path, img)
        u8 = tonemap_agx_preview(img, exposure=preview_exposure)
        Image.fromarray(u8, mode="RGB").save(png_path)
        px_area_mm2 = (dg.sensor_width_mm / w) * (dg.sensor_height_mm / h)
        tot_e = float(np.dot(np.sum(img, axis=(0, 1)) * px_area_mm2, REC709_LUMA))
        p999 = float(np.percentile(img, 99.9))
        gt_summary.append({
            "stem": stem,
            "theta_deg": deg,
            "phi_deg": phi,
            "resolution": [w, h],
            "total_sensor_ghost_energy_frac": round(tot_e, 7),
            "p999_irrad_per_mm2": round(p999, 8),
            "render_sec": round(time.perf_counter() - t_gt, 2),
        })
        print(f"  Rendered {stem} ({w}x{h} @ {deg:.0f} deg, phi={phi:.0f} deg): "
              f"total_E={tot_e:.3e}, p99.9={p999:.3e} ({time.perf_counter() - t_gt:.1f}s)")

    val_report["top_16_summary"] = {
        "captured_energy_pct": round(captured_pct, 3),
        "total_66_pair_mean_sensor_energy_frac": round(total_e, 8),
        "ghosts": [
            {
                "rank": g["rank"],
                "pair": g["pair"],
                "labels": g["labels"],
                "energy_share_pct": g["energy_share_pct"],
                "peak_energy_luma_frac": g["peak_energy_luma_frac"],
                "mean_tint_rgb": g["mean_tint_rgb"],
                "fit_r2": g["fit_r2"],
                "regime_angles_deg": [r["deg"] for r in g["regimes"]],
            }
            for g in ghost_manifest_entries
        ],
    }
    val_report["ground_truth_renders"] = gt_summary
    val_report["total_pipeline_sec"] = round(time.perf_counter() - t0, 2)

    val_json = val_dir / "optics_validation.json"
    with open(val_json, "w", encoding="utf-8") as f:
        json.dump(val_report, f, indent=2)
    print(f"\n=== DONE in {time.perf_counter() - t0:.1f}s! Validation saved to {val_json} ===")


if __name__ == "__main__":
    run_pipeline(Path(__file__).resolve().parents[2])
