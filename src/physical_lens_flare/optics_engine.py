"""Optics core of the v3 photographic pipeline (contract: docs/V3_ARCHITECTURE.md).

Contents
- Schott Sellmeier glasses (extendable from the lens JSON) and dispersive thin-film materials.
- Exact 2x2 transfer-matrix (TMM) thin-film reflectance, evaluated at the local incidence angle (verified, unchanged).
- Shared iris: ``iris_sdf`` (9 curved blades, fixed physical blade radius) used by the ray tracer AND the diffraction engine.
- ``LensSystem`` + ``build_lens_from_json``: real lens (US 3,560,079 Ex. 1) + digital sensor stack + sensor surface.
- Verified numpy reference ray tracer (primary + 2-bounce ghosts). The production tracer is the numba kernel in
  ``ghost_renderer`` and is tested against this one.
- Camera-facing helpers: ``primary_image_xy``, ``source_dir_from_image_xy``, ``relative_illumination``,
  ``lateral_color_map``.

Frames: camera frame (+z = light travel, +x right, +y up in the final picture). The sensor sees an inverted image, so a
ray landing at sensor coordinates (xs, ys) is at picture coordinates (-xs, -ys). All ``*_xy`` helpers use PICTURE
coordinates in mm (centre of sensor = 0).
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numba
import numpy as np
from scipy.interpolate import PchipInterpolator

# =============================================================================
# 1. Glass catalogue (Sellmeier B1, B2, B3, C1, C2, C3; lambda in um)
# =============================================================================

SCHOTT_GLASSES: dict[str, tuple[float, float, float, float, float, float]] = {
    "AIR":      (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "N-BK7":    (1.03961212, 0.231792344, 1.01046945, 0.00600069867, 0.0200179144, 103.560653),
    "N-LaK8":   (1.33183167, 0.546623206, 1.19084015, 0.00620023871, 0.0216465439, 82.5827736),
    # glasses of US 3,560,079 Ex. 1 (SCHOTT catalogue; identical to research/lens/prescription.json)
    "N-BaSF2":  (1.53652081, 0.156971102, 1.30196815, 0.0108435729, 0.0562278762, 131.3397),
    "P-LaK35":  (1.3932426, 0.418882766, 1.043807, 0.00715959695, 0.0233637446, 88.3284426),
    "N-SF2":    (1.47343127, 0.163681849, 1.36920899, 0.0109019098, 0.0585683687, 127.404933),
    "N-SF15":   (1.57055634, 0.218987094, 1.50824017, 0.0116507014, 0.0597856897, 132.709339),
    "N-LaK12":  (1.17365704, 0.588992398, 0.978014394, 0.00577031797, 0.0200401678, 95.4873482),
}


def register_glass(name: str, sellmeier: tuple[float, ...] | list[float] | dict[str, float]) -> None:
    """Add (or overwrite) a glass. ``sellmeier`` = (B1,B2,B3,C1,C2,C3) or a dict with those keys."""
    if isinstance(sellmeier, dict):
        sellmeier = tuple(float(sellmeier[k]) for k in ("B1", "B2", "B3", "C1", "C2", "C3"))
    SCHOTT_GLASSES[name] = tuple(float(v) for v in sellmeier)  # type: ignore[assignment]


def refractive_index(glass: str, lam_nm: float | np.ndarray) -> np.ndarray | float:
    """Exact Sellmeier refractive index n(lam_nm)."""
    scalar = np.isscalar(lam_nm)
    if glass == "AIR":
        return 1.0 if scalar else np.ones_like(lam_nm, dtype=np.float64)
    B1, B2, B3, C1, C2, C3 = SCHOTT_GLASSES[glass]
    lam_um2 = (np.asarray(lam_nm, dtype=np.float64) * 1e-3) ** 2
    n2 = 1.0 + (B1 * lam_um2) / (lam_um2 - C1) + (B2 * lam_um2) / (lam_um2 - C2) + (B3 * lam_um2) / (lam_um2 - C3)
    n = np.sqrt(n2)
    return float(n) if scalar else n


# =============================================================================
# 2. Thin films: dispersive materials + exact 2x2 TMM
# =============================================================================

# Two-term Cauchy fits n = A + B / lam_um^2 to typical e-beam / IAD film indices (lower density than bulk), +-0.03.
# Orders of magnitude from refractiveindex.info film entries (MgF2: Dodge 1984; SiO2: Malitson 1965; Al2O3: Boidin
# 2016; TiO2: Siefke 2016; Ta2O5: Bright 2013; ZrO2: Wood & Nair 1990). The fits are NOT measurements of a vendor's film.
THIN_FILM_MATERIALS: dict[str, tuple[float, float]] = {
    "MgF2":  (1.3710, 0.0030),
    "SiO2":  (1.4478, 0.00336),
    "Al2O3": (1.6100, 0.0070),
    "ZrO2":  (1.9800, 0.0210),
    "Ta2O5": (2.0500, 0.0270),
    "TiO2":  (2.2100, 0.0420),
}


def film_index(spec: float | str, lam_nm: float) -> float:
    """Index of a coating layer: a float (constant) or a material name from THIN_FILM_MATERIALS."""
    if isinstance(spec, str):
        a, b = THIN_FILM_MATERIALS[spec]
        return a + b / (lam_nm * 1e-3) ** 2
    return float(spec)


@dataclass(frozen=True)
class ThinFilmCoating:
    """Dielectric stack ordered from the AIR side toward the GLASS substrate.

    layers: tuple of (material_name_or_index, physical_thickness_nm)
    """
    name: str
    layers: tuple[tuple[float | str, float], ...]


def make_uncoated() -> ThinFilmCoating:
    return ThinFilmCoating(name="uncoated", layers=())


def tmm_reflectance(
    n_inc: float,
    n_sub: float,
    cos_inc: np.ndarray | float,
    lam_nm: float,
    coating: ThinFilmCoating,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact polarized oblique reflectance (R_s, R_p, R_unpol, T_unpol) via 2x2 TMM (lossless films)."""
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
        for spec_k, d_k in layers:
            n_k = film_index(spec_k, lam_nm)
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
# 3. CIE 1931 2-deg colour matching -> linear Rec.709 (flat spectrum -> (1, 1, 1))
# =============================================================================

_CIE_WAVELENGTHS_20NM = np.array(
    [400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700], dtype=np.float64)
_CIE_X_BAR = np.array(
    [0.01431, 0.13438, 0.34828, 0.29080, 0.09564, 0.00490, 0.06327, 0.29040,
     0.59450, 0.91630, 1.06220, 0.85445, 0.44790, 0.16490, 0.04677, 0.01140], dtype=np.float64)
_CIE_Y_BAR = np.array(
    [0.00040, 0.00400, 0.02300, 0.06000, 0.13902, 0.32300, 0.71000, 0.95400,
     0.99500, 0.87000, 0.63100, 0.38100, 0.17500, 0.06100, 0.01700, 0.00410], dtype=np.float64)
_CIE_Z_BAR = np.array(
    [0.06785, 0.64560, 1.74706, 1.66920, 0.81295, 0.27200, 0.07825, 0.02030,
     0.00390, 0.00165, 0.00080, 0.00019, 0.00002, 0.00000, 0.00000, 0.00000], dtype=np.float64)

_XYZ_TO_REC709 = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
], dtype=np.float64)

REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def photopic_v(lam_nm: np.ndarray | float) -> np.ndarray:
    """CIE 1931 V(lambda) (linear interpolation of the 20 nm table)."""
    return np.interp(np.asarray(lam_nm, dtype=np.float64), _CIE_WAVELENGTHS_20NM, _CIE_Y_BAR)


def spectral_rgb_weights(wavelengths_nm: np.ndarray) -> np.ndarray:
    """(M, 3) linear Rec.709 weights, each channel normalised to sum 1 (a spectrally flat transfer -> (1, 1, 1))."""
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
# 4. Shared iris API (ONE definition for the tracer and the diffraction engine)
# =============================================================================

IRIS_BLADES = 9
IRIS_ROTATION_RAD = math.pi / 2.0      # canonical orientation: one blade edge normal points to +y
IRIS_BLADE_RADIUS_MM = 12.29           # fixed physical blade-edge radius = patent wide-open stop radius (set from JSON)


_SDF_NUMBA_MIN = 1 << 16


@numba.njit(parallel=True, cache=True)                 # no fastmath: bit-identical to the NumPy expression below
def _iris_sdf_flat(x, y, r, c, sn, kap, a1, a2, a3, out):
    for i in numba.prange(x.size):
        px = x[i] / r
        py = y[i] / r
        pp = px * px + py * py - 1.0
        best = -np.inf
        for k in range(c.size):
            q = px * c[k] + py * sn[k] - 1.0
            arg = 1.0 + a1 * q + a2 * pp
            if arg < 0.0:
                arg = 0.0
            sk = (kap * pp + a3 * q) / (1.0 + np.sqrt(arg))
            if sk > best:
                best = sk
        out[i] = best * r


def iris_sdf(x, y, r_stop, blades: int = IRIS_BLADES, curvature: float = 0.0, rotation: float = IRIS_ROTATION_RAD):
    """Signed distance to the iris edge (NEGATIVE inside, same unit as x, y, r_stop).

    The opening is the intersection of ``blades`` discs of radius R_b = r_stop / curvature whose boundary arcs touch
    the apothem circle (radius r_stop) at the edge-normal angles ``rotation + 2 pi k / blades``. ``curvature`` =
    r_stop / R_b is dimensionless: 0 -> straight blades (regular polygon of apothem r_stop), 1 -> a circle of radius
    r_stop. With a fixed physical blade radius, curvature = r_stop / IRIS_BLADE_RADIUS_MM, i.e. wide-open is round and a
    stopped-down iris is a rounded convex nonagon. Exact inside (distance to the nearest arc); outside it is the largest
    single-arc distance (exact next to an edge, under-estimates by <~10 % in the vertex wedges). ``rotation`` in rad.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    r = float(r_stop)
    if blades < 3:
        return np.hypot(x, y) - r
    kap = float(min(max(curvature, 0.0), 1.0))
    shape = np.broadcast(x, y).shape
    if math.prod(shape) >= _SDF_NUMBA_MIN:              # big grids (the PSF's pupil): same arithmetic, in parallel
        xb, yb = (np.ascontiguousarray(np.broadcast_to(v, shape)).ravel() for v in (x, y))
        ang = rotation + 2.0 * math.pi * np.arange(blades) / blades
        c = np.array([math.cos(a) for a in ang])
        sn = np.array([math.sin(a) for a in ang])
        out = np.empty(xb.size)
        _iris_sdf_flat(xb, yb, r, c, sn, kap, 2.0 * kap * (1.0 - kap), kap * kap, 2.0 * (1.0 - kap), out)
        return out.reshape(shape)
    px, py = x / r, y / r
    pp = px * px + py * py - 1.0
    best = np.full(np.broadcast(px, py).shape, -np.inf)
    for k in range(blades):
        a = rotation + 2.0 * math.pi * k / blades
        q = px * math.cos(a) + py * math.sin(a) - 1.0
        arg = np.maximum(1.0 + 2.0 * kap * (1.0 - kap) * q + kap * kap * pp, 0.0)
        s = (kap * pp + 2.0 * (1.0 - kap) * q) / (1.0 + np.sqrt(arg))
        best = np.maximum(best, s)
    return best * r


# =============================================================================
# 5. Lens data structures + JSON builder
# =============================================================================

@dataclass
class Surface:
    """Spherical optical surface, planar stop, or the sensor plane (kind='sensor', reflects with r_const)."""
    R: float
    t: float
    glass: str
    semi_diam: float
    coating: ThinFilmCoating
    is_stop: bool = False
    label: str = ""
    kind: str = "optical"          # 'optical' | 'stop' | 'sensor'
    r_const: float = 0.0           # sensor: effective specular reflectance
    group: str = "lens"            # 'lens' | 'stack' | 'sensor'


class LensSystem:
    """Sequential spherical lens + sensor stack, 9-blade curved iris stop (see ``iris_sdf``)."""

    def __init__(
        self,
        name: str,
        surfaces: list[Surface],
        sensor_width_mm: float = 36.0,
        sensor_height_mm: float = 20.25,
        iris_blades: int = IRIS_BLADES,
        iris_blade_radius_mm: float = IRIS_BLADE_RADIUS_MM,
        iris_rotation_rad: float = IRIS_ROTATION_RAD,
        f_number: float | None = None,
        die_half_mm: tuple[float, float] = (18.0, 12.0),
    ):
        self.name = name
        self.surfaces = surfaces
        self.sensor_width_mm = sensor_width_mm
        self.sensor_height_mm = sensor_height_mm
        self.iris_blades = iris_blades
        self.iris_blade_radius_mm = iris_blade_radius_mm
        self.iris_rotation_rad = iris_rotation_rad
        self.die_half_mm = die_half_mm
        self._chief_cache: dict[float, dict[str, np.ndarray]] = {}
        self._pack_cache: dict[Any, Any] = {}

        z = 0.0
        self.z_vertices: list[float] = []
        for s in surfaces:
            self.z_vertices.append(z)
            z += s.t
        sensor_list = [i for i, s in enumerate(surfaces) if s.kind == "sensor"]
        self.sensor_index = sensor_list[0] if sensor_list else -1
        self.n_refract = self.sensor_index if self.sensor_index >= 0 else len(surfaces)
        self.z_sensor = self.z_vertices[self.sensor_index] if self.sensor_index >= 0 else z
        self.n_lens = sum(1 for s in surfaces if s.group == "lens")

        self.optical_indices = [i for i, s in enumerate(surfaces) if s.kind == "optical"]
        stop_list = [i for i, s in enumerate(surfaces) if s.is_stop]
        self.stop_index = stop_list[0] if stop_list else -1

        self.efl_mm, self.bfl_mm, self.ep_z_mm, self.ep_mag = self.paraxial_metrics(587.5618)
        self.wide_open_stop_r = surfaces[self.stop_index].semi_diam if self.stop_index >= 0 else 0.0
        if f_number is not None and self.stop_index >= 0:
            self.set_f_number(f_number)
        else:
            self.f_number = self.efl_mm / (2.0 * self.entrance_pupil_radius())

    # -- f-number / iris --------------------------------------------------------------------------------------------
    def stop_radius_for(self, f_number: float) -> float:
        """Stop radius (mm) giving paraxial F/# = EFL / (2 r_EP), r_EP = r_stop * |ep_mag| (clipped at the wide-open stop)."""
        return min(self.efl_mm / (2.0 * f_number) / self.ep_mag, self.wide_open_stop_r)

    def set_f_number(self, f_number: float) -> None:
        """Set the iris so that the paraxial F/# (patent definition) equals ``f_number`` (not below the wide-open F/#)."""
        if self.stop_index < 0:
            return
        self.surfaces[self.stop_index].semi_diam = self.stop_radius_for(f_number)
        self.f_number = self.efl_mm / (2.0 * self.entrance_pupil_radius())

    def copy(self) -> "LensSystem":
        c = copy.copy(self)
        c.surfaces = [copy.copy(s) for s in self.surfaces]
        c._chief_cache = self._chief_cache      # chief rays do not depend on the stop radius: share
        c._pack_cache = {}
        return c

    @property
    def r_stop(self) -> float:
        return self.surfaces[self.stop_index].semi_diam

    @property
    def iris_curvature(self) -> float:
        """Dimensionless blade curvature r_stop / R_blade (1 = circle, ->0 polygon)."""
        return min(1.0, self.r_stop / self.iris_blade_radius_mm)

    def entrance_pupil_radius(self) -> float:
        if self.stop_index < 0:
            return self.surfaces[0].semi_diam
        return self.surfaces[self.stop_index].semi_diam * self.ep_mag

    def iris_sdf(self, x, y, r_stop: float | None = None):
        r = self.r_stop if r_stop is None else r_stop
        return iris_sdf(x, y, r, self.iris_blades, min(1.0, r / self.iris_blade_radius_mm), self.iris_rotation_rad)

    def iris_contains(self, x: np.ndarray, y: np.ndarray, r_stop: float) -> np.ndarray:
        """True inside the curved 9-blade opening (``iris_sdf`` <= 0)."""
        return self.iris_sdf(x, y, r_stop) <= 0.0

    # -- paraxial ---------------------------------------------------------------------------------------------------
    def paraxial_abcd(self, lam_nm: float = 587.5618, n_entries: int | None = None) -> np.ndarray:
        """System matrix on (y, u) from the first vertex plane to the last entry used (default: lens group only)."""
        surfs = self.surfaces[: (self.n_lens if n_entries is None else n_entries)]
        M = np.eye(2, dtype=np.float64)
        n_prev = 1.0
        for idx, s in enumerate(surfs):
            n_next = float(refractive_index(s.glass, lam_nm))
            c = 0.0 if not np.isfinite(s.R) else 1.0 / s.R
            power = (n_prev - n_next) * c / n_next
            M = np.array([[1.0, 0.0], [power, n_prev / n_next]]) @ M
            if idx < len(surfs) - 1:
                M = np.array([[1.0, s.t], [0.0, 1.0]]) @ M
            n_prev = n_next
        return M

    def paraxial_metrics(self, lam_nm: float = 587.5618) -> tuple[float, float, float, float]:
        """(EFL, BFL of the LENS GROUP in air, entrance-pupil z from vertex 1, |EP/stop radius ratio|)."""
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

    def paraxial_focus_offset_mm(self, lam_nm: float = 587.5618) -> float:
        """Distance from the sensor plane to the paraxial focus of the FULL chain (lens + stack); 0 = in focus."""
        M = self.paraxial_abcd(lam_nm, n_entries=self.sensor_index + 1)
        return float(-M[0, 0] / M[1, 0])

    def paraxial_ghost_abcd(self, i_bounce: int, j_bounce: int, lam_nm: float = 587.5618) -> np.ndarray:
        """Exact 2x2 paraxial ABCD matrix for a 2-bounce ghost (i_bounce > j_bounce); the sensor is a plane mirror."""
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
        for k in range(j_bounce + 1, self.n_refract):
            ni, nt = n_before(k), n_after[k]
            c = 0.0 if not np.isfinite(surfs[k].R) else 1.0 / surfs[k].R
            M = np.array([[1.0, 0.0], [(ni - nt) * c / nt, ni / nt]]) @ M
            if k < self.n_refract - 1:
                M = np.array([[1.0, surfs[k].t], [0.0, 1.0]]) @ M
        # propagate the last air gap to the sensor plane
        M = np.array([[1.0, surfs[self.n_refract - 1].t], [0.0, 1.0]]) @ M
        return M


DEFAULT_LENS_JSON = Path(__file__).with_name("data") / "us3560079_ex1.json"


def build_lens_from_json(path: str | Path = DEFAULT_LENS_JSON, f_number: float | None = None) -> LensSystem:
    """Build the lens + sensor stack from ``src/physical_lens_flare/data/us3560079_ex1.json`` and set the f-number.

    The JSON carries per-surface Sellmeier data (glasses missing from the catalogue are registered), named coating
    recipes (material/thickness lists evaluated with the TMM), the sensor stack, the sensor reflectance and the iris.
    """
    return build_lens_from_doc(json.loads(Path(path).read_text(encoding="utf-8")), f_number)


def build_lens_from_doc(doc: dict, f_number: float | None = None) -> LensSystem:
    """``build_lens_from_json`` for an already-parsed (possibly modified) lens document."""
    for name, cau in doc.get("materials", {}).items():
        THIN_FILM_MATERIALS[name] = (float(cau["cauchy_um"][0]), float(cau["cauchy_um"][1]))
    recipes = {
        k: ThinFilmCoating(name=k, layers=tuple((m, float(d)) for m, d in v["layers"]))
        for k, v in doc.get("coatings", {}).items()
    }
    surfaces: list[Surface] = []
    for e in doc["surfaces"]:
        key = e["glass_engine_key"]
        if key not in SCHOTT_GLASSES:
            register_glass(key, e["sellmeier"])
        coat = recipes[e["coating"]] if e.get("coating") not in (None, "none", "") else make_uncoated()
        kind = "sensor" if e.get("is_sensor") else ("stop" if e.get("is_stop") else "optical")
        surfaces.append(Surface(
            R=float("inf") if e["R_mm"] is None else float(e["R_mm"]),
            t=float(e["t_mm"]), glass=key, semi_diam=float(e["semi_diam_mm"]), coating=coat,
            is_stop=bool(e.get("is_stop", False)), label=e["label"], kind=kind,
            r_const=float(e.get("reflectance", 0.0)), group=e.get("group", "lens"),
        ))
    iris = doc["iris"]
    sens = doc.get("sensor", {})
    return LensSystem(
        name=doc["name"], surfaces=surfaces,
        sensor_width_mm=float(sens.get("crop_width_mm", 36.0)), sensor_height_mm=float(sens.get("crop_height_mm", 20.25)),
        iris_blades=int(iris["blades"]), iris_blade_radius_mm=float(iris["blade_radius_mm"]),
        iris_rotation_rad=math.radians(float(iris["rotation_deg"])), f_number=f_number,
        die_half_mm=(0.5 * float(sens.get("die_width_mm", 36.0)), 0.5 * float(sens.get("die_height_mm", 24.0))),
    )


# =============================================================================
# 6. Verified numpy reference tracer (extended: sensor mirror, iris_sdf)
# =============================================================================

def _intersect_surface_compact(
    px, py, pz, dx, dy, dz, z_v: float, R: float, semi_diam: float, is_stop: bool, lens: LensSystem,
    rect: tuple[float, float] | None = None,
):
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
    elif rect is not None:
        inside = (np.abs(hx) <= rect[0]) & (np.abs(hy) <= rect[1])
    else:
        inside = (hx * hx + hy * hy) <= (semi_diam * semi_diam)
    hit_ok &= inside
    return hx, hy, hz, nx, ny, nz, hit_ok


def _interact_surface_compact(
    dx, dy, dz, nx, ny, nz, w, n_inc: float, n_sub: float, lam_nm: float,
    coating: ThinFilmCoating, reverse_coating: bool, reflect: bool, r_const: float | None = None,
):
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

    if r_const is not None:
        R_v = np.full(N, r_const)
        T_v = 1.0 - R_v
    else:
        _, _, R_v, T_v = tmm_reflectance(n_inc, n_sub, cos_i, lam_nm, coating, reverse=reverse_coating)

    if reflect:
        w_new = w * R_v
        dx_new = dx + 2.0 * cos_i * nx
        dy_new = dy + 2.0 * cos_i * ny
        dz_new = dz + 2.0 * cos_i * nz
        inv_l = 1.0 / np.sqrt(dx_new * dx_new + dy_new * dy_new + dz_new * dz_new)
        return dx_new * inv_l, dy_new * inv_l, dz_new * inv_l, w_new, np.ones(N, dtype=bool)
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


def make_collimated_rays(lens: LensSystem, px_disk, py_disk, theta_deg: float, phi_deg: float = 0.0,
                         shift_to_front_aperture: bool = True):
    """Starting rays in air at z = -5 mm that pass through (px_disk, py_disk) at z = 0 (sensor-frame tilt direction)."""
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
    return px, py, pz, np.full_like(px, dx0), np.full_like(px, dy0), np.full_like(px, dz0)


def trace_primary(lens: LensSystem, px, py, pz, dx, dy, dz, lam_nm: float,
                  ignore_apertures: bool = False, return_stop: bool = False):
    """Sequential primary rays through lens + stack to the sensor plane. Returns (x, y, weight, valid[, stop_x])."""
    N = px.shape[0]
    idx = np.arange(N, dtype=np.int32)
    w = np.ones(N, dtype=np.float64)
    surfs = lens.surfaces
    n_after = [float(refractive_index(s.glass, lam_nm)) for s in surfs]
    stop_x = np.full(N, np.nan)
    n_prev = 1.0
    for k in range(lens.n_refract):
        s = surfs[k]
        if len(idx) == 0:
            break
        sd = 1e9 if ignore_apertures else s.semi_diam
        px, py, pz, nx, ny, nz, ok = _intersect_surface_compact(
            px, py, pz, dx, dy, dz, lens.z_vertices[k], s.R, sd, s.is_stop and not ignore_apertures, lens)
        if not np.all(ok):
            idx, px, py, pz, dx, dy, dz, nx, ny, nz, w = (
                idx[ok], px[ok], py[ok], pz[ok], dx[ok], dy[ok], dz[ok], nx[ok], ny[ok], nz[ok], w[ok])
        if len(idx) == 0:
            break
        if s.is_stop:
            stop_x[idx] = px
        n_next = n_after[k]
        if not s.is_stop:
            dx, dy, dz, w, ok2 = _interact_surface_compact(
                dx, dy, dz, nx, ny, nz, w, n_prev, n_next, lam_nm, s.coating,
                reverse_coating=(n_prev > n_next), reflect=False)
            if not np.all(ok2):
                idx, px, py, pz, dx, dy, dz, w = (
                    idx[ok2], px[ok2], py[ok2], pz[ok2], dx[ok2], dy[ok2], dz[ok2], w[ok2])
        n_prev = n_next

    x_out = np.zeros(N)
    y_out = np.zeros(N)
    w_out = np.zeros(N)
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
    if return_stop:
        return x_out, y_out, w_out, v_out, stop_x
    return x_out, y_out, w_out, v_out


def trace_ghost_pair_compact(
    lens: LensSystem, i_bounce: int, j_bounce: int, px, py, pz, dx, dy, dz, lam_nm: float,
    return_survivor_indices: bool = False,
):
    """Exact 3D non-paraxial 2-bounce ghost (reflect at i, then j < i, then forward). i may be the sensor mirror.
    Returns only the surviving rays (x_sensor, y_sensor, weight[, original indices])."""
    surfs = lens.surfaces
    n_after = [float(refractive_index(s.glass, lam_nm)) for s in surfs]

    def n_before(idx_s: int) -> float:
        return 1.0 if idx_s == 0 else n_after[idx_s - 1]

    idx = np.arange(px.shape[0], dtype=np.int32) if return_survivor_indices else None
    w = np.ones(px.shape[0], dtype=np.float64)
    empty = np.empty(0, dtype=np.float64)

    def _empty():
        return (empty, empty, empty, np.empty(0, dtype=np.int32)) if return_survivor_indices else (empty, empty, empty)

    def _step(k: int, ni: float, nt: float, reflect: bool) -> bool:
        nonlocal px, py, pz, dx, dy, dz, w, idx
        if px.shape[0] == 0:
            return False
        s = surfs[k]
        is_sensor = s.kind == "sensor"
        px, py, pz, nx, ny, nz, ok = _intersect_surface_compact(
            px, py, pz, dx, dy, dz, lens.z_vertices[k], s.R, s.semi_diam, s.is_stop and not reflect, lens,
            rect=lens.die_half_mm if is_sensor else None)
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
                dx, dy, dz, nx, ny, nz, w, ni, nt, lam_nm, s.coating, reverse_coating=(ni > nt), reflect=reflect,
                r_const=s.r_const if is_sensor else None)
            if not np.all(ok2):
                px, py, pz = px[ok2], py[ok2], pz[ok2]
                dx, dy, dz = dx[ok2], dy[ok2], dz[ok2]
                w = w[ok2]
                if idx is not None:
                    idx = idx[ok2]
        return px.shape[0] > 0

    for k in range(i_bounce):
        if not _step(k, n_before(k), n_after[k], reflect=False):
            return _empty()
    if not _step(i_bounce, n_before(i_bounce), n_after[i_bounce], reflect=True):
        return _empty()
    for k in range(i_bounce - 1, j_bounce, -1):
        if not _step(k, n_after[k], n_before(k), reflect=False):
            return _empty()
    if not _step(j_bounce, n_after[j_bounce], n_before(j_bounce), reflect=True):
        return _empty()
    for k in range(j_bounce + 1, lens.n_refract):
        if not _step(k, n_before(k), n_after[k], reflect=False):
            return _empty()

    ok_dz = dz > 1e-9
    s_end = np.where(ok_dz, (lens.z_sensor - pz) / np.where(ok_dz, dz, 1.0), -1.0)
    ok_fin = ok_dz & (s_end > 0.0)
    xg = px[ok_fin] + s_end[ok_fin] * dx[ok_fin]
    yg = py[ok_fin] + s_end[ok_fin] * dy[ok_fin]
    wg = w[ok_fin]
    if return_survivor_indices:
        return xg, yg, wg, idx[ok_fin]
    return xg, yg, wg


def all_ghost_pairs(lens: LensSystem) -> list[tuple[int, int]]:
    """All two-bounce paths (i > j): every optical surface of lens + stack, plus the sensor mirror as the deepest i."""
    idx = list(lens.optical_indices)
    if lens.sensor_index >= 0:
        idx.append(lens.sensor_index)
    n_opt = len(lens.optical_indices)
    pairs = [(idx[a], idx[b]) for a in range(len(idx)) for b in range(a) if b < n_opt]
    return pairs


# =============================================================================
# 7. Camera-facing helpers: chief rays, image mapping, vignetting, lateral colour
# =============================================================================

_THETA_TABLE_MAX_DEG = 32.0


def _meridional_trace(lens: LensSystem, x0: np.ndarray, theta: np.ndarray, lam_nm: float):
    """Meridional (x-z plane) rays through (x0, 0, 0) with tilt theta; apertures ignored. -> (stop_x, sensor_x)."""
    st, ct = np.sin(theta), np.cos(theta)
    px = x0 - (st / ct) * 5.0
    zero = np.zeros_like(px)
    xs, _, _, valid, stop_x = trace_primary(
        lens, px, zero.copy(), np.full_like(px, -5.0), st.copy(), zero.copy(), ct.copy(), lam_nm,
        ignore_apertures=True, return_stop=True)
    xs = np.where(valid, xs, np.nan)
    return stop_x, xs


def _chief_table(lens: LensSystem, lam_nm: float) -> dict[str, np.ndarray]:
    """Real chief rays (through the stop centre) at 0.5 deg steps: launch offset x0(theta) and sensor height h(theta)."""
    key = round(float(lam_nm), 3)
    tab = lens._chief_cache.get(key)
    if tab is not None:
        return tab
    theta = np.radians(np.arange(0.0, _THETA_TABLE_MAX_DEG + 1e-9, 0.5))
    xa = -np.tan(theta) * lens.ep_z_mm
    xb = xa + 0.2
    fa, _ = _meridional_trace(lens, xa, theta, lam_nm)
    fb, _ = _meridional_trace(lens, xb, theta, lam_nm)
    for _ in range(14):
        den = np.where(np.abs(fb - fa) < 1e-14, 1e-14, fb - fa)
        xc = xb - fb * (xb - xa) / den
        xa, fa = xb, fb
        xb = xc
        fb, _ = _meridional_trace(lens, xb, theta, lam_nm)
        if np.nanmax(np.abs(fb)) < 1e-11:
            break
    _, h = _meridional_trace(lens, xb, theta, lam_nm)
    ok = np.isfinite(h) & np.isfinite(xb)
    tab = {"theta": theta[ok], "h": h[ok], "x0": xb[ok]}
    tab["h_of_theta"] = PchipInterpolator(tab["theta"], tab["h"])  # type: ignore[assignment]
    tab["theta_of_h"] = PchipInterpolator(tab["h"], tab["theta"])  # type: ignore[assignment]
    tab["x0_of_theta"] = PchipInterpolator(tab["theta"], tab["x0"])  # type: ignore[assignment]
    lens._chief_cache[key] = tab
    return tab


def primary_image_xy(lens: LensSystem, d_cam, lam_nm: float = 550.0):
    """Real chief-ray image position (PICTURE mm, centre 0, +x right, +y up) of light travelling along ``d_cam``.

    ``d_cam`` (..., 3) = unit(ish) light-travel direction in the camera frame, on-axis = (0, 0, 1). Uses the tabulated
    real chief rays (rotationally symmetric lens). Returns (x_mm, y_mm); scalars for a single direction.
    """
    d = np.asarray(d_cam, dtype=np.float64)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    theta = np.arccos(np.clip(d[..., 2], -1.0, 1.0))
    tab = _chief_table(lens, lam_nm)
    if np.any(theta > tab["theta"][-1] + 1e-12):
        raise ValueError(f"field angle {math.degrees(float(np.max(theta))):.2f} deg is beyond the lens coverage")
    h = tab["h_of_theta"](theta)
    psi = np.arctan2(d[..., 1], d[..., 0])            # travel direction azimuth; sensor point lies along it
    xs, ys = h * np.cos(psi), h * np.sin(psi)
    x_pic, y_pic = -xs, -ys
    if d.ndim == 1:
        return float(x_pic), float(y_pic)
    return x_pic, y_pic


def source_dir_from_image_xy(lens: LensSystem, x_mm, y_mm, lam_nm: float = 550.0) -> np.ndarray:
    """Chief-ray travel direction ``d_cam`` (..., 3) that images to picture position (x_mm, y_mm) (inverse of
    ``primary_image_xy``; real chief rays)."""
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    tab = _chief_table(lens, lam_nm)
    h = np.hypot(x, y)
    if np.any(h > tab["h"][-1] + 1e-9):
        raise ValueError("image position is beyond the lens coverage")
    theta = tab["theta_of_h"](h)
    phi = np.arctan2(y, x)                             # picture azimuth; light travels the opposite way
    d = np.stack([-np.sin(theta) * np.cos(phi), -np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
    return d


def lateral_color_map(lens: LensSystem, wavelengths_nm=None, n_r: int = 64, lam_ref_nm: float = 550.0,
                      r_max_mm: float | None = None) -> dict[str, Any]:
    """Lateral chromatic aberration from real chief rays.

    Returns a dict: ``r_ref_mm`` (n_r,) reference-wavelength image heights; ``theta_deg``; ``wavelengths_nm``;
    ``scale`` (n_lam, n_r) = h_lambda(theta) / h_ref(theta) (an image point at reference radius r is imaged at radius
    r * scale by wavelength lambda); ``rgb_scale`` (3, n_r) spectral_rgb_weights-weighted channel scale (R, G, B).
    Use np.interp(r_mm, r_ref_mm, rgb_scale[c]) per pixel radius.
    """
    lams = np.linspace(400.0, 700.0, 13) if wavelengths_nm is None else np.asarray(wavelengths_nm, float)
    ref = _chief_table(lens, lam_ref_nm)
    r_max = float(0.5 * math.hypot(lens.sensor_width_mm, lens.sensor_height_mm)) if r_max_mm is None else r_max_mm
    r_max = min(r_max, float(ref["h"][-1]))
    r_ref = np.linspace(0.0, r_max, n_r)
    theta = ref["theta_of_h"](r_ref)
    scale = np.ones((len(lams), n_r))
    for i, lam in enumerate(lams):
        h_l = _chief_table(lens, float(lam))["h_of_theta"](theta)
        with np.errstate(invalid="ignore", divide="ignore"):
            scale[i] = np.where(r_ref > 1e-6, h_l / np.maximum(r_ref, 1e-6), np.nan)
        scale[i, 0] = scale[i, 1] if n_r > 1 else 1.0
    w = spectral_rgb_weights(lams)                      # (n_lam, 3), channel sums = 1
    rgb_scale = (w.T @ scale)
    return {"r_ref_mm": r_ref, "theta_deg": np.degrees(theta), "wavelengths_nm": lams, "lam_ref_nm": lam_ref_nm,
            "scale": scale, "rgb_scale": rgb_scale}


def relative_illumination(lens: LensSystem, width: int, height: int, f_number: float | None = None,
                          n_nodes: tuple[int, int] = (33, 19), rays_per_node: int = 4096) -> np.ndarray:
    """Relative illumination map (height, width) float32, 1 on axis: image irradiance of a uniform-radiance scene.

    E(x, y) ~ cos(theta) * P(theta) / J(theta) where P = real-ray transmitted power through the front aperture
    (mechanical vignetting + coatings + sensor-stack transmission, all from traced rays, photopic weighted) and
    J = |d(image area)/d(solid angle)| of the real chief-ray mapping (gives the cos^3 and the real distortion), i.e.
    cos^4 for an ideal lens. ``f_number`` (default: lens as is) sets the iris. Evaluated at ``n_nodes`` field nodes and
    bilinearly interpolated to pixel centres.
    """
    from . import ghost_renderer as gr
    lens = lens.copy()
    if f_number is not None:
        lens.set_f_number(f_number)
    hw, hh = 0.5 * lens.sensor_width_mm, 0.5 * lens.sensor_height_mm
    xs = np.linspace(-hw, hw, n_nodes[0])
    ys = np.linspace(-hh, hh, n_nodes[1])
    tab = _chief_table(lens, 550.0)
    h_nodes = np.hypot(*np.meshgrid(xs, ys))
    th = tab["theta_of_h"](h_nodes)
    hp = tab["h_of_theta"].derivative()(th)           # dh/dtheta
    with np.errstate(invalid="ignore", divide="ignore"):
        jac = np.where(th > 1e-6, h_nodes * hp / np.sin(np.maximum(th, 1e-6)), hp * hp)
    p_nodes = np.empty_like(h_nodes)
    lam_set = np.array([440.0, 500.0, 550.0, 600.0, 650.0])
    v = photopic_v(lam_set)
    v = v / v.sum()
    dirs = np.array([source_dir_from_image_xy(lens, x, y) for y in ys for x in xs])
    pw = gr.primary_power_batch(lens, dirs, lam_set, n_rays=rays_per_node)          # one batched trace for all nodes
    for j in range(len(ys)):
        for i in range(len(xs)):
            p_nodes[j, i] = float(np.dot(v, pw[j * len(xs) + i]))
    ri_nodes = np.cos(th) * p_nodes / jac
    ri_nodes /= ri_nodes[n_nodes[1] // 2, n_nodes[0] // 2]
    from scipy.ndimage import map_coordinates
    px = (np.arange(width) + 0.5) / width * lens.sensor_width_mm - hw          # picture x of pixel centres
    py = hh - (np.arange(height) + 0.5) / height * lens.sensor_height_mm       # picture y (row 0 = top)
    fx = (px - xs[0]) / (xs[-1] - xs[0]) * (n_nodes[0] - 1)
    fy = (py - ys[0]) / (ys[-1] - ys[0]) * (n_nodes[1] - 1)
    gy, gx = np.meshgrid(fy, fx, indexing="ij")
    return map_coordinates(ri_nodes, [gy, gx], order=1, mode="nearest").astype(np.float32)


def coverage_radius_mm(lens: LensSystem, lam_nm: float = 550.0) -> float:
    """Largest image height (mm) the real chief-ray mapping covers (the traced field limit of this lens model)."""
    return float(_chief_table(lens, lam_nm)["h"][-1])
