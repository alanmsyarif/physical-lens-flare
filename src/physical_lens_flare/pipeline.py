"""One call from a scene-linear render plus its light sources to the flared camera image. No Blender import here.

    cam = CameraModel.from_blender_fit(1920, 1080, focal_mm=50, sensor_width_mm=36)
    srcs = [sources.sun_source(cam, d_cam, irradiance_rgb, math.radians(0.53), visibility=...)]
    out, info = render_flare(hdr, srcs, cam, f_number=5.6)

The lens is the one real lens of this project (US 3,560,079 Ex. 1, 50 mm). A camera with another focal length is matched by
the field of view: the lens is put behind a virtual sensor scaled by 50 mm / focal (and the sensor die with it), so every
direction lands on the same pixel as in the pinhole render. Wider than the lens's image circle is reported, not hidden.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import camera_chain as cc
from . import diffraction_engine as de
from . import ghost_renderer as gr
from . import optics_engine as oe
from .lenses import DEFAULT_LENS, LensSpec, as_spec
from .sources import CameraModel, FlareSource, add_to_plate
NOMINAL_FOCAL_MM = 50.0          # the patent example scaled to 50 mm (EFL 49.9994 mm, research/lens/REPORT.md)
DIM_GHOST_REL = 0.01             # warn when a source's brightest ghost pixel is below 1 % of the frame's median brightness
GHOST_CACHE_MB = 256             # traced ghost layers kept in memory (a 1920x1080 layer is 25 MB)


class _GhostCache:
    """Ghost layers by everything they depend on: the lens optics (coating, filter, sensor stack; not dust, roughness or
    veil), f-stop, light direction, frame and sensor size, quality and seed. Intensity, veiling glare, vignetting, noise
    and ISO act later in the chain, so changing them re-uses the traced layers. Least recently used out first."""

    def __init__(self, max_bytes):
        self.max_bytes, self.items, self.hits, self.misses = max_bytes, {}, 0, 0

    @staticmethod
    def key(spec, f_number, d_cam, camera, sensor_wh, quality, seed):
        return (spec.json_path, spec.coating, spec.front_filter, spec.sensor_reflectance, round(float(f_number), 6),
                tuple(round(float(v), 12) for v in d_cam), camera.width, camera.height,
                tuple(round(float(v), 9) for v in sensor_wh), quality, seed)

    def get(self, key, make):
        if key in self.items:
            self.hits += 1
            self.items[key] = self.items.pop(key)            # most recent last
            return self.items[key]
        self.misses += 1
        val = make()
        self.items[key] = val
        while len(self.items) > 1 and sum(v[0].nbytes for v in self.items.values()) > self.max_bytes:
            self.items.pop(next(iter(self.items)))
        return val

    def clear(self):
        self.items.clear()


GHOST_CACHE = _GhostCache(GHOST_CACHE_MB * 2 ** 20)


@dataclass
class LensProducts:
    lens: oe.LensSystem
    efl: float
    psf: np.ndarray
    veil: np.ndarray
    ri: np.ndarray
    lca: dict
    sensor_width_mm: float
    seconds: float
    coverage_mm: float               # image height the lens model covers (chief rays traced to 28 deg)


def virtual_sensor(camera: CameraModel) -> tuple[float, float]:
    """(width, height) mm of the sensor behind the 50 mm lens that gives the camera's field of view."""
    k = NOMINAL_FOCAL_MM / camera.focal_mm
    return camera.sensor_width_mm * k, camera.sensor_height_mm * k


@lru_cache(maxsize=4)
def coverage_radius_mm(lens_json=DEFAULT_LENS) -> float:
    return oe.coverage_radius_mm(as_spec(lens_json).build())


def coverage_warning(camera: CameraModel, lens_json=DEFAULT_LENS) -> str | None:
    w, h = virtual_sensor(camera)
    half_diag, cov = 0.5 * math.hypot(w, h), coverage_radius_mm(lens_json)
    if half_diag > cov:
        f_min = camera.focal_mm * half_diag / cov
        return (f"the camera's field of view ({camera.focal_mm:g} mm on a {camera.sensor_width_mm:g} mm wide frame) is wider "
                f"than the lens model covers; the frame corners get the vignetting of the lens's edge (a dark ring). Use "
                f"{math.ceil(f_min)} mm or longer for the real lens all the way into the corners, or turn lens vignetting off")
    return None


RI_NODES = (33, 19)              # relative-illumination field nodes; draft (live updates) uses RI_NODES_DRAFT: <= 0.22 %
RI_NODES_DRAFT = (17, 10)        # different (research/speed/REPORT.md)


def _relative_illumination_clamped(lens, width, height, f_number, cov, n_nodes=RI_NODES):
    """relative_illumination over the whole frame. Where the frame reaches past the covered image height the lens model
    has no rays: there the map uses the lens's radial profile (rotationally symmetric optics) held at the covered radius."""
    hw, hh = 0.5 * lens.sensor_width_mm, 0.5 * lens.sensor_height_mm
    if math.hypot(hw, hh) <= 0.999 * cov:
        return oe.relative_illumination(lens, width, height, f_number, n_nodes=n_nodes)
    strip = lens.copy()
    r_max = 0.999 * cov
    strip.sensor_width_mm, strip.sensor_height_mm = 2 * r_max, 1e-3
    n = 1025
    prof = oe.relative_illumination(strip, n, 1, f_number, n_nodes=(65, 3))[0]
    r_prof = np.abs((np.arange(n) + 0.5) / n * 2 * r_max - r_max)
    order = np.argsort(r_prof)
    x = (np.arange(width) + 0.5) / width * 2 * hw - hw
    y = hh - (np.arange(height) + 0.5) / height * 2 * hh
    r = np.minimum(np.hypot(*np.meshgrid(x, y)), r_max)
    return np.interp(r, r_prof[order], prof[order]).astype(np.float32)


# Three cache levels, so a control only recomputes what depends on it (1920x1080: each kernel is ~100 MB, hence the small
# sizes): the optics (lens, relative illumination, lateral colour, diffraction pattern) by coating / filter / f-stop /
# frame; the PSF adds dust and roughness scatter to that; the veil adds the veiling glare index to the PSF.
def _sized_lens(spec: LensSpec, f_number, sensor_w, sensor_h):
    lens = spec.build(f_number)
    k = sensor_w / lens.sensor_width_mm
    if abs(k - 1.0) > 1e-12 or abs(sensor_h - lens.sensor_height_mm) > 1e-12:
        lens.die_half_mm = (lens.die_half_mm[0] * k, lens.die_half_mm[1] * k)
        lens.sensor_width_mm, lens.sensor_height_mm = sensor_w, sensor_h
    return lens


@lru_cache(maxsize=2)
def _diffraction_cached(geometry: LensSpec, f_number: float, width: int, height: int, sensor_w: float, sensor_h: float):
    """The aperture's diffraction pattern: iris shape and pupil only, so the same for every coating."""
    lens = _sized_lens(geometry, f_number, sensor_w, sensor_h)
    sdf, efl = de.lens_iris(lens, f_number)
    dk, dctx = de.diffraction_kernel(width, sensor_w / width, f_number, efl_mm=efl, iris_sdf=sdf, height_px=height)
    return dk, dctx


@lru_cache(maxsize=4)
def _optics_cached(optics: LensSpec, f_number: float, width: int, height: int, sensor_w: float, sensor_h: float,
                   draft: bool = False):
    t0 = time.perf_counter()
    lens = _sized_lens(optics, f_number, sensor_w, sensor_h)
    efl = lens.efl_mm
    dk, dctx = _diffraction_cached(_geometry_only(optics), f_number, width, height, sensor_w, sensor_h)
    cov = oe.coverage_radius_mm(lens)
    ri = _relative_illumination_clamped(lens, width, height, f_number, cov, RI_NODES_DRAFT if draft else RI_NODES)
    lca = oe.lateral_color_map(lens)
    return dict(lens=lens, efl=efl, dk=dk, dctx=dctx, ri=ri, lca=lca, cov=cov, seconds=time.perf_counter() - t0)


def _optics_only(spec: LensSpec) -> LensSpec:
    return LensSpec(json_path=spec.json_path, coating=spec.coating, front_filter=spec.front_filter,
                    sensor_reflectance=spec.sensor_reflectance)


def _geometry_only(spec: LensSpec) -> LensSpec:
    """What the iris and pupil depend on: the lens prescription and a filter in front, not the coatings."""
    return LensSpec(json_path=spec.json_path, front_filter=spec.front_filter)


def _psf_only(spec: LensSpec) -> LensSpec:
    """What the PSF depends on: the diffraction pattern (geometry) plus dust and roughness scatter."""
    return LensSpec(json_path=spec.json_path, front_filter=spec.front_filter, dust_level=spec.dust_level,
                    roughness_nm=spec.roughness_nm)


def _veil_only(spec: LensSpec) -> LensSpec:
    return LensSpec(json_path=spec.json_path, front_filter=spec.front_filter, dust_level=spec.dust_level,
                    roughness_nm=spec.roughness_nm, vgi_pct=spec.vgi_pct)


@lru_cache(maxsize=2)
def _psf_cached(spec: LensSpec, f_number, width, height, sensor_w, sensor_h):
    dk, dctx = _diffraction_cached(_geometry_only(spec), f_number, width, height, sensor_w, sensor_h)
    t0 = time.perf_counter()
    return de.add_scatter(dk, dctx, spec.dust_level, spec.roughness_nm), time.perf_counter() - t0


@lru_cache(maxsize=2)
def _veil_cached(spec: LensSpec, f_number, width, height, sensor_w, sensor_h):
    _, dctx = _diffraction_cached(_geometry_only(spec), f_number, width, height, sensor_w, sensor_h)
    psf, _ = _psf_cached(_psf_only(spec), f_number, width, height, sensor_w, sensor_h)
    t0 = time.perf_counter()
    return de.veiling_psf(width, sensor_w / width, efl_mm=dctx["efl_mm"], height_px=height, psf=psf,
                          vgi_pct=spec.vgi_pct), time.perf_counter() - t0


def _products_cached(spec: LensSpec, f_number: float, width: int, height: int, sensor_w: float, sensor_h: float,
                     draft: bool = False):
    args = (f_number, width, height, sensor_w, sensor_h)
    o = _optics_cached(_optics_only(spec), *args, draft)
    psf, t_psf = _psf_cached(_psf_only(spec), *args)
    veil, t_veil = _veil_cached(_veil_only(spec), *args)
    return LensProducts(o["lens"], o["efl"], psf, veil, o["ri"], o["lca"], sensor_w, o["seconds"] + t_psf + t_veil,
                        o["cov"])


def lens_products(camera: CameraModel, f_number: float, lens_json=DEFAULT_LENS, draft: bool = False) -> LensProducts:
    """Per-(lens, f-number, frame size) products: lens, PSF, veil, relative illumination, lateral colour. Cached."""
    w, h = virtual_sensor(camera)
    return _products_cached(as_spec(lens_json), float(f_number), camera.width, camera.height, float(w), float(h), draft)


MAX_SUPERSAMPLE = 8


@lru_cache(maxsize=32)
def supersample_factor(camera: CameraModel, f_number: float, lens_json=DEFAULT_LENS) -> int:
    """Smallest integer k for which the frame's pixel pitch / k resolves the diffraction core at this f-number (the PSF
    needs its near zone >= 8 px). 1 for the hero frames; small previews at wide apertures need 2-4."""
    for k in range(1, MAX_SUPERSAMPLE + 1):
        try:
            c = _scaled_camera(camera, k)                 # only the diffraction pattern can be too coarse
            w, h = virtual_sensor(c)
            spec = as_spec(lens_json)
            _diffraction_cached(_geometry_only(spec), float(f_number),
                                c.width, c.height, float(w), float(h))
            return k
        except ValueError as e:
            if "too coarse" not in str(e):
                raise
    raise ValueError(f"frame of {camera.width} px is too coarse for f/{f_number:g} even at {MAX_SUPERSAMPLE}x supersampling")


def _scaled_camera(camera: CameraModel, k: int) -> CameraModel:
    return camera if k == 1 else CameraModel(camera.width * k, camera.height * k, camera.focal_mm, camera.sensor_width_mm)


PROXY_MAX_WIDTH = 960


def proxy(hdr_rgb, sources, camera: CameraModel, max_width=PROXY_MAX_WIDTH):
    """A smaller copy of a render for live preview: (hdr, sources, camera, k), binned k x k, k the smallest integer that
    divides both frame sides and brings the width to <= max_width (k = 1: the frame as it is). The sources' in-focus
    discs are added before binning, so energy and positions carry over exactly; field of view and light directions are
    unchanged."""
    H, W = camera.height, camera.width
    k = next((k for k in range(2, 65) if W % k == 0 and H % k == 0 and W // k <= max_width), 1) if W > max_width else 1
    if k == 1:
        return hdr_rgb, sources, camera, 1
    from dataclasses import replace
    plate = add_to_plate(np.asarray(hdr_rgb)[..., :3], sources)
    plate = plate.reshape(H // k, k, W // k, k, 3).mean((1, 3), dtype=np.float64).astype(np.float32)
    cam = replace(camera, width=W // k, height=H // k)
    srcs = [replace(s, plate_add=None, warnings=list(s.warnings),
                    xy_px=None if s.xy_px is None else (s.xy_px[0] / k, s.xy_px[1] / k),
                    E_src_rgb=np.asarray(s.E_src_rgb) / (k * k),
                    E_src_unoccluded_rgb=np.asarray(s.E_src_unoccluded_rgb) / (k * k)) for s in sources]
    return plate, srcs, cam, k


def _scaled_source(s: FlareSource, k: int) -> FlareSource:
    """The same source on a k x finer pixel grid: positions x k, pixel-sum energies x k^2, radiance patches replicated."""
    from dataclasses import replace
    pa = None
    if s.plate_add is not None:
        y0, x0, patch = s.plate_add
        pa = (y0 * k, x0 * k, np.repeat(np.repeat(patch, k, 0), k, 1))
    return replace(s, xy_px=None if s.xy_px is None else (s.xy_px[0] * k, s.xy_px[1] * k),
                   E_src_rgb=np.asarray(s.E_src_rgb) * k * k, E_src_unoccluded_rgb=np.asarray(s.E_src_unoccluded_rgb) * k * k,
                   plate_add=pa, warnings=s.warnings)


def render_flare(hdr_rgb, sources: list[FlareSource], camera: CameraModel, f_number: float, *, quality="hero", iso=100.0,
                 seed=0, noise=True, exposure=1.0 / 16.0, lens_json=DEFAULT_LENS, products: LensProducts | None = None,
                 lens_vignetting=True, ghost_gain=1.0, glare_gain=1.0):
    """Scene-linear render (H, W, 3+) + sources -> (flared scene-linear image (H, W, 3) float32 >= 0, info dict).

    Frames too coarse for the diffraction core at this f-number are processed on a k x finer grid and binned back (pixel
    integration); info["supersample"] = k.

    lens_vignetting=False is an artistic, NON-physical switch: the lens's relative illumination (darkening toward the frame
    edge, and the matching dimming of a source's ghosts) is left out. Use it for cameras wider than the lens covers, or when
    the render already contains vignetting. Ghost shapes keep their own barrel clipping.

    ghost_gain / glare_gain are artistic multipliers on the ghosts and on the veiling glare (1 = the physical result)."""
    k = 1 if products is not None else supersample_factor(camera, f_number, lens_json)
    if k == 1:
        return _render_flare(hdr_rgb, sources, camera, f_number, quality=quality, iso=iso, seed=seed, noise=noise,
                             exposure=exposure, lens_json=lens_json, products=products, lens_vignetting=lens_vignetting,
                             ghost_gain=ghost_gain, glare_gain=glare_gain)
    hdr = np.asarray(hdr_rgb)[..., :3]
    out, info = _render_flare(np.repeat(np.repeat(hdr, k, 0), k, 1), [_scaled_source(s, k) for s in sources],
                              _scaled_camera(camera, k), f_number, quality=quality, iso=iso, seed=seed, noise=noise,
                              exposure=exposure, lens_json=lens_json, products=None, lens_vignetting=lens_vignetting,
                             ghost_gain=ghost_gain, glare_gain=glare_gain)
    H, W = camera.height, camera.width
    out = out.reshape(H, k, W, k, 3).mean((1, 3), dtype=np.float64).astype(np.float32)
    info["supersample"] = k
    return out, info


def _render_flare(hdr_rgb, sources, camera, f_number, *, quality, iso, seed, noise, exposure, lens_json, products,
                  lens_vignetting=True, ghost_gain=1.0, glare_gain=1.0):
    """Each source's missing in-focus image is added to the plate first (it feeds the PSF / veil convolution); every source in
    frame then gets its ghost layer, scaled in the chain by E_src and the relative illumination at its position."""
    hdr = np.asarray(hdr_rgb)
    if hdr.shape[:2] != (camera.height, camera.width):
        raise ValueError(f"render is {hdr.shape[1]}x{hdr.shape[0]}, camera is {camera.width}x{camera.height}")
    P = products or lens_products(camera, f_number, lens_json, draft=quality == "draft")
    plate = add_to_plate(hdr, sources) if any(s.plate_add is not None for s in sources) else hdr[..., :3]
    median = max(float(np.median(plate[..., :3].mean(-1))), 1e-12)
    chain_sources, recs = [], []
    for s in sources:
        rec = s.summary()
        t1 = time.perf_counter()
        if s.casts_flare:
            key = GHOST_CACHE.key(as_spec(lens_json), f_number, s.d_cam, camera, virtual_sensor(camera), quality, seed)
            layer, info = GHOST_CACHE.get(key, lambda: gr.render_ghost_layer(
                P.lens, s.d_cam, camera.width, camera.height, f_number, quality=quality, seed=seed, return_info=True))
            chain_sources.append(dict(xy_px=(s.xy_px[0] - 0.5, s.xy_px[1] - 0.5), E_src_rgb=s.E_src_rgb, ghost_layer=layer))
            peak = float((np.asarray(s.E_src_rgb, np.float32) * layer).max())
            rec.update(paths_kept=sum(p["status"] == "kept" for p in info["paths"]),
                       skipped_energy_rel=info["skipped_energy_rel"], ghost_peak_over_median=peak / median)
            if peak < DIM_GHOST_REL * median:
                s.warnings.append(f"{s.name}: its ghosts peak at {100 * peak / median:.2g} % of the frame's median brightness, "
                                  "too dim to see. Make the light brighter or the scene darker")
        else:
            rec.update(paths_kept=0, reason="out of frame or fully occluded")
        rec["ghost_s"] = time.perf_counter() - t1
        recs.append(rec)
    t2 = time.perf_counter()
    out = cc.apply_camera_chain(plate, chain_sources, P.psf, P.veil, f_number, iso=iso, exposure=exposure, seed=seed,
                                efl_mm=P.efl, sensor_width_mm=P.sensor_width_mm, vignette=P.ri if lens_vignetting else np.ones_like(P.ri), lca=P.lca, noise=noise,
                                ghost_gain=ghost_gain, glare_gain=glare_gain)
    out = np.maximum(out, 0.0)  # spectral->Rec.709 can leave tiny negatives; clamp after compositing
    warn = list(dict.fromkeys(w for s in sources for w in s.warnings))
    cw = coverage_warning(camera, lens_json) if lens_vignetting else None
    if cw:
        warn.append(cw)
    info = {"f_number": f_number, "quality": quality, "supersample": 1, "lens_vignetting": bool(lens_vignetting), "ghost_gain": ghost_gain, "glare_gain": glare_gain, "lens_products_s": P.seconds, "chain_s": time.perf_counter() - t2,
            "sources": recs, "warnings": warn}
    return out.astype(np.float32), info
