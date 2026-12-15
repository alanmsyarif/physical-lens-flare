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
from .sources import CameraModel, FlareSource, add_to_plate

DEFAULT_LENS = Path(__file__).resolve().parent / "data" / "us3560079_ex1.json"
NOMINAL_FOCAL_MM = 50.0          # the patent example scaled to 50 mm (EFL 49.9994 mm, research/lens/REPORT.md)
IMAGE_CIRCLE_MM = 43.27          # full-frame diagonal, the field the patent example is designed for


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


def virtual_sensor(camera: CameraModel) -> tuple[float, float]:
    """(width, height) mm of the sensor behind the 50 mm lens that gives the camera's field of view."""
    k = NOMINAL_FOCAL_MM / camera.focal_mm
    return camera.sensor_width_mm * k, camera.sensor_height_mm * k


def coverage_warning(camera: CameraModel) -> str | None:
    w, h = virtual_sensor(camera)
    diag = math.hypot(w, h)
    if diag > IMAGE_CIRCLE_MM * 1.02:
        f_min = camera.focal_mm * diag / IMAGE_CIRCLE_MM
        return (f"the camera's field of view ({camera.focal_mm:g} mm on a {camera.sensor_width_mm:g} mm wide frame) is wider "
                f"than the 50 mm lens covers; the corners will darken (lens vignetting). Use {f_min:.0f} mm or longer for a "
                "clean frame")
    return None


@lru_cache(maxsize=8)
def _products_cached(lens_json: str, f_number: float, width: int, height: int, sensor_w: float, sensor_h: float):
    t0 = time.perf_counter()
    lens = oe.build_lens_from_json(lens_json, f_number=f_number)
    k = sensor_w / lens.sensor_width_mm
    if abs(k - 1.0) > 1e-12 or abs(sensor_h - lens.sensor_height_mm) > 1e-12:
        lens.die_half_mm = (lens.die_half_mm[0] * k, lens.die_half_mm[1] * k)
        lens.sensor_width_mm, lens.sensor_height_mm = sensor_w, sensor_h
    pitch = sensor_w / width
    sdf, efl = de.lens_iris(lens, f_number)
    psf = de.spectral_psf(width, pitch, f_number, efl_mm=efl, iris_sdf=sdf, height_px=height)
    veil = de.veiling_psf(width, pitch, efl_mm=efl, height_px=height, psf=psf)
    ri = oe.relative_illumination(lens, width, height, f_number)
    lca = oe.lateral_color_map(lens)
    return LensProducts(lens, efl, psf, veil, ri, lca, sensor_w, time.perf_counter() - t0)


def lens_products(camera: CameraModel, f_number: float, lens_json=DEFAULT_LENS) -> LensProducts:
    """Per-(lens, f-number, frame size) products: lens, PSF, veil, relative illumination, lateral colour. Cached."""
    w, h = virtual_sensor(camera)
    return _products_cached(str(lens_json), float(f_number), camera.width, camera.height, float(w), float(h))


def render_flare(hdr_rgb, sources: list[FlareSource], camera: CameraModel, f_number: float, *, quality="hero", iso=100.0,
                 seed=0, noise=True, exposure=1.0 / 16.0, lens_json=DEFAULT_LENS, products: LensProducts | None = None):
    """Scene-linear render (H, W, 3+) + sources -> (flared scene-linear image (H, W, 3) float32 >= 0, info dict).

    Each source's missing in-focus image is added to the plate first (it feeds the PSF / veil convolution); every source in
    frame then gets its ghost layer, scaled in the chain by E_src and the relative illumination at its position."""
    hdr = np.asarray(hdr_rgb)
    if hdr.shape[:2] != (camera.height, camera.width):
        raise ValueError(f"render is {hdr.shape[1]}x{hdr.shape[0]}, camera is {camera.width}x{camera.height}")
    P = products or lens_products(camera, f_number, lens_json)
    plate = add_to_plate(hdr, sources) if any(s.plate_add is not None for s in sources) else hdr[..., :3]
    chain_sources, recs = [], []
    for s in sources:
        rec = s.summary()
        t1 = time.perf_counter()
        if s.casts_flare:
            layer, info = gr.render_ghost_layer(P.lens, s.d_cam, camera.width, camera.height, f_number, quality=quality,
                                                seed=seed, return_info=True)
            chain_sources.append(dict(xy_px=(s.xy_px[0] - 0.5, s.xy_px[1] - 0.5), E_src_rgb=s.E_src_rgb, ghost_layer=layer))
            rec.update(paths_kept=sum(p["status"] == "kept" for p in info["paths"]),
                       skipped_energy_rel=info["skipped_energy_rel"])
        else:
            rec.update(paths_kept=0, reason="out of frame or fully occluded")
        rec["ghost_s"] = time.perf_counter() - t1
        recs.append(rec)
    t2 = time.perf_counter()
    out = cc.apply_camera_chain(plate, chain_sources, P.psf, P.veil, f_number, iso=iso, exposure=exposure, seed=seed,
                                efl_mm=P.efl, sensor_width_mm=P.sensor_width_mm, vignette=P.ri, lca=P.lca, noise=noise)
    out = np.maximum(out, 0.0)  # spectral->Rec.709 can leave tiny negatives; clamp after compositing
    warn = [w for s in sources for w in s.warnings]
    cw = coverage_warning(camera)
    if cw:
        warn.append(cw)
    info = {"f_number": f_number, "quality": quality, "lens_products_s": P.seconds, "chain_s": time.perf_counter() - t2,
            "sources": recs, "warnings": warn}
    return out.astype(np.float32), info
