#!/usr/bin/env python3
"""One sanity render of the ghost layer: hero quality, 1920 x 1080, f/5.6, source imaged at picture (8.0, 3.0) mm.

Writes sanity_hero.png (log display for viewing: black = 1e-9, white = 1e-5 of the source energy per pixel, hue from the RGB
ratios; no gain exists in the pipeline) and sanity_hero.json (timings, path counts, brightest ghosts). Run: python research/optics_v3/sanity_render.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import warnings

import numpy as np
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import ghost_renderer as gr  # noqa: E402
from physical_lens_flare import optics_engine as oe  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
SRC_XY = (8.0, 3.0)
W, H, F = 1920, 1080, 5.6
LOG_LO, LOG_HI = 1.0e-9, 1.0e-5   # display range (energy fraction per pixel), viewing only


def log_display(rgb: np.ndarray) -> np.ndarray:
    """Hue-preserving log display of a linear transfer layer."""
    lum = np.maximum(rgb @ oe.REC709_LUMA, 1e-30)
    chroma = np.clip(rgb / np.maximum(rgb.max(axis=2, keepdims=True), 1e-30), 0.0, 1.0)
    v = np.clip(np.log10(lum / LOG_LO) / np.log10(LOG_HI / LOG_LO), 0.0, 1.0)
    lin = chroma * v[..., None]
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


if __name__ == "__main__":
    lens = oe.build_lens_from_json(ROOT / "src/physical_lens_flare/data/us3560079_ex1.json", f_number=F)
    d = oe.source_dir_from_image_xy(lens, *SRC_XY)
    gr.render_ghost_layer(lens, d, 64, 36, F, n_wavelengths=5, quality="preview")        # warm the numba cache
    t = time.perf_counter()
    layer, info = gr.render_ghost_layer(lens, d, W, H, F, quality="hero", return_info=True)
    wall = time.perf_counter() - t
    kept = sorted((p for p in info["paths"] if p["status"] == "kept"), key=lambda p: -p["energy_rel"])
    summary = dict(
        source_xy_mm=SRC_XY, d_cam=d.tolist(), f_number=F, size=[W, H], wall_s=wall, scout_s=info["t_scout_s"],
        render_s=info["t_render_s"], rays_total=info["rays_total"], n_paths=info["n_paths"], n_kept=info["n_kept"],
        n_skipped=info["n_skipped"], n_dead=info["n_dead"], skipped_energy_rel=info["skipped_energy_rel"],
        layer_sum_rgb=layer.sum(axis=(0, 1)).tolist(), out_of_gamut_negative_sum=info["out_of_gamut_negative_sum"].tolist(),
        brightest=[dict(path=" / ".join(p["labels"]), energy_rel=p["energy_rel"], peak_irradiance=p["peak_irradiance"],
                        area_px=p["area_px"], ringing=p["ringing"]) for p in kept[:12]],
        primary_image_xy_mm=oe.primary_image_xy(lens, d),
    )
    (ROOT / "research/optics_v3/sanity_hero.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    img = Image.fromarray((np.clip(log_display(layer), 0, 1) * 255).astype(np.uint8))
    dr = ImageDraw.Draw(img)
    px = (SRC_XY[0] + 18.0) / 36.0 * W
    py = (10.125 - SRC_XY[1]) / 20.25 * H
    dr.line([px - 10, py, px + 10, py], fill=(255, 255, 255)); dr.line([px, py - 10, px, py + 10], fill=(255, 255, 255))
    dr.text((12, 10), f"ghost layer, source imaged at {SRC_XY} mm (+), f/{F}, {W}x{H}, {wall:.1f} s, {info['n_kept']} paths kept; "
                      f"log display {LOG_LO:.0e}..{LOG_HI:.0e} per pixel (viewing only)", fill=(255, 255, 255))
    img.save(ROOT / "research/optics_v3/sanity_hero.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "brightest"}, indent=1))
    for p in summary["brightest"]:
        print(f"{p['path']:34s} energy {p['energy_rel']:.3e} peak {p['peak_irradiance']:.2e} area {p['area_px']:.0f} px")
