"""Sanity frame for the v3 imaging stack: synthetic HDR plate (sun, dark horizon, lamp) -> real iris / lateral CA /
relative illumination from optics_engine -> PSF + veil + sensor -> Blender AgX PNG, plus metrics.json.
The plate and the ghost layer are SYNTHETIC stand-ins (the Cycles plate and ghost_renderer layers come from the
integration step). Run: python research/imaging_v3/make_test_frame.py [--4k]"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import camera_chain as cc  # noqa: E402
from physical_lens_flare import diffraction_engine as de  # noqa: E402
from physical_lens_flare import optics_engine as oe  # noqa: E402

OUT = Path(__file__).resolve().parent
W, H = (3840, 2160) if "--4k" in sys.argv else (1920, 1080)
S, F_NUMBER, SUN_OVER_SKY = W / 1920, 5.6, 5e4  # sun/sky 1.5e4-2e5 (REALISM_TARGETS.md)
PITCH = 36.0 / W
t0 = time.perf_counter()
lens = oe.build_lens_from_json(ROOT / "src/physical_lens_flare/data/us3560079_ex1.json", f_number=F_NUMBER)
sdf, efl = de.lens_iris(lens, F_NUMBER)

# ---- synthetic plate (linear, sky ~ 1)
y, x = np.mgrid[:H, :W].astype(np.float32)
sun_xy = (0.30 * W, 0.28 * H)
sky = (0.55 + 0.6 * y / H + 2.5 * np.exp(-((x - sun_xy[0]) ** 2 + (y - sun_xy[1]) ** 2) / (2 * (160 * S) ** 2)))[..., None] * np.array([0.8, 0.95, 1.1], np.float32)
horizon = 0.72 * H + 18 * S * np.sin(x / (70 * S)) + 10 * S * np.sin(x / (23 * S) + 1)
ground = np.clip((y - horizon) / S + 0.5, 0, 1)[..., None]  # anti-aliased 1-px edge
plate = sky * (1 - ground) + 0.015 * ground
cov = lambda cx, cy, r: np.clip(r - np.hypot(x - cx, y - cy) + 0.5, 0, 1)[..., None]  # noqa: E731
sun = cov(*sun_xy, 0.5 * math.tan(math.radians(0.533)) * efl / PITCH) * SUN_OVER_SKY * np.ones(3, np.float32)  # 0.533 deg disc
lamp_xy = (0.78 * W, 0.86 * H)
lamp = cov(*lamp_xy, 2.5 * S) * 3000.0 * np.ones(3, np.float32)
plate = plate + sun + lamp

# ---- synthetic ghost: soft disc opposite the sun through the frame centre, 1e-4 of the source energy
gx, gy = W - sun_xy[0], H - sun_xy[1]
disc = np.clip((70 * S - np.hypot(x - gx, y - gy)) / (10 * S), 0, 1)[..., None] * np.array([0.5, 0.8, 1.0], np.float32)
ghost = (1e-4 * disc / disc.sum((0, 1))).astype(np.float32)
sources = [dict(xy_px=sun_xy, E_src_rgb=sun.sum((0, 1)), ghost_layer=ghost),
           dict(xy_px=lamp_xy, E_src_rgb=lamp.sum((0, 1)), ghost_layer=None)]

# ---- kernels + chain
t1 = time.perf_counter()
psf, info = de.spectral_psf(W, PITCH, F_NUMBER, efl_mm=efl, iris_sdf=sdf, height_px=H, return_info=True)
t2 = time.perf_counter()
veil = de.veiling_psf(W, PITCH, efl_mm=efl, height_px=H, psf=psf)
t3 = time.perf_counter()
lca = oe.lateral_color_map(lens)
ri = oe.relative_illumination(lens, W, H, F_NUMBER)
t4 = time.perf_counter()
out = cc.apply_camera_chain(plate, sources, psf, veil, F_NUMBER, iso=100, exposure=1 / 16, seed=7, efl_mm=efl,
                            vignette=ri, lca=lca)
t5 = time.perf_counter()
cc.to_display_agx(out, OUT / ("test_frame_agx_4k.png" if W > 1920 else "test_frame_agx.png"))
t6 = time.perf_counter()

eps = float(veil[..., 1].sum(dtype=np.float64))
band = out[int(0.93 * H):int(0.99 * H), int(0.05 * W):int(0.25 * W)]  # dark ground, far from the sources
m = dict(width=W, height=H, f_number=F_NUMBER, efl_mm=efl, pixel_pitch_um=PITCH * 1e3,
         veil_energy_fraction=eps, vgi_target_pct=de.VGI_PCT, psf_info={k: v for k, v in info.items()},
         ground_input=0.015, ground_output_mean=float(band.mean()), black_lift_ratio=float(band.mean() / 0.015),
         sun_energy_sum=[float(v) for v in sun.sum((0, 1))], clip_level=16.0,
         seconds=dict(setup=t1 - t0, psf=t2 - t1, veil=t3 - t2, lca_ri=t4 - t3, chain=t5 - t4, agx=t6 - t5))
(OUT / ("metrics_4k.json" if W > 1920 else "metrics.json")).write_text(json.dumps(m, indent=1, default=float))
print(json.dumps(m["seconds"], indent=1), "black lift x", m["black_lift_ratio"], "veil eps", eps)
