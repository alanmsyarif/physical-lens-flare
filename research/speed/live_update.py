"""How long does a change to each control take once the scene has been rendered? (No Blender needed.)

The sunset plate (480x270 Cycles) is upscaled to the test size, as if the user rendered at that size; the light is
moved with it. Each step changes ONE control from the previous state, in the order a user might, and times
pipeline.render_flare with the caches as the add-on uses them. The first step is the cold render (new process).
Writes live_update.json.

    python research/speed/live_update.py [--sizes 960x540 1920x1080]
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import pipeline as pl  # noqa: E402
from physical_lens_flare import sources as S  # noqa: E402
from physical_lens_flare.lenses import LensSpec  # noqa: E402

STEPS = [  # (label, change to the settings)
    ("first render (cold: lens products + ghost trace)", {}),
    ("same settings again", {}),
    ("flare intensity 1 -> 2", {"intensity": 2.0}),
    ("veiling glare 1 % -> 2 %", {"vgi": 2.0}),
    ("lens vignetting off", {"lens_vignetting": False}),
    ("sensor noise on, ISO 800", {"noise": True, "iso": 800.0}),
    ("dust 300 -> 1000", {"dust": 1000.0}),
    ("lens look: 1970s single coat", {"coating": "single"}),
    ("f-stop 5.6 -> 8", {"f": 8.0}),
    ("back to the first f-stop (cached)", {"f": None}),
    ("lens look back to modern (cached)", {"coating": "multi"}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["960x540", "1920x1080"])
    ap.add_argument("--plate", default="sunset")
    ap.add_argument("--mode", choices=["live", "full"], default="live",
                    help="live: as the add-on's live update (<= 960 px proxy, draft ghosts); full: full size, preview")
    a = ap.parse_args()
    d = pickle.loads((ROOT / "research" / "controls" / "_plates" / f"{a.plate}.pkl").read_bytes())
    rows = []
    for size in a.sizes:
        W, H = map(int, size.split("x"))
        k = W // d["camera"].width
        cam = S.CameraModel(W, H, d["camera"].focal_mm, d["camera"].sensor_width_mm)
        plate = np.repeat(np.repeat(d["plate"], k, 0), k, 1)
        srcs = [pl._scaled_source(s, k) for s in d["sources"]]
        st = dict(intensity=1.0, vgi=1.0, lens_vignetting=True, noise=False, iso=100.0, dust=300.0, coating="multi",
                  f=d["f_number"])
        pl.GHOST_CACHE.clear()
        for fn in (pl._optics_cached, pl._psf_cached, pl._veil_cached, pl._diffraction_cached):
            fn.cache_clear()
        for label, change in STEPS:
            st.update(change)
            if st["f"] is None:
                st["f"] = d["f_number"]                  # the plate's own value (Blender stores it as float32)
            spec = LensSpec(coating=st["coating"], dust_level=st["dust"], vgi_pct=st["vgi"])
            t = time.perf_counter()
            hdr_u, srcs_u, cam_u, quality = plate, [pl._scaled_source(s, 1) for s in srcs], cam, "preview"
            if a.mode == "live":
                hdr_u, srcs_u, cam_u, _ = pl.proxy(plate, srcs_u, cam)
                quality = "draft"
            pl.render_flare(hdr_u, srcs_u, cam_u, st["f"], quality=quality,
                            noise=st["noise"], iso=st["iso"], lens_json=spec, lens_vignetting=st["lens_vignetting"],
                            ghost_gain=st["intensity"], glare_gain=st["intensity"])
            dt = time.perf_counter() - t
            rows.append({"mode": a.mode, "size": size, "step": label, "seconds": round(dt, 3)})
            print(f"{size:>10}  {dt:7.2f} s  {label}   [ghost hits {pl.GHOST_CACHE.hits} misses {pl.GHOST_CACHE.misses}; optics misses {pl._optics_cached.cache_info().misses}; psf misses {pl._psf_cached.cache_info().misses}]", flush=True)
    (Path(__file__).with_name(f"live_update_{a.mode}.json")).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
