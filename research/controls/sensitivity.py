"""Which physical settings visibly change the picture? One-at-a-time sweep on the three plates of make_plates.py.

Every variant differs from the baseline (the lens as designed: multicoat, no filter, dust level 300, roughness 1.5 nm,
veiling glare index 1 %, sensor reflectance 0.05; the plate's own f-stop; ISO 100; preview ghosts; noise off) in ONE
setting. Both images go through Blender's AgX view (what the user sees) and are compared with NVIDIA FLIP (LDR): the mean
over the frame, and the 99th percentile of the FLIP map (a local change, such as one ghost, that the mean dilutes).
Writes sensitivity.json and sensitivity.md. Needs `bpy` (AgX) and flip-evaluator.

    python research/controls/sensitivity.py
"""
import json
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import flip_evaluator  # noqa: E402
from PIL import Image  # noqa: E402

from physical_lens_flare import blender_scene as bs  # noqa: E402
from physical_lens_flare import ghost_renderer as gr  # noqa: E402
from physical_lens_flare import pipeline as pl  # noqa: E402
from physical_lens_flare.lenses import LensSpec  # noqa: E402

PLATES = ("day", "sunset", "night")

# ghost layers depend only on the optics, f-number, direction and frame: reuse them across non-optical variants
_ghost_cache = {}
_orig = gr.render_ghost_layer


def _cached_ghost(lens, d_cam, width, height, f_number, *a, **k):
    key = (tuple((s.label, s.coating.name, s.r_const) for s in lens.surfaces), round(float(f_number), 4),
           tuple(np.round(np.asarray(d_cam, float), 9)), width, height, k.get("quality"), k.get("seed"))
    if key not in _ghost_cache:
        _ghost_cache[key] = _orig(lens, d_cam, width, height, f_number, *a, **k)
    return _ghost_cache[key]


gr.render_ghost_layer = _cached_ghost
pl.gr.render_ghost_layer = _cached_ghost

VARIANTS = [  # (setting, value label, render_flare overrides, LensSpec overrides)
    ("f-number", "f/1.4", {"f_number": 1.4}, {}),
    ("f-number", "f/2.8", {"f_number": 2.8}, {}),
    ("f-number", "f/5.6", {"f_number": 5.6}, {}),
    ("f-number", "f/11", {"f_number": 11.0}, {}),
    ("f-number", "f/16", {"f_number": 16.0}, {}),
    ("coating", "single MgF2", {}, {"coating": "single"}),
    ("coating", "uncoated", {}, {"coating": "none"}),
    ("front filter", "coated", {}, {"front_filter": "coated"}),
    ("front filter", "uncoated", {}, {"front_filter": "uncoated"}),
    ("dust (MIL-STD-1246C)", "clean", {}, {"dust_level": None}),
    ("dust (MIL-STD-1246C)", "100", {}, {"dust_level": 100.0}),
    ("dust (MIL-STD-1246C)", "750", {}, {"dust_level": 750.0}),
    ("dust (MIL-STD-1246C)", "1000", {}, {"dust_level": 1000.0}),
    ("surface roughness", "0.5 nm", {}, {"roughness_nm": 0.5}),
    ("surface roughness", "3 nm", {}, {"roughness_nm": 3.0}),
    ("veiling glare index", "0.3 %", {}, {"vgi_pct": 0.3}),
    ("veiling glare index", "3 %", {}, {"vgi_pct": 3.0}),
    ("sensor reflectance", "0.02", {}, {"sensor_reflectance": 0.02}),
    ("sensor reflectance", "0.10", {}, {"sensor_reflectance": 0.10}),
    ("ISO (noise on, vs ISO 100 noise on)", "800", {"iso": 800.0, "noise": True}, {}),
    ("ISO (noise on, vs ISO 100 noise on)", "3200", {"iso": 3200.0, "noise": True}, {}),
    ("ghost quality", "hero (vs preview)", {"quality": "hero"}, {}),
]


def display(img, td, name):
    p = Path(td) / f"{name}.png"
    bs.save_display(img, p)
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def flare(d, f_number=None, quality="preview", iso=100.0, noise=False, **spec):
    return pl.render_flare(d["plate"], d["sources"], d["camera"], f_number or d["f_number"], quality=quality, iso=iso,
                           noise=noise, seed=1, lens_json=LensSpec(**spec))[0]


def main():
    data = {n: pickle.loads((HERE / "_plates" / f"{n}.pkl").read_bytes()) for n in PLATES}
    rows = []
    with tempfile.TemporaryDirectory() as td:
        base = {n: display(flare(d), td, f"{n}_base") for n, d in data.items()}
        base_noise = {n: display(flare(d, noise=True), td, f"{n}_basenoise") for n, d in data.items()}
        for setting, label, kw, spec in VARIANTS:
            t = time.perf_counter()
            rec = {"setting": setting, "value": label, "plates": {}}
            for n, d in data.items():
                if kw.get("f_number") and abs(kw["f_number"] - d["f_number"]) < 1e-6:
                    continue                                    # this is the plate's own f-stop: the baseline itself
                img = display(flare(d, **kw, **spec), td, f"{n}_{setting}_{label}".replace("/", "_").replace(" ", "_"))
                ref = base_noise[n] if kw.get("noise") else base[n]
                fmap, mean, _ = flip_evaluator.evaluate(ref, img, "LDR", inputsRGB=True, applyMagma=False)
                rec["plates"][n] = {"flip_mean": float(mean), "flip_p99": float(np.percentile(fmap, 99))}
                Image.fromarray((img * 255).astype(np.uint8)).save(HERE / "_plates" / f"sweep_{n}_{setting[:8]}_{label}.png".replace(" ", "_").replace("/", "_"))
            rec["max_flip_mean"] = max((p["flip_mean"] for p in rec["plates"].values()), default=0.0)
            rec["max_flip_p99"] = max((p["flip_p99"] for p in rec["plates"].values()), default=0.0)
            rec["seconds"] = time.perf_counter() - t
            rows.append(rec)
            print(json.dumps(rec), flush=True)
    (HERE / "sensitivity.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
