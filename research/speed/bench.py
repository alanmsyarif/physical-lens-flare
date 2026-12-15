"""Where does the flare stage spend its time? Per-stage timings on the control plates (no Blender needed).

    python research/speed/bench.py [--scale 1 2 4] [--quality preview]

Stages: lens products (PSF, veil, relative illumination; cached per lens / f-stop / frame), ghost tracing per source,
camera chain (convolution, CA, sensor). Each case runs twice: cold (first call in the process) and warm (cached products,
numba compiled). Writes bench.json.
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
from physical_lens_flare import camera_chain as cc  # noqa: E402
from physical_lens_flare import ghost_renderer as gr  # noqa: E402
from physical_lens_flare import pipeline as pl  # noqa: E402

PLATES = ROOT / "research" / "controls" / "_plates"


def timed(fn, log, key):
    def w(*a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        log[key] = log.get(key, 0.0) + time.perf_counter() - t
        return r
    return w


def run(name, quality, log):
    d = pickle.loads((PLATES / f"{name}.pkl").read_bytes())
    t = time.perf_counter()
    out, info = pl.render_flare(d["plate"], d["sources"], d["camera"], d["f_number"], quality=quality, noise=False)
    log["total"] = time.perf_counter() - t
    log["supersample"] = info["supersample"]
    log["size"] = f'{d["camera"].width}x{d["camera"].height}'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", default="preview")
    ap.add_argument("--plates", nargs="+", default=["day", "sunset", "night"])
    a = ap.parse_args()
    import numba
    rows = []
    for name in a.plates:
        for phase in ("cold", "warm"):
            log = {}
            gr.render_ghost_layer, pl.lens_products, cc.apply_camera_chain = (
                timed(o, log, k) for o, k in ((ORIG["ghost"], "ghosts"), (ORIG["products"], "lens_products"),
                                              (ORIG["chain"], "chain")))
            pl.gr.render_ghost_layer, pl.cc.apply_camera_chain = gr.render_ghost_layer, cc.apply_camera_chain
            run(name, a.quality, log)
            rec = {"plate": name, "phase": phase, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in log.items()}}
            rows.append(rec)
            print(rec, flush=True)
    (Path(__file__).with_name("bench.json")).write_text(json.dumps({"threads": numba.get_num_threads(),
                                                                    "quality": a.quality, "rows": rows}, indent=1))


ORIG = {"ghost": gr.render_ghost_layer, "products": pl.lens_products, "chain": cc.apply_camera_chain}

if __name__ == "__main__":
    main()
