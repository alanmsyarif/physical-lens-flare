"""A 'draft' ghost tier for live updates after a lens-look or f-stop change: how fast, and how far from Final?

Candidates scale the preview tier's scout grids (n1, n2), ray budget and Fresnel ringing. Each is timed (warm) and
compared through AgX with FLIP against Final (hero) on the control plates, multicoat and uncoated.
Writes draft_quality.json. Needs bpy (AgX) and flip-evaluator.
"""
import json
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "controls"))
import flip_evaluator  # noqa: E402
import preview_smoothing as ps  # noqa: E402

from physical_lens_flare import ghost_renderer as gr  # noqa: E402
from physical_lens_flare import pipeline as pl  # noqa: E402
from physical_lens_flare.lenses import LensSpec  # noqa: E402

PREVIEW = dict(gr._QUALITY["preview"])
CANDIDATES = {
    "preview": dict(PREVIEW),
    "draft_a": dict(PREVIEW, n1=56, n2=96, rays_per_pair=6.0e4, rpp_cap=20.0),
    "draft_b": dict(PREVIEW, n1=48, n2=80, rays_per_pair=3.0e4, rpp_cap=12.0),
    "draft_c": dict(PREVIEW, n1=40, n2=64, rays_per_pair=2.0e4, rpp_cap=8.0),
    "draft_d": dict(PREVIEW, n1=40, n2=64, rays_per_pair=2.0e4, rpp_cap=8.0, ringing=False),
    "draft_e": dict(PREVIEW, n1=32, n2=48, rays_per_pair=1.5e4, rpp_cap=6.0, ringing=False),
    # what ships as quality="draft": draft_e + sigma-binned smoothing; the pipeline also uses the coarse RI grid
    "shipped_draft": dict(gr._QUALITY["draft"]),
}
if len(sys.argv) > 1:                                   # e.g. draft_d draft_e: only these (plus nothing else)
    CANDIDATES = {k: CANDIDATES[k] for k in sys.argv[1:]}


def main():
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for plate in ("day", "sunset"):
            d = pickle.loads((ROOT / "research" / "controls" / "_plates" / f"{plate}.pkl").read_bytes())
            src = [s for s in d["sources"] if s.casts_flare][0]
            for coat in ("multi", "none"):
                spec = LensSpec(coating=coat)
                lens = pl.lens_products(d["camera"], d["f_number"], spec).lens

                def run(q):
                    pl.GHOST_CACHE.clear()
                    return pl.render_flare(d["plate"], d["sources"], d["camera"], d["f_number"], quality=q, noise=False,
                                           seed=1, lens_json=spec)[0]
                hero = ps.disp(run("hero"), td, "h")
                for name, q in CANDIDATES.items():
                    gr._QUALITY["draft"] = q
                    gr.render_ghost_layer(lens, src.d_cam, d["camera"].width, d["camera"].height, d["f_number"],
                                          quality="draft")                       # warm numba / caches
                    t = time.perf_counter()
                    gr.render_ghost_layer(lens, src.d_cam, d["camera"].width, d["camera"].height, d["f_number"],
                                          quality="draft")
                    dt = time.perf_counter() - t
                    img = ps.disp(run("draft"), td, "d")
                    f = float(flip_evaluator.evaluate(hero, img, "LDR", inputsRGB=True, applyMagma=False)[1])
                    rows.append({"plate": plate, "coating": coat, "tier": name, "ghost_s": round(dt, 2), "flip_vs_final": f})
                    print(rows[-1], flush=True)
    out = Path(__file__).with_name("draft_quality.json")
    if len(sys.argv) > 1 and out.exists():
        old = json.loads(out.read_text())
        rows = [r for r in old["rows"] if r["tier"] not in CANDIDATES] + rows
        CANDIDATES.update(old["candidates"])
    out.write_text(json.dumps({"candidates": CANDIDATES, "rows": rows},
                                                                           indent=1))


if __name__ == "__main__":
    main()
