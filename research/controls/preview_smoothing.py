"""Does density-adaptive smoothing of sparse preview ghosts bring Preview closer to Final (hero)?

Preview traces ~4 rays per covered pixel on the big defocused ghosts of an uncoated lens; each ray carries one of 31
wavelengths, so the R3 lattice shows as coloured diagonal hatching. ghost_renderer now blurs such a path by its ray
spacing (preview only). This compares, through AgX, FLIP(preview, hero) without and with the smoothing.
Writes preview_smoothing.json and preview_smoothing.png. Needs bpy and flip-evaluator.
"""
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import flip_evaluator  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from physical_lens_flare import blender_scene as bs  # noqa: E402
from physical_lens_flare import ghost_renderer as gr  # noqa: E402
from physical_lens_flare import pipeline as pl  # noqa: E402
from physical_lens_flare.lenses import LensSpec  # noqa: E402


def disp(img, td, name):
    p = Path(td) / f"{name}.png"
    bs.save_display(img, p)
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def main():
    rows, tiles = [], []
    smooth = gr._QUALITY["preview"]["smooth_rpp"]
    with tempfile.TemporaryDirectory() as td:
        for plate in ("day", "sunset"):
            d = pickle.loads((HERE / "_plates" / f"{plate}.pkl").read_bytes())
            for coat in ("multi", "single", "none"):
                spec = LensSpec(coating=coat)
                run = lambda q: pl.render_flare(d["plate"], d["sources"], d["camera"], d["f_number"], quality=q,  # noqa: E731
                                                noise=False, seed=1, lens_json=spec)[0]
                hero = disp(run("hero"), td, "h")
                gr._QUALITY["preview"]["smooth_rpp"] = 0.0
                raw = disp(run("preview"), td, "r")
                gr._QUALITY["preview"]["smooth_rpp"] = smooth
                new = disp(run("preview"), td, "n")
                f = {k: float(flip_evaluator.evaluate(hero, im, "LDR", inputsRGB=True, applyMagma=False)[1])
                     for k, im in (("raw", raw), ("smoothed", new))}
                rows.append({"plate": plate, "coating": coat, "flip_preview_vs_hero": f})
                print(rows[-1], flush=True)
                if plate == "sunset":
                    tiles.append((f"{coat}: preview, no smoothing", raw))
                    tiles.append((f"{coat}: preview, smoothed", new))
                    tiles.append((f"{coat}: final (hero)", hero))
    (HERE / "preview_smoothing.json").write_text(json.dumps({"smooth_rpp": smooth, "sigma_px": gr.SMOOTH_SIGMA_PX,
                                                             "rows": rows}, indent=1))
    h, w = tiles[0][1].shape[:2]
    sheet = Image.new("RGB", (w * 3, (h + 16) * (len(tiles) // 3)), "white")
    dr = ImageDraw.Draw(sheet)
    for i, (lab, im) in enumerate(tiles):
        x, y = (i % 3) * w, (i // 3) * (h + 16)
        sheet.paste(Image.fromarray((im * 255).astype(np.uint8)), (x, y + 16))
        dr.text((x + 4, y + 2), lab, fill="black")
    sheet.save(HERE / "preview_smoothing.png")


if __name__ == "__main__":
    main()
