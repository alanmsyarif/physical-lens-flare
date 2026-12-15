"""v3 photographic flare: Cycles plate -> ghost layer (real-lens trace) -> PSF + veil + CA + vignetting + sensor -> AgX.

    python scripts/render_cinematic.py                       # every plate listed in renders/v3/plates/frames.json
    python scripts/render_cinematic.py --only hero_A --quality preview
    python scripts/render_cinematic.py --f-number 11         # iris/PSF/ghosts at f/11 (plate DOF stays as rendered)

Plates come from scripts/build_scene_v3.py. Outputs go to renders/v3/final/<name>.exr (scene-linear) and <name>.png (AgX).
Radiometry follows docs/V3_ARCHITECTURE.md: the sun's energy E_src is the sum of the plate's SunDisc pass (occlusion
included), ghosts are E_src * RI(source) * layer, and no other gain exists.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import camera_chain as cc  # noqa: E402
from physical_lens_flare import diffraction_engine as de  # noqa: E402
from physical_lens_flare import exr_io  # noqa: E402
from physical_lens_flare import ghost_renderer as gr  # noqa: E402
from physical_lens_flare import optics_engine as oe  # noqa: E402

LENS_JSON = ROOT / "src/physical_lens_flare/data/us3560079_ex1.json"
PLATES = ROOT / "renders/v3/plates"
OUT = ROOT / "renders/v3/final"


def _read_plate():
    spec = importlib.util.spec_from_file_location("build_scene_v3", ROOT / "scripts/build_scene_v3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # stdlib-only at import time; bpy is optional there
    return mod.read_plate


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="plate names (default: all in frames.json)")
    ap.add_argument("--f-number", type=float, help="default: the plate's f-number (keeps DOF consistent)")
    ap.add_argument("--quality", choices=("hero", "preview"), default="hero")
    ap.add_argument("--iso", type=float, default=100.0)
    ap.add_argument("--exposure-ev", type=float, default=0.0, help="AgX view exposure only (display)")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    frames = json.loads((PLATES / "frames.json").read_text())
    meta, todo = frames["meta"], frames["frames"]
    if a.only:
        todo = [f for f in todo if f["name"] in a.only]
    if not todo:
        sys.exit("no plates to render (run scripts/build_scene_v3.py first)")
    W, H = meta["resolution_px"]
    f_number = a.f_number or meta["f_number"]
    if a.f_number and abs(a.f_number - meta["f_number"]) > 1e-6:
        print(f"note: flare at f/{f_number}, plate DOF rendered at f/{meta['f_number']}")
    pitch = meta["sensor_mm"][0] / W
    read_plate = _read_plate()
    OUT.mkdir(parents=True, exist_ok=True)

    # Per-f-number lens products: computed once, shared by all plates.
    t0 = time.perf_counter()
    lens = oe.build_lens_from_json(LENS_JSON, f_number=f_number)
    sdf, efl = de.lens_iris(lens, f_number)
    psf = de.spectral_psf(W, pitch, f_number, efl_mm=efl, iris_sdf=sdf, height_px=H)
    veil = de.veiling_psf(W, pitch, efl_mm=efl, height_px=H, psf=psf)
    ri = oe.relative_illumination(lens, W, H, f_number)
    lca = oe.lateral_color_map(lens)
    print(f"lens products f/{f_number}: {time.perf_counter() - t0:.1f} s")

    report = {"f_number": f_number, "quality": a.quality, "frames": []}
    for fr in todo:
        t1 = time.perf_counter()
        plate = read_plate(PLATES / fr["file"])
        hdr = plate["rgba"][..., :3]
        e_src = plate["sun_disc"].sum((0, 1), dtype=np.float64)  # visible sun energy (pixel-sum units, = plate units)
        sources = []
        if fr["in_frame_fraction"] > 0 and e_src.max() > 0:
            d_cam = np.asarray(fr["d_cam"], np.float64)
            layer, info = gr.render_ghost_layer(lens, d_cam, W, H, f_number, quality=a.quality, seed=a.seed,
                                                return_info=True)
            # Plate is an ideal pinhole; the real lens puts the sun slightly lower in r (distortion). Logged, not warped.
            x_mm, y_mm = oe.primary_image_xy(lens, d_cam)
            lens_px = (W / 2 + x_mm / pitch, H / 2 - y_mm / pitch)
            sources.append(dict(xy_px=fr["sun_px_index"], E_src_rgb=e_src, ghost_layer=layer))
            ghost_note = {"paths_kept": sum(p["status"] == "kept" for p in info["paths"]),
                          "skipped_energy_rel": info["skipped_energy_rel"],
                          "lens_vs_plate_sun_px": [lens_px[0] - fr["sun_px"][0], lens_px[1] - fr["sun_px"][1]]}
        else:
            ghost_note = {"paths_kept": 0, "reason": "sun out of frame or fully occluded"}
        t2 = time.perf_counter()
        out = cc.apply_camera_chain(hdr, sources, psf, veil, f_number, iso=a.iso, seed=a.seed, efl_mm=efl,
                                    vignette=ri, lca=lca, noise=not a.no_noise)
        out = np.maximum(out, 0.0)  # spectral->Rec.709 can leave tiny negatives; clamp after compositing
        exr_io.write_exr(OUT / f"{fr['name']}.exr", out.astype(np.float32))
        cc.to_display_agx(out, OUT / f"{fr['name']}.png", exposure_ev=a.exposure_ev)
        t3 = time.perf_counter()
        rec = {"name": fr["name"], "E_src_rgb": e_src.tolist(), "ghost_s": t2 - t1, "chain_s": t3 - t2, **ghost_note}
        report["frames"].append(rec)
        print(json.dumps(rec, default=float))

    (OUT / "render_report.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
