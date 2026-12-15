"""Physical lens flare on YOUR Blender scene: render the active camera, read its lights, add the flare.

    blender -b my_scene.blend --python scripts/flare_blend.py -- --out renders/my_shot
    python scripts/flare_blend.py my_scene.blend --out renders/my_shot          # with `pip install bpy`

Writes <out>.exr (scene-linear, flare included), <out>.png (Blender AgX view) and <out>.json (sources, warnings, timings).
Uses the camera's f-stop when depth of field is on (else f/5.6). --no-vignetting (artistic, not physical) leaves out the
lens's darkening toward the frame edge: useful below ~40 mm focal length, where this 50 mm lens design runs out of field. Sun, point and spot lights flare; area lights are skipped.
No special render passes are needed: sun lamps are invisible to the camera, so the engine adds the sun's in-focus image.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse(argv):
    if "--" in argv:                       # inside Blender: our arguments follow "--"
        argv = argv[argv.index("--") + 1:]
        blend_required = False
    else:
        argv = argv[1:]
        blend_required = True
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if blend_required:
        ap.add_argument("blend", type=Path, help=".blend file to open")
    ap.add_argument("--out", type=Path, required=True, help="output path without extension")
    ap.add_argument("--quality", choices=("hero", "preview"), default="preview")
    ap.add_argument("--f-number", type=float, help="override the camera's f-stop")
    ap.add_argument("--iso", type=float, default=100.0)
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-vignetting", action="store_true",
                    help="artistic, not physical: leave out the lens's darkening toward the frame edge (for wide cameras, "
                         "or renders that already have vignetting)")
    ap.add_argument("--plate", type=Path, help="use this scene-linear EXR instead of rendering (must match the camera)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(list(sys.argv if argv is None else argv))
    import bpy
    from physical_lens_flare import blender_scene as bs
    from physical_lens_flare import pipeline

    if getattr(a, "blend", None):
        bpy.ops.wm.open_mainfile(filepath=str(a.blend))
    scene = bpy.context.scene
    fnum = a.f_number or bs.f_number(scene)
    t0 = time.perf_counter()
    passes = None
    if a.plate:
        hdr = bs.load_linear(a.plate)
    else:
        with tempfile.TemporaryDirectory() as td:     # Cycles: one disc-radiance AOV per sun gives exact sun occlusion
            hdr, passes = bs.render_with_sun_passes(scene, Path(td) / "plate.exr")
    t1 = time.perf_counter()
    cam, srcs, warnings = bs.flare_sources(scene, sun_passes=passes)
    t2 = time.perf_counter()
    out, info = pipeline.render_flare(hdr, srcs, cam, fnum, quality=a.quality, iso=a.iso, seed=a.seed, noise=not a.no_noise,
                                      lens_vignetting=not a.no_vignetting)
    t3 = time.perf_counter()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    from physical_lens_flare import exr_io
    exr_io.write_exr(a.out.with_suffix(".exr"), out)
    bs.save_display(out, a.out.with_suffix(".png"))
    info["warnings"] = warnings + info["warnings"]
    info.update(camera={"width": cam.width, "height": cam.height, "focal_mm": cam.focal_mm,
                        "sensor_width_mm": cam.sensor_width_mm}, render_s=t1 - t0, sources_s=t2 - t1, flare_s=t3 - t2)
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=1, default=float))
    for w in info["warnings"]:
        print("warning:", w)
    print(f"wrote {a.out.with_suffix('.png')}  (render {t1 - t0:.1f} s, sources {t2 - t1:.1f} s, flare {t3 - t2:.1f} s)")
    return out, info


if __name__ == "__main__":
    main()
