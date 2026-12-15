"""Golden regression harness: a small synthetic plate set pushed through the full v3 flare pipeline.

The golden file `golden_v3.npz` was written by the pipeline as it stood at commit 0bc4950 (before the input-contract
refactor), by running `scripts/render_cinematic.py`'s `main()` on these plates. The tracer and the chain are deterministic
(same seed, bit-identical output), so any later refactor that claims "physics unchanged" must reproduce it exactly
(within float32 round-off of reordered sums).

    python tests/golden/harness.py --write     # regenerate the golden (only when a physics change is intended)
    python -m pytest tests/test_golden_regression.py

Plates are synthetic and fully deterministic: a sky gradient, a dark ground, and a limb-darkened 0.53 deg sun disc placed by
the same pinhole projection the Cycles plates use. Three frames: sun in open sky, sun half behind a post (the occlusion
path: E_src drops with the visible disc), sun out of frame (no ghost layer).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / "golden_v3.npz"
sys.path.insert(0, str(ROOT / "src"))

W, H = 640, 360
SENSOR_MM = (36.0, 20.25)
FOCAL_MM = 50.0
F_NUMBER = 5.6
F_PX = FOCAL_MM / SENSOR_MM[0] * W
SUN_DIAM_DEG = 0.53
LIMB_U = 0.6
SUN_IRR = np.array([11.246, 9.743, 7.465]) * 2 ** -1.5     # the hero scene's sun lamp (W/m2), see research/scene_v3/REPORT.md
SUBSAMPLES = 8                                             # per pixel axis, for the analytic disc


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


FRAMES = [
    # name, d_cam (light travel direction, camera frame), occluder: x position (px) of a vertical post's left edge or None
    ("open", _unit([-0.12728, -0.11946, 0.98465]), None),
    ("occluded", _unit([0.06, 0.09, 1.0]), "half"),
    ("out_of_frame", _unit([0.55, 0.05, 1.0]), None),
]


def sun_px(d_cam):
    """Continuous image position (origin at the top-left corner, y down) of a light travelling along d_cam."""
    c = -np.asarray(d_cam)                       # camera-to-sun, camera frame (+z back, so the sun has c.z < 0)
    return W / 2 + F_PX * c[0] / -c[2], H / 2 - F_PX * c[1] / -c[2]


def disc_radiance(d_cam, occlusion=None):
    """(H, W, 3) radiance of the solar disc alone, pinhole, supersampled; integrates (sum x pixel solid angle) to SUN_IRR."""
    s = -np.asarray(d_cam)
    rho = math.radians(SUN_DIAM_DEG) / 2
    omega = 2 * math.pi * (1 - math.cos(rho))
    k = SUBSAMPLES
    o = (np.arange(k) + 0.5) / k
    X = (np.arange(W)[None, :, None, None] + o[None, None, None, :])
    Y = (np.arange(H)[:, None, None, None] + o[None, None, :, None])
    dx, dy = (X - W / 2) / F_PX, -(Y - H / 2) / F_PX
    n = np.sqrt(dx * dx + dy * dy + 1.0)
    cosg = (dx * s[0] + dy * s[1] - s[2]) / n
    sin_t = np.sqrt(np.maximum(0.0, 1 - cosg ** 2))
    q = sin_t / math.sin(rho)
    inside = (q < 1) & (cosg > 0)
    mu = np.sqrt(np.clip(1 - q * q, 0, 1))
    limb = (1 - LIMB_U + LIMB_U * mu) / (1 - LIMB_U / 3)
    a = np.where(inside, limb, 0.0)
    if occlusion == "half":
        cx, _ = sun_px(d_cam)
        a = np.where(X < cx, a, 0.0)             # a post covers the right half of the disc
    a = a.mean((2, 3))
    return (a[..., None] * SUN_IRR / omega).astype(np.float32)


def sky_plate():
    y, x = np.mgrid[:H, :W].astype(np.float32)
    sky = (0.45 + 0.4 * y / H)[..., None] * np.array([0.8, 0.95, 1.1], np.float32)
    horizon = 0.72 * H + 6 * np.sin(x / 23.0)
    ground = np.clip(y - horizon + 0.5, 0, 1)[..., None]
    plate = sky * (1 - ground) + 0.02 * ground
    post = ((x >= 400) & (x < 412))[..., None]
    return np.where(post, 0.01, plate).astype(np.float32)


def build_plates():
    """-> (frames.json dict, {file name: plate dict as build_scene_v3.read_plate returns})."""
    recs, plates = [], {}
    base = sky_plate()
    for name, d, occ in FRAMES:
        disc = disc_radiance(d, occ)
        px = sun_px(d)
        f_in = 1.0 if (0 <= px[0] < W and 0 <= px[1] < H) else 0.0
        rgba = np.concatenate([base + disc, np.ones((H, W, 1), np.float32)], -1)
        plates[f"{name}.exr"] = {"rgba": rgba, "depth": np.zeros((H, W), np.float32), "sun_disc": disc,
                                 "sun_mask": (disc[..., 1] > 0).astype(np.float32)}
        recs.append({"name": name, "file": f"{name}.exr", "d_cam": d.tolist(), "sun_px": list(px),
                     "sun_px_index": [px[0] - 0.5, px[1] - 0.5], "in_frame_fraction": f_in})
    meta = {"resolution_px": [W, H], "sensor_mm": list(SENSOR_MM), "focal_mm": FOCAL_MM, "f_number": F_NUMBER}
    return {"meta": meta, "frames": recs}, plates


RUNS = [  # (label, render_cinematic argv)
    ("preview_nonoise", ["--quality", "preview", "--no-noise"]),
    ("preview_noise_iso400", ["--quality", "preview", "--iso", "400", "--seed", "3", "--only", "open"]),
]


def run_render_cinematic():
    """Run scripts/render_cinematic.py main() on the synthetic plates -> {f'{run}/{frame}': (H, W, 3) float32}."""
    spec = importlib.util.spec_from_file_location("render_cinematic_under_test", ROOT / "scripts/render_cinematic.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    from physical_lens_flare import camera_chain as cc
    from physical_lens_flare import exr_io

    frames, plates = build_plates()
    out = {}
    saved_agx = cc.to_display_agx
    cc.to_display_agx = lambda *a, **k: None            # the display transform needs a Blender executable; compare linear only
    try:
        for label, argv in RUNS:
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                (td / "plates").mkdir()
                (td / "plates" / "frames.json").write_text(json.dumps(frames))
                rc.PLATES, rc.OUT = td / "plates", td / "final"
                rc._read_plate = lambda: (lambda p: plates[Path(p).name])
                rc.main(argv)
                for f in frames["frames"]:
                    p = td / "final" / f"{f['name']}.exr"
                    if p.exists():
                        out[f"{label}/{f['name']}"] = exr_io.read_exr(p)[..., :3].astype(np.float32)
    finally:
        cc.to_display_agx = saved_agx
    return out


def run_lamp_path():
    """The same frames through the scene-light path: plates WITHOUT the sun disc, the sun given as a lamp (direction,
    irradiance, 0.53 deg) and the post as an occlusion callback; the pipeline must insert the disc and reproduce the golden."""
    from physical_lens_flare import pipeline, sources

    cam = sources.CameraModel(W, H, FOCAL_MM, SENSOR_MM[0])
    base = sky_plate()
    out = {}
    for label, iso, seed, noise, only in (("preview_nonoise", 100.0, 0, False, None),
                                          ("preview_noise_iso400", 400.0, 3, True, "open")):
        for name, d, occ in FRAMES:
            if only and name != only:
                continue
            vis = None
            if occ == "half":
                cx = sun_px(d)[0]
                vis = lambda dirs, cx=cx: (W / 2 + cam.f_px * dirs[:, 0] / -dirs[:, 2] < cx).astype(float)  # noqa: E731
            src = sources.sun_source(cam, d, SUN_IRR, math.radians(SUN_DIAM_DEG), visibility=vis, limb_u=LIMB_U)
            img, _ = pipeline.render_flare(base, [src], cam, F_NUMBER, quality="preview", iso=iso, seed=seed, noise=noise)
            out[f"{label}/{name}"] = img
    return out


def write_golden(res):
    """float16 images (diagnostics, per-pixel tolerance) + exact float64 moments of the float32 images (tight check)."""
    blob = {}
    for k, v in res.items():
        blob[f"img:{k}"] = v.astype(np.float16)
        blob[f"sum:{k}"] = v.astype(np.float64).sum((0, 1))
        blob[f"sq:{k}"] = (v.astype(np.float64) ** 2).sum((0, 1))
    np.savez_compressed(GOLDEN, **blob)


def load_golden():
    g = np.load(GOLDEN)
    keys = sorted({k.split(":", 1)[1] for k in g.files})
    return {k: (g[f"img:{k}"].astype(np.float32), g[f"sum:{k}"], g[f"sq:{k}"]) for k in keys}


def compare(res, gold=None, flip=True):
    """-> {key: dict(max_rel_px, sum_rel, sq_rel, flip_mean)}; tolerances are applied by the test."""
    gold = gold or load_golden()
    out = {}
    for k, (img, s, q) in gold.items():
        v = res[k]
        d = np.abs(v - img) / (np.abs(img) + 1e-3)
        r = {"max_rel_px": float(d.max()),
             "sum_rel": float(np.max(np.abs(v.astype(np.float64).sum((0, 1)) - s) / np.abs(s))),
             "sq_rel": float(np.max(np.abs((v.astype(np.float64) ** 2).sum((0, 1)) - q) / np.abs(q)))}
        if flip:
            try:
                import flip_evaluator
                _, m, _ = flip_evaluator.evaluate(np.maximum(img, 0), np.maximum(v, 0), "HDR", applyMagma=False)
                r["flip_mean"] = float(m)
            except ImportError:
                r["flip_mean"] = None
        out[k] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="overwrite the golden file")
    a = ap.parse_args(argv)
    res = run_render_cinematic()
    for k, v in res.items():
        print(k, v.shape, v.sum((0, 1)))
    if not a.write and GOLDEN.exists():
        print(json.dumps(compare(res), indent=1))
    if a.write:
        write_golden(res)
        print("wrote", GOLDEN)


if __name__ == "__main__":
    main()
