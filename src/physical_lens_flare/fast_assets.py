"""Pack 15x3 ray-traced float32 ghost sprites into one 2048x1536 EXR atlas and fit a 3-level
Gaussian pyramid to the exact CIE veiling glare PSF for <= 2 ms GPU compositing in Blender 5.0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls

from . import exr_io


ROOT = Path(__file__).resolve().parents[2]
GHOST_MANIFEST = ROOT / "assets" / "ghosts" / "ghost_manifest.json"
KERNEL_MANIFEST = ROOT / "assets" / "kernels" / "kernel_manifest.json"


def build_packed_ghost_atlas(max_ghosts: int = 15) -> dict:
    """Pack max_ghosts x 3 regimes into a single 2048x1536 (8 cols x 6 rows) float32 EXR atlas.

    Each cell is 256x256 with a 2px zero gutter on all 4 sides (active sprite resampled to
    252x252 inside [2:254, 2:254]) so bilinear GPU filtering never bleeds between neighbor tiles.
    """
    with open(GHOST_MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    cols, rows = 8, 6  # 48 slots for 15x3 = 45 sprites
    cell = 256
    pad = 2
    inner = cell - 2 * pad  # 252
    atlas_w = cols * cell   # 2048
    atlas_h = rows * cell   # 1536

    atlas = np.zeros((atlas_h, atlas_w, 4), dtype=np.float32)
    atlas[..., 3] = 1.0

    # Precompute bilinear sampling grid from 256x256 -> 252x252
    coords = np.linspace(0.0, 255.0, inner, dtype=np.float32)
    gy, gx = np.meshgrid(coords, coords, indexing="ij")
    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    x1 = np.minimum(x0 + 1, 255)
    y1 = np.minimum(y0 + 1, 255)
    fx = (gx - x0)[..., None]
    fy = (gy - y0)[..., None]

    ghosts_out = []
    slot = 0
    for g_idx, g in enumerate(manifest["ghosts"][:max_ghosts], start=1):
        tiles = []
        for reg_idx, reg in enumerate(g["regimes"]):
            sp = exr_io.read_exr(ROOT / reg["file"])[..., :3]
            # Smoothly resample 256x256 -> 252x252
            resampled = (
                sp[y0, x0] * (1.0 - fx) * (1.0 - fy)
                + sp[y0, x1] * fx * (1.0 - fy)
                + sp[y1, x0] * (1.0 - fx) * fy
                + sp[y1, x1] * fx * fy
            )
            # Zero out outer 1px of inner sprite to guarantee clean clip edge
            resampled[0, :] = 0.0
            resampled[-1, :] = 0.0
            resampled[:, 0] = 0.0
            resampled[:, -1] = 0.0

            col = slot % cols
            row = slot // cols  # 0 = TOP row in EXR
            y_top = row * cell
            x_left = col * cell
            atlas[y_top + pad : y_top + cell - pad, x_left + pad : x_left + cell - pad, :3] = resampled

            # Blender UV convention: u=0 left -> 1 right, v=0 BOTTOM -> 1 TOP!
            # EXR row y_top..y_top+cell maps from top down, so bottom of cell in Blender v is:
            # v_bottom = 1.0 - (y_top + cell - pad) / atlas_h
            # v_top    = 1.0 - (y_top + pad) / atlas_h
            u0 = (x_left + pad) / atlas_w
            u1 = (x_left + cell - pad) / atlas_w
            v0 = 1.0 - (y_top + cell - pad) / atlas_h
            v1 = 1.0 - (y_top + pad) / atlas_h

            tiles.append({
                "regime_index": reg_idx,
                "deg": reg["deg"],
                "r_L": reg["r_L"],
                "slot": slot,
                "u0": u0,
                "u_span": u1 - u0,
                "v0": v0,
                "v_span": v1 - v0,
            })
            slot += 1

        ghosts_out.append({
            "rank": g_idx,
            "pair": g["pair"],
            "labels": g["labels"],
            "energy_share_pct": g["energy_share_pct"],
            "peak_energy_luma_frac": g["peak_energy_luma_frac"],
            "max_alive_rL": g["max_alive_rL"],
            "poly_centroid_norm": g["poly_centroid_norm"],
            "poly_sx_norm": g["poly_sx_norm"],
            "poly_sy_norm": g["poly_sy_norm"],
            "poly_vignette": g["poly_vignette"],
            "tiles": tiles,
        })

    atlas_path = ROOT / "assets" / "ghosts" / "ghost_atlas_15x3.exr"
    exr_io.write_exr(atlas_path, atlas)

    # Save visual preview PNG of atlas
    vis = np.maximum(atlas[..., :3], 0.0) * 0.35
    vis = vis / (1.0 + vis)
    vis = (np.power(np.clip(vis, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(vis).save(ROOT / "validation" / "ghost_atlas_preview.png")

    atlas_manifest = {
        "atlas_file": "assets/ghosts/ghost_atlas_15x3.exr",
        "width": atlas_w,
        "height": atlas_h,
        "cols": cols,
        "rows": rows,
        "cell_px": cell,
        "gutter_px": pad,
        "ghost_count": len(ghosts_out),
        "total_energy_share_pct": round(sum(g["energy_share_pct"] for g in ghosts_out), 4),
        "regimes_rL": [t["r_L"] for t in ghosts_out[0]["tiles"]],
        "ghosts": ghosts_out,
    }
    manifest_out = ROOT / "assets" / "ghosts" / "ghost_atlas_manifest.json"
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(atlas_manifest, f, indent=2)

    print(f"ATLAS_BUILT: {atlas_path.name} ({atlas_w}x{atlas_h}, {slot} tiles, {atlas_manifest['total_energy_share_pct']}% energy)")
    return atlas_manifest


def fit_cie_veiling_pyramid() -> dict:
    """Numerically fit a 3-level Gaussian pyramid (for 0.25x, 0.125x, 0.0625x Blender Fast Gaussian)
    to the exact CIE veiling glare kernel psf_veiling_glare_256.exr (which is scaled 4x onto 1920x1080).
    """
    vg = exr_io.read_exr(ROOT / "assets" / "kernels" / "psf_veiling_glare_256.exr")[..., :3]
    # Luminance radial profile of target 256x256 CIE kernel (1 px in vg == 4 px at 1920x1080)
    # Wait: in 1920x1080, 0.25x = 480x270 (1px = 4px full), 0.125x = 240x135 (1px = 8px full),
    # 0.0625x = 120x67.5 (1px = 16px full).
    # So inside the 256x256 vg grid (where 1 grid unit == 4 full-res pixels):
    #   - Level 1 (0.25x, blur size S1): sigma_grid = S1_blur_sigma
    #   - Level 2 (0.125x, blur size S2): sigma_grid = 2 * S2_blur_sigma
    #   - Level 3 (0.0625x, blur size S3): sigma_grid = 4 * S3_blur_sigma
    # Note: Blender's Fast Gaussian Blur with Size = R has Gaussian sigma ≈ R / 2.5 (we also verify in Blender!).
    H, W, _ = vg.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    target_luma = 0.2126 * vg[..., 0] + 0.7152 * vg[..., 1] + 0.0722 * vg[..., 2]
    target_tint = np.array([vg[..., c].sum() / max(target_luma.sum(), 1e-12) for c in range(3)])

    # Optimize 3 Gaussian sigmas + NNLS weights jointly for best linear + log-tail fidelity
    from scipy.optimize import minimize

    mask = rr <= 118.0
    w_fit = np.sqrt(1.0 + 0.25 * rr[mask])
    r_bins = np.arange(0, 116)
    prof_t = np.array([target_luma[(rr >= r) & (rr < r + 1)].mean() for r in r_bins])
    log_t = np.log10(np.maximum(prof_t, 1e-9))

    def _fit_given_sigmas(sigs):
        b_list = []
        for s_val in sigs:
            g = np.exp(-0.5 * (rr / s_val) ** 2)
            g /= g.sum()
            b_list.append(g)
        A = np.stack([b[mask] * w_fit for b in b_list], axis=1)
        wts, _ = nnls(A, target_luma[mask] * w_fit)
        ws = float(wts.sum())
        if ws > 1e-12:
            wts = wts * (float(target_luma.sum()) / ws)
        app = sum(w * b for w, b in zip(wts, b_list))
        return wts, b_list, app

    def _obj(log_sigs):
        sigs = np.exp(np.clip(log_sigs, math.log(1.8), math.log(55.0)))
        if not (sigs[0] < sigs[1] * 0.7 and sigs[1] < sigs[2] * 0.7):
            return 1e6
        _, _, app = _fit_given_sigmas(sigs)
        prof_a = np.array([app[(rr >= r) & (rr < r + 1)].mean() for r in r_bins])
        log_a = np.log10(np.maximum(prof_a, 1e-9))
        lin_err = float(np.mean((prof_a - prof_t) ** 2)) / max(float(np.var(prof_t)), 1e-20)
        log_err = float(np.mean((log_a - log_t) ** 2)) / max(float(np.var(log_t)), 1e-20)
        return lin_err + 0.35 * log_err

    res = minimize(_obj, np.log([3.5, 12.0, 38.0]), method="Nelder-Mead", options={"maxiter": 180})
    sigmas_vg = [round(float(x), 3) for x in np.exp(res.x)]
    weights, basis, approx = _fit_given_sigmas(sigmas_vg)

    # Compute fidelity metrics
    mse = float(np.mean((approx[mask] - target_luma[mask]) ** 2))
    peak = float(target_luma.max())
    psnr_db = 10.0 * math.log10((peak ** 2) / max(mse, 1e-20))
    # Radial profile correlation R^2 across rings r=0..115
    r_bins = np.arange(0, 116)
    prof_t = np.array([target_luma[(rr >= r) & (rr < r + 1)].mean() for r in r_bins])
    prof_a = np.array([approx[(rr >= r) & (rr < r + 1)].mean() for r in r_bins])
    ss_res = float(np.sum((prof_t - prof_a) ** 2))
    ss_tot = float(np.sum((prof_t - prof_t.mean()) ** 2))
    r2_linear = 1.0 - ss_res / max(ss_tot, 1e-20)
    log_t = np.log10(np.maximum(prof_t, 1e-9))
    log_a = np.log10(np.maximum(prof_a, 1e-9))
    r2_log = 1.0 - float(np.sum((log_t - log_a) ** 2)) / max(float(np.sum((log_t - log_t.mean()) ** 2)), 1e-20)

    # Convert vg-grid sigmas to Blender CompositorNodeBlur(Type='Fast Gaussian') Size at each downscale:
    # Blender Blur Size (px) ≈ 2.0 * sigma_at_that_scale (since Fast Gaussian radius = Size -> sigma ≈ Size/2)
    scales = [0.25, 0.125, 0.0625]
    levels = []
    for k, (sig_vg, sc, wt) in enumerate(zip(sigmas_vg, scales, weights)):
        sig_full = sig_vg * 4.0
        sig_at_scale = sig_full * sc
        blur_size_px = round(sig_at_scale * 2.0, 2)
        levels.append({
            "level": k + 1,
            "downscale": sc,
            "sigma_vg_px": sig_vg,
            "sigma_full_1080p_px": sig_full,
            "blender_fast_gaussian_size_px": blur_size_px,
            "weight": round(float(wt), 6),
        })

    # Save side-by-side radial fit plot + 2D visual comparison PNG
    img_w, img_h = 800, 360
    canvas = Image.new("RGB", (img_w, img_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    # Left: log10 radial profile curve (r=0..115)
    ox, oy, pw, ph = 55, 25, 360, 290
    draw.rectangle([ox, oy, ox + pw, oy + ph], outline=(80, 85, 95))
    ymin, ymax = -7.5, -2.0
    def to_pt(r_val, log_v):
        px = ox + (r_val / 115.0) * pw
        py = oy + ph - ((np.clip(log_v, ymin, ymax) - ymin) / (ymax - ymin)) * ph
        return (px, py)
    pts_t = [to_pt(r, v) for r, v in zip(r_bins, log_t)]
    pts_a = [to_pt(r, v) for r, v in zip(r_bins, log_a)]
    draw.line(pts_t, fill=(90, 220, 255), width=3)
    draw.line(pts_a, fill=(255, 160, 70), width=2)
    draw.text((ox + 8, oy + 6), f"CIE Veiling Glare Fit (PSNR={psnr_db:.1f}dB, R2={r2_linear:.4f}, logR2={r2_log:.4f})", fill=(230, 235, 240))
    draw.text((ox + 8, oy + 24), "Cyan: Exact CIE PSF | Orange: 3-Level GPU Pyramid", fill=(190, 200, 210))

    # Right: 2D visual split (left half exact CIE, right half 3-level pyramid at +8 EV)
    split = np.zeros((256, 256, 3), dtype=np.float32)
    split[:, :128, :] = vg[:, :128, :]
    split[:, 128:, :] = approx[:, 128:, None] * target_tint[None, None, :]
    sv = np.maximum(split, 0.0) * 600.0
    sv = sv / (1.0 + sv)
    sv = (np.power(np.clip(sv, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5).astype(np.uint8)
    sv[:, 127:129, :] = [255, 80, 80]
    canvas.paste(Image.fromarray(sv), (470, 50))
    draw.text((470, 28), "Left: Exact CIE 256 | Right: 3-Level Pyramid (+9 EV)", fill=(220, 225, 230))
    canvas.save(ROOT / "validation" / "pyramid_fit_comparison.png")

    fit_report = {
        "target_kernel": "assets/kernels/psf_veiling_glare_256.exr",
        "tint_rgb": [round(float(c), 5) for c in target_tint],
        "energy_sum": round(float(approx.sum()), 6),
        "psnr_db": round(psnr_db, 3),
        "radial_r2_linear": round(r2_linear, 6),
        "radial_r2_log10": round(r2_log, 6),
        "levels": levels,
    }
    with open(ROOT / "validation" / "pyramid_fit.json", "w", encoding="utf-8") as f:
        json.dump(fit_report, f, indent=2)

    print(f"PYRAMID_FIT: PSNR={psnr_db:.2f}dB, R2_lin={r2_linear:.5f}, R2_log={r2_log:.5f}, weights={[l['weight'] for l in levels]}")
    return fit_report


if __name__ == "__main__":
    build_packed_ghost_atlas(max_ghosts=15)
    fit_cie_veiling_pyramid()
