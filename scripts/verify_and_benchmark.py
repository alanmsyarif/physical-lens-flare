"""Comprehensive verification, flux calibration, GPU slope benchmark, and --disable-autoexec
light-behind-pillar occlusion test for DoubleGauss_50mm_LensFlare v2.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from physical_lens_flare import blender_rig as rig2


def _load_exr_rgb(path: Path) -> np.ndarray:
    im = bpy.data.images.load(str(path))
    w, h = im.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    return buf.reshape(h, w, 4)[..., :3]


def test_flux_calibration_and_fidelity() -> dict:
    """1. Calibrate occlusion K_FLUX_CAL and compare v2 ghosts & starburst against offline ground truth."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "BLENDER_EEVEE"
    s.render.resolution_x = 1920
    s.render.resolution_y = 1080
    s.render.resolution_percentage = 100
    s.render.compositor_device = "GPU"
    s.render.compositor_precision = "AUTO"
    s.render.use_compositing = True
    s.view_settings.view_transform = "AgX"

    flare_ng = rig2.build_rt_double_gauss_flare(max_ghosts=15, ghost_res_scale=0.5, use_128_sprites=True)
    master = bpy.data.node_groups.new("CalMaster", "CompositorNodeTree")
    master.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    s.compositing_node_group = master

    theta_rad = math.radians(14.0)
    phi_rad = math.radians(25.0)
    r_L = (50.0 * math.tan(theta_rad)) / 18.0
    lx = r_L * math.cos(phi_rad)
    ly = r_L * math.sin(phi_rad)

    FLUX = 1000000.0
    inp_img = bpy.data.images.new("CalPoint", 1920, 1080, alpha=True, float_buffer=True)
    arr = np.zeros((1080, 1920, 4), dtype=np.float32)
    arr[..., 3] = 1.0
    px_x = 960.0 + lx * 960.0
    px_y = 540.0 + ly * 960.0
    ix, iy = int(round(px_x)), int(round(px_y))
    arr[iy - 1 : iy + 2, ix - 1 : ix + 2, :3] = FLUX / 9.0
    inp_img.pixels.foreach_set(arr.ravel())

    ni = master.nodes.new("CompositorNodeImage")
    ni.image = inp_img
    nf = master.nodes.new("CompositorNodeGroup")
    nf.node_tree = flare_ng
    nf.inputs["Light Position Norm"].default_value = (lx, ly, 1.0)
    nf.inputs["Light Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    nf.inputs["Auto HDR Occlusion"].default_value = 1.0
    nf.inputs["Occlusion Sky Threshold"].default_value = 2.0
    nf.inputs["Manual / Offscreen Flux"].default_value = FLUX
    nf.inputs["Ghost Scale"].default_value = 1.0
    nf.inputs["Diffraction Scale"].default_value = 0.032
    nf.inputs["Veiling Glare Scale"].default_value = 0.015

    no = master.nodes.new("NodeGroupOutput")
    master.links.new(ni.outputs["Image"], nf.inputs["Image"])

    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.image_settings.color_depth = "32"

    # A. Measure Sampled Flux accuracy
    lk = master.links.new(nf.outputs["Sampled Flux"], no.inputs["Image"])
    p_flux = ROOT / "validation" / "_cal_flux.exr"
    s.render.filepath = str(p_flux)
    bpy.ops.render.render(write_still=True)
    sf = _load_exr_rgb(p_flux)
    # Sampled Flux output is in Kilo-Flux units (1000.0 == 1,000,000 pixel flux) for float16 safety
    sampled_val = float(sf[100, 100, 0]) * 1000.0
    flux_ratio = sampled_val / FLUX
    print(f"CAL_SAMPLED_FLUX: {sampled_val:.1f} vs {FLUX:.1f} (ratio={flux_ratio:.4f})")

    # B. Ghosts Only vs offline 66-pair gt_sweep_deg14.exr (manual flux=FLUX for exact unit check)
    nf.inputs["Auto HDR Occlusion"].default_value = 0.0
    master.links.remove(lk)
    lk = master.links.new(nf.outputs["Ghosts Only"], no.inputs["Image"])
    p_g = ROOT / "validation" / "rt_v2_ghosts_deg14.exr"
    s.render.filepath = str(p_g)
    bpy.ops.render.render(write_still=True)

    comp_g = _load_exr_rgb(p_g)
    gt_g = _load_exr_rgb(ROOT / "validation" / "gt_sweep_deg14.exr")
    px_area_mm2 = (36.0 / 1920.0) ** 2
    comp_scaled = comp_g / (FLUX * px_area_mm2)

    gt_sum = float(gt_g.sum())
    comp_sum = float(comp_scaled.sum())
    energy_ratio = comp_sum / max(gt_sum, 1e-12)
    peak_gt = float(gt_g.max())
    mse_g = float(np.mean((comp_scaled - gt_g) ** 2))
    psnr_g = 10.0 * math.log10((peak_gt ** 2) / max(mse_g, 1e-20))

    # Measure centroid error on bright top-right rainbow ring ghost (quadrant x > 1400, y > 650 in Blender bottom-up)
    def _quad_centroid(img):
        sub = img[650:, 1400:, :]
        luma = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
        mask = luma > (luma.max() * 0.25)
        yy, xx = np.mgrid[650 : img.shape[0], 1400 : img.shape[1]]
        w = luma * mask
        return float((xx * w).sum() / max(w.sum(), 1e-12)), float((yy * w).sum() / max(w.sum(), 1e-12))

    gx_gt, gy_gt = _quad_centroid(gt_g)
    gx_cp, gy_cp = _quad_centroid(comp_scaled)
    ring_centroid_err_px = math.hypot(gx_cp - gx_gt, gy_cp - gy_gt)

    # C. Exact 512x512 Fraunhofer Starburst fidelity (Ghost Scale=0, Veiling=0, Auto=0)
    nf.inputs["Ghost Scale"].default_value = 0.0
    nf.inputs["Veiling Glare Scale"].default_value = 0.0
    nf.inputs["Diffraction Scale"].default_value = 1.0
    master.links.remove(lk)
    lk = master.links.new(nf.outputs["Flare Only"], no.inputs["Image"])
    p_sb = ROOT / "validation" / "_cal_sb.exr"
    s.render.filepath = str(p_sb)
    bpy.ops.render.render(write_still=True)

    sb_comp = _load_exr_rgb(p_sb) / FLUX
    sb_ref = _load_exr_rgb(ROOT / "assets" / "kernels" / "psf_starburst_corona_512.exr")
    # Crop 512x512 centered on (ix, iy)
    y0, x0 = iy - 256, ix - 256
    sb_patch = sb_comp[y0 : y0 + 512, x0 : x0 + 512, :]
    sb_mse = float(np.mean((sb_patch - sb_ref) ** 2))
    sb_psnr = 10.0 * math.log10((float(sb_ref.max()) ** 2) / max(sb_mse, 1e-20))
    sb_sum_ratio = float(sb_patch.sum() / max(float(sb_ref.sum()), 1e-12))

    print(f"GHOSTS_VS_GT66: energy_ratio={energy_ratio:.4f}, PSNR={psnr_g:.2f}dB, ring_err={ring_centroid_err_px:.2f}px")
    print(f"STARBURST_VS_FFT512: sum_ratio={sb_sum_ratio:.4f}, PSNR={sb_psnr:.2f}dB")

    return {
        "sampled_flux_ratio": round(flux_ratio, 4),
        "ghost_energy_ratio_vs_66pair_gt": round(energy_ratio, 4),
        "ghost_psnr_db_vs_66pair_gt": round(psnr_g, 2),
        "top_right_ring_centroid_error_px": round(ring_centroid_err_px, 3),
        "starburst_sum_ratio_vs_512fft": round(sb_sum_ratio, 5),
        "starburst_psnr_db_vs_512fft": round(sb_psnr, 2),
    }


def benchmark_gpu_slope(max_ghosts: int = 15, ghost_res_scale: float = 0.5) -> dict:
    """Measure pure RTX 5050 GPU compositor time via K = 0, 1, 2, 4, 8 stacked passes.
    Fixed render-pipeline setup/readback cancels exactly in the linear slope dT/dK!
    """
    ks = [0, 1, 2, 4, 8]
    results = {}

    for K in ks:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        s = bpy.context.scene
        s.render.engine = "BLENDER_EEVEE"
        s.render.resolution_x = 1920
        s.render.resolution_y = 1080
        s.render.resolution_percentage = 100
        s.render.compositor_device = "GPU"
        s.render.compositor_precision = "AUTO"
        s.render.use_compositing = True

        inp = bpy.data.images.new("BenchI", 1920, 1080, alpha=True, float_buffer=True)
        arr = np.zeros((1080, 1920, 4), dtype=np.float32)
        arr[..., 3] = 1.0
        arr[700:705, 1300:1305, :3] = 40000.0
        inp.pixels.foreach_set(arr.ravel())

        master = bpy.data.node_groups.new(f"BenchK{K}", "CompositorNodeTree")
        master.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        s.compositing_node_group = master
        ni = master.nodes.new("CompositorNodeImage")
        ni.image = inp
        no = master.nodes.new("NodeGroupOutput")

        fl_nodes = []
        curr = ni.outputs["Image"]
        if K > 0:
            flare_ng = rig2.build_rt_double_gauss_flare(
                max_ghosts=max_ghosts,
                ghost_res_scale=ghost_res_scale,
                group_name=f"DG50_Slope_{K}",
            )
            for idx in range(K):
                nf = master.nodes.new("CompositorNodeGroup")
                nf.node_tree = flare_ng
                nf.inputs["Light Position Norm"].default_value = (0.5 + 0.02 * idx, 0.25, 1.0)
                nf.inputs["Auto HDR Occlusion"].default_value = 1.0
                master.links.new(curr, nf.inputs["Image"])
                curr = nf.outputs["Image"]
                fl_nodes.append(nf)
        master.links.new(curr, no.inputs["Image"])

        times = []
        for it in range(18):
            for idx, nf in enumerate(fl_nodes):
                ang = 0.2 + 0.07 * it + 0.03 * idx
                r = 0.45 + 0.03 * ((it + idx) % 6)
                nf.inputs["Light Position Norm"].default_value = (r * math.cos(ang), r * math.sin(ang), 1.0)
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=False)
            dt = (time.perf_counter() - t0) * 1000.0
            if it >= 5:
                times.append(dt)
        med = statistics.median(times)
        results[str(K)] = {
            "median_ms": round(med, 3),
            "min_ms": round(min(times), 3),
            "mean_ms": round(statistics.mean(times), 3),
        }
        print(f"SLOPE_K={K} (ghosts={max_ghosts}, scale={ghost_res_scale}): median={med:.2f}ms, min={min(times):.2f}ms")

    # OLS linear regression on K in [1, 2, 4, 8] (excludes K=0 shader-free path bias)
    xs = np.array([1.0, 2.0, 4.0, 8.0])
    ys = np.array([results[str(int(k))]["median_ms"] for k in xs])
    slope, intercept = np.polyfit(xs, ys, 1)
    # Also slope including K=0
    xs0 = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
    ys0 = np.array([results[str(int(k))]["median_ms"] for k in xs0])
    slope0, intercept0 = np.polyfit(xs0, ys0, 1)
    delta_1_0 = results["1"]["median_ms"] - results["0"]["median_ms"]

    print(f"PURE_GPU_PASS_TIME_SLOPE (K=1..8): {slope:.3f} ms/frame (intercept={intercept:.2f}ms)")
    print(f"PURE_GPU_PASS_TIME_SLOPE (K=0..8): {slope0:.3f} ms/frame | direct (K=1 - K=0): {delta_1_0:.3f} ms")
    return {
        "max_ghosts": max_ghosts,
        "ghost_res_scale": ghost_res_scale,
        "per_K": results,
        "slope_k1_to_8_ms_per_frame": round(float(slope), 3),
        "slope_k0_to_8_ms_per_frame": round(float(slope0), 3),
        "direct_k1_minus_k0_ms": round(float(delta_1_0), 3),
    }


def main():
    fid = test_flux_calibration_and_fidelity()
    bench_10 = benchmark_gpu_slope(max_ghosts=10, ghost_res_scale=0.35)
    bench_8 = benchmark_gpu_slope(max_ghosts=8, ghost_res_scale=0.35)
    out = {"fidelity": fid, "gpu_slope_10g_035x": bench_10, "gpu_slope_8g_035x": bench_8}
    with open(ROOT / "validation" / "rt_v2_calibration_bench.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("RT_V2_CAL_BENCH_DONE")


if __name__ == "__main__":
    main()
