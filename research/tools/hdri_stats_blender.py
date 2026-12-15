"""Measure an equirectangular HDRI (EXR/HDR) inside Blender background mode.

Run:  blender -b --python research/tools/hdri_stats_blender.py -- OUT.json [--npy-dir DIR] file1.exr file2.hdr ...

For every file: size/float depth, max / median luminance, sun peak position (equirect u,v + elevation),
sun disk solid angle (half-peak area), integrated sun irradiance vs horizontal sky irradiance
(=> "sun fraction": ~0.6-0.85 for a real clear low-sun scene, far lower if the sun is clipped),
saturation checks.  Luminance = Rec.709 weights on the raw (Non-Color) buffer.
Image data are treated as DATA only.  Equirect convention (Cycles): u = 0.5 - atan2(y, x)/(2*pi),
v = 0.5 + asin(z)/pi, i.e. u=0.5 looks along +X (verified separately in hdri_orientation_test.py).
"""
import json, math, os, sys, time
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
out_json = argv[0]
npy_dir = None
files = []
i = 1
while i < len(argv):
    if argv[i] == "--npy-dir":
        npy_dir = argv[i + 1]; i += 2
    else:
        files.append(argv[i]); i += 1

SUN_SR = 6.794e-5  # nominal solid angle of the solar disk (0.5332 deg diameter), sr


def load(path):
    img = bpy.data.images.load(os.path.abspath(path), check_existing=False)
    img.colorspace_settings.name = "Non-Color"  # raw numbers, no OCIO transform
    w, h = img.size
    ch = img.channels
    buf = np.empty(w * h * ch, dtype=np.float32)
    img.pixels.foreach_get(buf)
    arr = buf.reshape(h, w, ch)  # row 0 = BOTTOM of the image (nadir)
    meta = dict(is_float=bool(img.is_float), depth=int(img.depth), channels=int(ch), size=[int(w), int(h)])
    bpy.data.images.remove(img)
    return arr, meta


def analyse(path):
    t0 = time.time()
    arr, meta = load(path)
    h, w, _ = arr.shape
    rgb = arr[..., :3]
    L = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float64)
    rows = (np.arange(h) + 0.5) / h
    cols = (np.arange(w) + 0.5) / w
    el = (rows - 0.5) * math.pi                              # elevation per row (row 0 = nadir)
    az = math.pi * (1.0 - 2.0 * cols)                        # atan2(y,x) per column (Cycles convention)
    d_omega = (2 * math.pi / w) * (math.pi / h) * np.cos(el)  # sr per pixel, per row
    ce, se = np.cos(el)[:, None], np.sin(el)[:, None]
    dirs = np.stack([ce * np.cos(az)[None, :], ce * np.sin(az)[None, :], se + 0 * az[None, :]], axis=-1)  # (h,w,3)

    # --- sun peak: smooth over ~1 px footprint (3x3 box) to ignore single hot pixels
    k = L.copy()
    k = (k + np.roll(k, 1, 0) + np.roll(k, -1, 0) + np.roll(k, 1, 1) + np.roll(k, -1, 1)) / 5.0
    upper = np.broadcast_to((el > 0)[:, None], L.shape)
    k_up = np.where(upper, k, 0.0)
    iy, ix = np.unravel_index(int(np.argmax(k_up)), k_up.shape)
    peak_pix = float(L[iy, ix])
    # centroid of the bright core (>10% of smoothed peak) within 3 deg of the argmax
    s0 = dirs[iy, ix]
    cosd = np.clip(dirs @ s0, -1, 1)
    ang = np.degrees(np.arccos(cosd))
    core = (ang < 3.0) & (k > 0.1 * k[iy, ix])
    s = (dirs[core] * L[core][:, None]).sum(0)
    s /= np.linalg.norm(s)
    ang = np.degrees(np.arccos(np.clip(dirs @ s, -1, 1)))
    sun_el = math.degrees(math.asin(s[2]))
    sun_az_atan = math.degrees(math.atan2(s[1], s[0]))
    sun_u = 0.5 - sun_az_atan / 360.0
    sun_v = 0.5 + sun_el / 180.0

    # --- sky statistics (upper hemisphere, sun neighbourhood masked)
    sky = upper & (ang > 10.0)
    w_sky = np.broadcast_to(d_omega[:, None], L.shape)
    def wmedian(x, wts):
        o = np.argsort(x)
        c = np.cumsum(wts[o]); return float(x[o][np.searchsorted(c, 0.5 * c[-1])])
    sky_med = wmedian(L[sky], w_sky[sky])                    # solid-angle weighted median
    sky_med_px = float(np.median(L[sky]))
    ring = upper & (ang > 10.0) & (ang < 30.0)
    near_med = float(np.median(L[ring]))
    all_med = float(np.median(L))
    # --- sun region radiometry
    cone = ang < 5.0
    annulus = (ang > 6.0) & (ang < 10.0)
    bg = float(np.median(L[annulus]))
    E_cone = float((L[cone] * w_sky[cone]).sum())
    omega_cone = float(w_sky[cone].sum())
    E_sun = E_cone - bg * omega_cone                         # sun radiance integral above local background (W/m2-like units)
    half = (k >= 0.5 * k[iy, ix]) & (ang < 5.0)
    omega_half = float(w_sky[half].sum())
    fwhm_deg = 2 * math.degrees(math.sqrt(omega_half / math.pi))  # equivalent-disk diameter at half peak
    L_sun_equiv = E_sun / SUN_SR                              # radiance of a 0.533 deg disk carrying the same integral
    # horizontal irradiance split (upper hemisphere, cos weighting by zenith angle)
    cosz = np.maximum(np.sin(el), 0)[:, None]
    sunmask = ang < 5.0
    E_h_sun = float(((L - bg) * w_sky * cosz)[sunmask].sum())
    E_h_sky = float((L * w_sky * cosz)[upper & ~sunmask].sum()) + bg * float((w_sky * cosz)[sunmask].sum())
    f_sun = E_h_sun / (E_h_sun + E_h_sky) if (E_h_sun + E_h_sky) > 0 else float("nan")
    # --- clipping checks
    mx = float(L.max())
    n_at_max = int((rgb.max(axis=2) >= 0.9999 * rgb.max()).sum())
    nonfinite = int((~np.isfinite(arr)).sum())
    res = dict(
        file=os.path.basename(path), **meta,
        max_luminance=mx, max_channel=float(rgb.max()), min_channel=float(rgb.min()),
        n_pixels_at_max_channel=n_at_max, nonfinite=nonfinite,
        median_luminance_all=all_med, median_luminance_sky_upper_hemi=sky_med, median_luminance_sky_pixelcount=sky_med_px,
        median_luminance_ring_10_30deg=near_med,
        peak_pixel_luminance=peak_pix, peak_smoothed=float(k[iy, ix]), peak_rgb=[float(x) for x in rgb[iy, ix]],
        sun_peak_over_sky_median=peak_pix / sky_med, sun_peak_over_ring_median=peak_pix / near_med,
        sun_peak_over_all_median=peak_pix / all_med,
        sun_elevation_deg=sun_el, sun_uv=[sun_u, sun_v], sun_atan2_deg=sun_az_atan,
        sun_pixel_xy_from_top_left=[int(ix), int(h - 1 - iy)],
        sun_dir_cycles=[float(s[0]), float(s[1]), float(s[2])],
        sun_halfpeak_equiv_diameter_deg=fwhm_deg, sun_halfpeak_solid_angle_sr=omega_half,
        sun_integral_E=E_sun, sun_equiv_disk_radiance=L_sun_equiv,
        local_background_8deg=bg, horizontal_E_sun=E_h_sun, horizontal_E_sky=E_h_sky, sun_fraction_of_horizontal_E=f_sun,
        sun_peak_rgb_ratio=[float(x / max(rgb[iy, ix])) for x in rgb[iy, ix]],
        seconds=time.time() - t0,
    )
    if npy_dir:
        os.makedirs(npy_dir, exist_ok=True)
        # 512x256 box-filtered copy (max-preserving not needed: for preview only)
        fy, fx = h // 256, w // 512
        small = rgb[:fy * 256, :fx * 512].reshape(256, fy, 512, fx, 3).mean(axis=(1, 3)) if fy >= 1 and fx >= 1 else rgb
        np.save(os.path.join(npy_dir, os.path.splitext(os.path.basename(path))[0] + "_small.npy"), small.astype(np.float32))
    return res


results = []
for f in files:
    try:
        r = analyse(f)
    except Exception as e:  # keep going on bad files
        r = dict(file=os.path.basename(f), error=repr(e))
    print("HDRI", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                              if k in ("file", "max_luminance", "sun_peak_over_sky_median", "sun_elevation_deg",
                                       "sun_fraction_of_horizontal_E", "sun_halfpeak_equiv_diameter_deg", "error")}))
    results.append(r)
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=1)
print("DONE", len(results))
