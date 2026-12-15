#!/usr/bin/env python3
"""v3 photographic plate scene: Poly Haven rogland_sunset + Namaqualand photoscans, Cycles, scene-linear EXR plates.

Rebuilds everything from scratch (downloads, sun-free HDRI, .blend, plates, frames.json, AgX previews):

    python scripts/build_scene_v3.py                  # everything: assets, hdri, blend, hero_A, hero_B, 48-frame sweep
    python scripts/build_scene_v3.py --hero-only      # assets, hdri, blend, then hero_A + hero_B only (no sweep)
    python scripts/build_scene_v3.py --frames 10:12   # ... then sweep frames [a, b) only (0-based, 0..47) instead of everything
    python scripts/build_scene_v3.py --stage render --hero-only    # one stage: assets | hdri | build | render | previews
    python scripts/build_scene_v3.py --stage render --only hero_A --samples 256 --denoise off

Run with a plain Python; the script re-launches itself inside Blender 5.3 (BLENDER env var overrides the exe path).
Conventions: docs/V3_ARCHITECTURE.md (36 x 20.25 mm sensor, 1920 x 1080, d_cam = light travel direction in the
camera frame, +z toward the sensor, +x right, +y up, which is Blender's camera-local frame).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

try:
    import numpy as np
except ImportError:  # the plain-python launcher does not need it
    np = None
try:
    import bpy  # noqa: F401
    from mathutils import Euler, Matrix, Quaternion, Vector
    IN_BLENDER = True
except ImportError:  # plain python: only the launcher (and the EXR readers) run
    IN_BLENDER = False

ROOT = Path(__file__).resolve().parents[1]
SCN = ROOT / "research" / "scene_v3"
ASSETS = SCN / "assets"
PLATES = ROOT / "renders" / "v3" / "plates"
BLEND = ROOT / "blend" / "v3_rogland_scene.blend"
UA = {"User-Agent": "blender5-lensflare-scenebuild/1.0"}

# ----------------------------------------------------------------------------------------------------------
# Calibration knobs (every number has a source; nothing is tuned to hide anything)
# ----------------------------------------------------------------------------------------------------------
HDRI_ID, HDRI_RES = "rogland_sunset", "8k"      # Poly Haven, CC0, Greg Zaal; 8k so the plate is <= 2 plate px per map px
SUN_ANGULAR_DIAMETER_DEG = 0.53                 # mean solar angular diameter (task spec)
# The map's own integrated sun is the default (SUN_SCALE = 1.0). research/hdri/hdri_stats.json notes the map's sun is
# probably ~2x too strong relative to its sky (sun = 74 % of horizontal irradiance vs ~62 % for a clear-sky model;
# peak/ring 3.1e5 vs physical 1.5e4-2e5). 0.5 is the defensible alternative. Records of both live in the REPORT.
SUN_SCALE = 1.0
SUN_LIMB_U = 0.6                                # linear limb darkening of the visible disc (measured in the map: centre/mean 1.25)
SUN_MASK_RADIUS_DEG = 0.40                      # pixels inside this angular radius are the "sun"; everything is refilled from sky
DEFLARE_RMAX_DEG = 14.0                         # radius out to which the capture's own starburst is removed
SPIKE_PERIOD_DEG = 36.0                         # measured: the capture lens left 10 spikes at 36 deg (even blade count)
SKY_SMOOTH_R0_DEG, SKY_SMOOTH_R1_DEG = 6.5, 9.5   # open-sky angular smoothing fades out between these radii
TERRAIN_SMOOTH_R0_DEG, TERRAIN_SMOOTH_R1_DEG = 5.0, 8.0   # same for the terrain band flattening
TERRAIN_SMALL_SIGMA_DEG = 3.0                   # terrain structure narrower than ~2 sigma (in angle) is kept
ISO_R0_DEG, ISO_R1_DEG = 2.2, 3.0                # inside 2.2 deg the aureole is treated as isotropic (faded out by 3.0 deg)
SPIKE_HALF_WIDTH_LIN_DEG = 1.1                  # linear half width of the removal window (spike FWHM measured ~0.45 deg)
EXPOSURE_EV = -1.5                              # global exposure, applied to HDRI, sun lamp and disc alike (see REPORT: ~f/5.6, ISO 100, 1/1250 s)
FOCAL_MM, SENSOR_W_MM, SENSOR_H_MM, F_NUMBER = 50.0, 36.0, 20.25, 5.6
IRIS_BLADES = 9
IRIS_ROTATION_DEG = 90.0                        # src/physical_lens_flare/data/us3560079_ex1.json iris + optics_engine.IRIS_ROTATION_RAD: edge normals at 90 deg + 40 deg k (Cycles uses the same edge-normal convention)
RES_X, RES_Y = 1920, 1080
CAM_HEIGHT_M = 0.75                             # low camera
SEED = 20260601

# Poly Haven assets (all CC0). id -> resolution
MODELS = {
    "quiver_tree_01": "2k", "quiver_tree_02": "2k", "wild_rooibos_bush": "2k", "searsia_lucida": "1k",
    "namaqualand_boulder_03": "2k", "namaqualand_boulder_04": "2k", "namaqualand_boulder_05": "2k",
    "namaqualand_boulder_06": "2k", "namaqualand_boulders_01": "2k", "namaqualand_stones_01": "2k",
    "namaqualand_rocks_01": "2k", "cheiridopsis_succulent": "2k", "crystalline_iceplant": "2k",
    "dead_quiver_branch_01": "2k", "bark_debris_01": "1k",
}
TEXTURES = {"gravelly_sand": "2k", "sandy_gravel_02": "2k"}   # both 'namaqualand' collection
TEX_MAPS = {"Diffuse": "jpg", "Rough": "jpg", "nor_gl": "jpg", "Displacement": "png"}


def log(*a):
    print("[v3]", *a, flush=True)


# ----------------------------------------------------------------------------------------------------------
# Downloads (Poly Haven API, md5-verified, resumable-by-restart)
# ----------------------------------------------------------------------------------------------------------
def http_json(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))


def fetch(url, dst: Path, md5=None):
    if dst.exists() and (md5 is None or hashlib.md5(dst.read_bytes()).hexdigest() == md5):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    log("download", url, "->", dst.relative_to(ROOT))
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if md5 and hashlib.md5(part.read_bytes()).hexdigest() != md5:
        raise RuntimeError(f"md5 mismatch for {url}")
    part.replace(dst)


def ensure_assets():
    man = {}
    mpath = ASSETS / "manifest.json"
    if mpath.exists():
        man = json.loads(mpath.read_text())

    def info(aid):
        i = http_json(f"https://api.polyhaven.com/info/{aid}")
        return {"url": f"https://polyhaven.com/a/{aid}", "license": "CC0",
                "authors": sorted((i.get("authors") or {}).keys()), "name": i.get("name", aid)}

    h = http_json(f"https://api.polyhaven.com/files/{HDRI_ID}")["hdri"][HDRI_RES]["exr"]
    fetch(h["url"], ASSETS / "hdri" / f"{HDRI_ID}_{HDRI_RES}.exr", h["md5"])
    man[HDRI_ID] = {**info(HDRI_ID), "kind": "hdri", "res": HDRI_RES, "file": h["url"]}
    for mid, res in MODELS.items():
        b = http_json(f"https://api.polyhaven.com/files/{mid}")["blend"][res]["blend"]
        d = ASSETS / "models" / mid
        fetch(b["url"], d / f"{mid}_{res}.blend", b["md5"])
        for rel, inc in b.get("include", {}).items():
            fetch(inc["url"], d / rel, inc["md5"])
        man[mid] = {**info(mid), "kind": "model", "res": res}
    for tid, res in TEXTURES.items():
        files = http_json(f"https://api.polyhaven.com/files/{tid}")
        for mp, ext in TEX_MAPS.items():
            f = files[mp][res][ext]
            fetch(f["url"], ASSETS / "textures" / tid / f"{tid}_{mp}_{res}.{ext}", f["md5"])
        man[tid] = {**info(tid), "kind": "texture", "res": res}
    mpath.write_text(json.dumps(man, indent=1))
    log("assets ok:", len(man), "entries")


# ----------------------------------------------------------------------------------------------------------
# Equirect helpers (Cycles convention, verified in research/hdri/orientation_test.json):
#   u = 0.5 - atan2(y, x)/(2 pi),  v = 0.5 + asin(z)/pi (v from the bottom),  array row 0 = top of the picture
# ----------------------------------------------------------------------------------------------------------
LUM = (0.2126, 0.7152, 0.0722)


def pix_dirs(rows, cols, W, H):
    az = (0.5 - (cols + 0.5) / W) * 2 * math.pi
    lat = ((1 - (rows + 0.5) / H) - 0.5) * math.pi
    return np.stack([np.cos(lat) * np.cos(az), np.cos(lat) * np.sin(az), np.sin(lat) + 0 * az], -1)


def dir_to_pix(d, W, H):
    az, lat = np.arctan2(d[..., 1], d[..., 0]), np.arcsin(np.clip(d[..., 2], -1, 1))
    return (0.5 - az / (2 * math.pi)) * W - 0.5, (1 - (0.5 + lat / math.pi)) * H - 0.5   # col, row


def bilerp(img, col, row):
    H, W = img.shape[:2]
    col = np.mod(col, W)
    c0 = np.floor(col).astype(int)
    r0 = np.clip(np.floor(row).astype(int), 0, H - 2)
    fc, fr = (col - c0)[..., None], np.clip(row - r0, 0, 1)[..., None]
    c1 = (c0 + 1) % W
    return ((img[r0, c0] * (1 - fc) + img[r0, c1] * fc) * (1 - fr) + (img[r0 + 1, c0] * (1 - fc) + img[r0 + 1, c1] * fc) * fr)


def sky_frame(s):
    e1 = np.cross([0, 0, 1.0], s)
    e1 /= np.linalg.norm(e1)
    return np.cross(s, e1), e1            # e2 (towards zenith), e1 (towards increasing azimuth)


def polar_dirs(s, r_rad, th):
    e2, e1 = sky_frame(s)
    R, T = np.meshgrid(r_rad, th, indexing="ij")
    return np.cos(R)[..., None] * s + np.sin(R)[..., None] * (np.cos(T)[..., None] * e2 + np.sin(T)[..., None] * e1)


def _slide(A, w, op, fill):
    """Circular 1-D sliding min/max along the last axis, window w (odd), van Herk / Gil-Werman, vectorised over rows."""
    n, pad = A.shape[-1], (w - 1) // 2
    P = np.concatenate([A[..., -pad:], A, A[..., :pad]], -1) if pad else A
    Lp = P.shape[-1]
    m = -(-Lp // w) * w
    Q = np.full(A.shape[:-1] + (m,), fill, A.dtype)
    Q[..., :Lp] = P
    B = Q.reshape(A.shape[:-1] + (m // w, w))
    f = op.accumulate(B, axis=-1).reshape(Q.shape)
    g = op.accumulate(B[..., ::-1], axis=-1)[..., ::-1].reshape(Q.shape)
    return op(g[..., : m - w + 1], f[..., w - 1:])[..., :n]


def _box_rows(a, k):
    """Box mean of width k (odd) along axis 0 with edge clamping, per channel via cumulative sums."""
    pad = k // 2
    out = np.empty_like(a)
    for c in range(a.shape[2]):
        cs = np.cumsum(np.pad(a[..., c].astype(np.float64), ((pad + 1, pad), (0, 0)), mode="edge"), axis=0)
        out[..., c] = ((cs[k:] - cs[:-k]) / k).astype(a.dtype)
    return out


def spike_delta(pol, r_deg, axes_deg):
    """Capture-lens starburst removal. In the polar map around the sun a spike is a narrow bright streak at constant angle.
    Around each spike axis, row by row (every radius gets its own structuring element, so no ring-to-ring jumps), the
    background is the grey OPENING of the row (removes streaks narrower than the element, keeps wide features and
    sky/terrain steps); delta = pol - opening >= 0 is the spike energy. Rows are then smoothed across radius."""
    nr, nth, _ = pol.shape
    dth = 360.0 / nth
    delta = np.zeros_like(pol)
    rsel = np.where((r_deg > 0.45) & (r_deg < DEFLARE_RMAX_DEG))[0]
    ax = np.array([int(round(a / dth)) % nth for a in axes_deg])
    lum = np.array(LUM)
    for i in rsel:
        r = r_deg[i]
        w = int(np.clip(round(SPIKE_HALF_WIDTH_LIN_DEG * 0.8 / r * 57.29578 / dth), 3, 1000)) | 1
        m = max(int(min(SPIKE_HALF_WIDTH_LIN_DEG * 2.0 / r * 57.29578, 17.5) / dth), 3)
        L = m + w
        idx = (ax[:, None] + np.arange(-L, L + 1)[None]) % nth                     # (axes, 2L+1)
        seg = pol[i][idx].transpose(0, 2, 1)                                       # (axes, 3, 2L+1)
        op = _slide(_slide(seg, w, np.minimum, np.inf), w, np.maximum, -np.inf)
        exc = np.maximum(seg - op, 0)[:, :, w:w + 2 * m + 1]                       # central window, (axes, 3, 2m+1)
        # a spike is never stronger than ~1.7x the amplitude measured on the clean-sky spikes (10.5, 4.1, 1.0, 0.18 at 2, 3, 5, 8 deg):
        # this keeps real narrow bright scene structure (sky slivers between ridge bushes) from being 'removed'
        cap = 22.0 * (2.0 / r) ** 3
        el = np.tensordot(lum, exc, (0, 1))
        exc = exc * np.minimum(1.0, cap / np.maximum(el, 1e-9))[:, None, :]       # cap on luminance, hue kept
        off = np.arange(-m, m + 1)
        taper = np.clip((m - np.abs(off)) / (0.6 * m + 1), 0, 1)
        for k in range(len(ax)):
            j = (ax[k] + off) % nth
            delta[i, j] = np.maximum(delta[i, j], (exc[k] * taper[None]).T)
    # Close to the sun the spikes overlap (their half width 1.1 deg / r exceeds the 36 deg spacing) and the opening cannot separate
    # them; the capture lens also left dark wedges between the rays (4x below the rays at r = 1 deg), i.e. it redistributed energy in
    # angle. The aureole is isotropic, so over sky pixels use the row's own angular MEAN (energy preserving), faded out between
    # ISO_R0 and ISO_R1; terrain pixels (only beyond ~2 deg) keep their values.
    iso = np.where(r_deg < ISO_R1_DEG)[0]
    lum = (pol[iso] - delta[iso]) @ np.array(LUM, np.float32)           # sky / terrain decided on the opening-cleaned map: a ray over terrain is terrain
    m = np.clip((lum / np.median(lum, axis=1)[:, None] - 0.6) / 0.2, 0, 1)         # sky covers > 75 % of the circle here, so its median is sky; terrain is < 0.5 of it
    m[r_deg[iso] < 2.0] = 1.0
    med = (m[..., None] * pol[iso]).sum(1) / np.maximum(m.sum(1), 1e-6)[:, None]
    med = _box_rows(med[:, None, :], 41)
    t = np.clip((ISO_R1_DEG - r_deg[iso]) / (ISO_R1_DEG - ISO_R0_DEG), 0, 1)
    w = (t * t * (3 - 2 * t))[:, None] * m
    delta[iso] = w[..., None] * (pol[iso] - med) + (1 - w[..., None]) * delta[iso]
    # rows are independent, so constant-radius stripes appear where the opening differs from row to row: smooth over ~+-5 % in radius
    # (the rays narrow with radius, so smoothing across rows overshoots at their edges: clamp to the per-row value afterwards)
    raw = np.maximum(delta, 0)
    k = int(2 * round(0.05 / math.log(r_deg[-1] / r_deg[0]) * nr) + 1)
    for _ in range(2):
        delta = _box_rows(delta, k)
    x = np.arange(nth) - nth // 2
    gk = lambda sg: np.fft.rfft(np.fft.ifftshift(np.exp(-0.5 * (x / sg) ** 2) / (np.sqrt(2 * np.pi) * sg)))
    ks = gk(0.25 / dth)                                                            # sigma 0.25 deg in angle: kills 1-3 sample ridges at the window edges
    for lo in range(0, nr, 100):
        delta[lo:lo + 100] = np.fft.irfft(np.fft.rfft(delta[lo:lo + 100], axis=1) * ks[None, :, None], n=nth, axis=1)
    delta = np.where(delta > 0, np.minimum(delta, 1.1 * raw), delta)
    del raw
    delta = np.minimum(delta, 0.9 * pol)
    # What the opening leaves of the spike halos is a 10-fold ripple (the rays' broad halos, the lens' dark wedges between them) in the
    # sky (+-10-20 %) and, stronger, in the veiling glare on the terrain below the sun. Normalised angular smoothing, sigma = half the
    # spike period (kills the ripple to < 1 %): over SKY pixels (soft mask: luminance relative to the row's 80th percentile) the
    # value becomes the sky-only mean (keeps the smooth sky gradient); over TERRAIN pixels the band between sigma_small and sigma_big
    # is replaced by the terrain-only mean (keeps the fine texture and the slow trend, drops the lens pattern; glare veils that detail anyway).
    clean = pol - delta
    k_big, k_small = gk(0.5 * SPIKE_PERIOD_DEG / dth), gk(TERRAIN_SMALL_SIGMA_DEG / dth)
    norm = lambda a, wgt, kf: np.fft.irfft(np.fft.rfft(wgt[..., None] * a, axis=1) * kf[None, :, None], n=nth, axis=1) / np.maximum(
        np.fft.irfft(np.fft.rfft(wgt, axis=1) * kf[None, :], n=nth, axis=1), 1e-3)[..., None]
    s = lambda t: t * t * (3 - 2 * t)
    rows = np.where((r_deg > 1.9) & (r_deg < SKY_SMOOTH_R1_DEG))[0]
    for lo in range(0, len(rows), 48):
        ii = rows[lo:lo + 48]
        c = clean[ii]
        lum = c @ np.array(LUM, np.float32)
        ms = np.clip((lum / np.percentile(lum, 80, axis=1)[:, None] - 0.5) / 0.4, 0, 1)
        mt = 1.0 - ms
        r = r_deg[ii]
        w_in = s(np.clip((r - 1.9) / 0.7, 0, 1))
        w_sky = (w_in * (1 - s(np.clip((r - SKY_SMOOTH_R0_DEG) / (SKY_SMOOTH_R1_DEG - SKY_SMOOTH_R0_DEG), 0, 1))))[:, None] * ms
        w_ter = (w_in * (1 - s(np.clip((r - TERRAIN_SMOOTH_R0_DEG) / (TERRAIN_SMOOTH_R1_DEG - TERRAIN_SMOOTH_R0_DEG), 0, 1))))[:, None] * mt
        out = c + w_sky[..., None] * (norm(c, ms, k_big) - c) + w_ter[..., None] * (norm(c, mt, k_big) - norm(c, mt, k_small))
        clean[ii] = out.astype(np.float32)
    return np.minimum(pol - clean, 0.9 * pol), np.ones(len(axes_deg))


def deflare_and_remove_sun(img, W, H):
    """Remove the capture's own starburst (spike_delta: per-radius grey opening along angle at the 10 spike axes; an isotropic angular-mean aureole
    inside 2.2 deg; angular smoothing of what is left over sky and terrain), then the sun disc (refilled from the ring around it).
    Returns (sunless image, calibration dict)."""
    lum = img @ np.array(LUM, np.float32)
    r0, c0 = np.unravel_index(int(lum.argmax()), lum.shape)
    n = 40
    rr, cc = np.meshgrid(np.arange(r0 - n, r0 + n + 1), np.arange(c0 - n, c0 + n + 1), indexing="ij")
    w = lum[rr, cc]
    m = w > 0.3 * w.max()
    s = (pix_dirs(rr, cc, W, H)[m] * w[m, None]).sum(0)
    s /= np.linalg.norm(s)                                   # sun direction = luminance centroid of the disc
    clean = img.copy()
    # ---- 1. starburst: polar map around the sun, spike axes, template subtraction --------------------------
    nr, nth = 2000, 7200
    r_deg = np.geomspace(0.35, DEFLARE_RMAX_DEG, nr)
    th = np.arange(nth) * (2 * math.pi / nth)
    pol = bilerp(img, *dir_to_pix(polar_dirs(s, np.radians(r_deg), th), W, H)).astype(np.float32)
    pl = pol @ np.array(LUM, np.float32)
    sel = (r_deg > 2) & (r_deg < 5)
    prof = np.log(np.maximum(pl[sel], 1e-6)).mean(0)
    prof = np.convolve(np.r_[prof[-5:], prof, prof[:5]], np.ones(11) / 11, mode="valid")
    per = int(round(SPIKE_PERIOD_DEG / 360 * nth))
    best = max(range(per), key=lambda o: sum(prof[(o + j * per) % nth] for j in range(10)))
    offs = []
    for j in range(10):
        c = (best + j * per) % nth
        win = np.arange(c - 60, c + 61) % nth
        offs.append(int(win[int(np.argmax(prof[win]))] - c))
    ax0 = (best + int(np.median(offs))) % nth
    axes = [((ax0 + j * per) % nth) * 360 / nth for j in range(10)]
    delta, gains = spike_delta(pol, r_deg, axes)
    # back-project onto the equirect map
    rmax = math.radians(DEFLARE_RMAX_DEG)
    hr = int(rmax / (math.pi / H)) + 4
    hc = int(rmax / (2 * math.pi / W) / max(math.cos(math.asin(s[2])), 0.2)) + 4
    rows = np.arange(max(r0 - hr, 0), min(r0 + hr, H - 1))
    cols = np.arange(c0 - hc, c0 + hc)
    R_, C_ = np.meshgrid(rows, cols % W, indexing="ij")
    d = pix_dirs(R_, C_, W, H)
    ang = np.arccos(np.clip(d @ s, -1, 1))
    e2, e1 = sky_frame(s)
    thp = np.mod(np.arctan2(d @ e1, d @ e2), 2 * math.pi)
    ok = (ang > math.radians(r_deg[0])) & (ang < rmax)
    fr = np.clip(np.log(np.maximum(np.degrees(ang), 1e-6) / r_deg[0]) / math.log(r_deg[-1] / r_deg[0]) * (nr - 1), 0, nr - 1.001)
    ft = thp / (2 * math.pi) * nth
    f0, t0 = np.floor(fr).astype(int), np.floor(ft).astype(int) % nth
    fr_, ft_ = (fr - f0)[..., None], (ft - np.floor(ft))[..., None]
    t1 = (t0 + 1) % nth
    dd = ((delta[f0, t0] * (1 - ft_) + delta[f0, t1] * ft_) * (1 - fr_) + (delta[f0 + 1, t0] * (1 - ft_) + delta[f0 + 1, t1] * ft_) * fr_)
    Omega = ((2 * math.pi / W) * (math.pi / H) * np.cos(((1 - (R_ + 0.5) / H) - 0.5) * math.pi))[..., None]
    cur = clean[R_, C_]
    dd = np.minimum(dd * ok[..., None], 0.9 * cur)
    flare_E = (dd * Omega).sum((0, 1))
    clean[R_, C_] = cur - dd
    # ---- 2. sun disc: refill from the ring just outside (position-angle sectors, circular median) ----------
    cur = clean[R_, C_]
    angd = np.degrees(ang)
    thd = np.degrees(thp)
    inside = angd < SUN_MASK_RADIUS_DEG
    ring = (angd >= SUN_MASK_RADIUS_DEG + 0.02) & (angd < SUN_MASK_RADIUS_DEG + 0.14)
    sec = (thd // 15).astype(int) % 24
    B = np.stack([np.median(cur[ring & (sec == k)], 0) for k in range(24)])
    fill = ((np.roll(B, 1, 0) + 2 * B + np.roll(B, -1, 0)) / 4)[sec]
    E = (np.maximum(np.where(inside[..., None], cur - fill, 0), 0) * Omega).sum((0, 1))
    clean[R_, C_] = np.where(inside[..., None], fill, cur)
    cal = {
        "sun_dir_cycles": [float(x) for x in s],
        "sun_azimuth_deg": math.degrees(math.atan2(s[1], s[0])), "sun_elevation_deg": math.degrees(math.asin(s[2])),
        "sun_pixel_xy_from_top_left": [int(c0), int(r0)], "map_size": [W, H],
        "peak_pixel_luminance": float(lum.max()),
        "sun_mask_radius_deg": SUN_MASK_RADIUS_DEG, "n_sun_pixels": int(inside.sum()),
        "E_sun_rgb": [float(x) for x in E], "E_sun_lum": float(E @ np.array(LUM)),
        "deflare_radius_deg": DEFLARE_RMAX_DEG, "spike_axes_deg": [round(a, 2) for a in axes],
        "net_deflare_energy_rgb": [float(x) for x in flare_E],            # sum(removed - added) * dOmega, ~0.1 % of the sun: the pattern mostly redistributes light
    }
    return clean, cal


def hemisphere_E(img, W, H):
    """Horizontal irradiance (sum L cos(zenith) dOmega over z>0) of an equirect map."""
    rows = np.arange(H)
    lat = ((1 - (rows + 0.5) / H) - 0.5) * math.pi
    om = (2 * math.pi / W) * (math.pi / H) * np.cos(lat)
    wgt = np.where(lat > 0, om * np.sin(lat), 0.0)
    return (img.astype(np.float64) * wgt[:, None, None]).sum((0, 1))


def read_hdri(path):
    im = bpy.data.images.load(str(path), check_existing=False)
    im.colorspace_settings.name = "Linear Rec.709"
    W, H = im.size
    a = np.empty(W * H * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return np.ascontiguousarray(a.reshape(H, W, 4)[::-1, :, :3]), W, H     # row 0 = top


def write_exr_float(path, arr):
    H, W = arr.shape[:2]
    im = bpy.data.images.new("tmp_exr", W, H, alpha=False, float_buffer=True, is_data=True)
    rgba = np.ones((H, W, 4), np.float32)
    rgba[..., :3] = arr[::-1]
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(path)
    im.file_format = "OPEN_EXR"
    im.save()
    bpy.data.images.remove(im)


def prepare_hdri(force=False):
    src = ASSETS / "hdri" / f"{HDRI_ID}_{HDRI_RES}.exr"
    dst = ASSETS / "hdri" / f"{HDRI_ID}_{HDRI_RES}_sunless.exr"
    cj = ASSETS / "hdri" / "sun_calibration.json"
    if dst.exists() and cj.exists() and not force:
        return json.loads(cj.read_text())
    t = time.time()
    img, W, H = read_hdri(src)
    E_before = hemisphere_E(img, W, H)
    clean, cal = deflare_and_remove_sun(img, W, H)
    E_after = hemisphere_E(clean, W, H)
    s_el = math.radians(cal["sun_elevation_deg"])
    E_sun = np.array(cal["E_sun_rgb"])
    cal.update({
        "horizontal_E_map_with_sun_rgb": [float(x) for x in E_before],
        "horizontal_E_sunless_sky_rgb": [float(x) for x in E_after],
        "horizontal_E_sun_rgb": [float(x) for x in E_sun * math.sin(s_el)],
        "sun_fraction_of_horizontal_E": float((E_sun @ LUM) * math.sin(s_el) / ((E_sun @ LUM) * math.sin(s_el) + E_after @ LUM)),
        "sun_fraction_of_horizontal_E_if_scale_0.5": float(0.5 * (E_sun @ LUM) * math.sin(s_el) / (0.5 * (E_sun @ LUM) * math.sin(s_el) + E_after @ LUM)),
        "closure_E_before_vs_sunless_plus_sun": float((E_after + E_sun * math.sin(s_el)) @ LUM / (E_before @ LUM)),
        "seconds": round(time.time() - t, 1),
    })
    write_exr_float(dst, clean)
    cj.write_text(json.dumps(cal, indent=1))
    log("hdri ok", json.dumps({k: cal[k] for k in ("E_sun_rgb", "sun_fraction_of_horizontal_E", "closure_E_before_vs_sunless_plus_sun")}))
    return cal


# ----------------------------------------------------------------------------------------------------------
# Scene construction: world (sunless HDRI + camera-only sun disc + AOVs), sun lamp, camera, Cycles settings
# ----------------------------------------------------------------------------------------------------------
F_PX = FOCAL_MM / SENSOR_W_MM * RES_X                      # focal length in pixels (2666.67)


def load_cal():
    return json.loads((ASSETS / "hdri" / "sun_calibration.json").read_text())


def sun_dir(cal):
    return Vector(cal["sun_dir_cycles"]).normalized()


def disc_solid_angle():
    return 2 * math.pi * (1 - math.cos(math.radians(SUN_ANGULAR_DIAMETER_DEG) / 2))


def gain():
    return 2.0 ** EXPOSURE_EV


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def _n(nt, typ, **kw):
    nd = nt.nodes.new(typ)
    for k, v in kw.items():
        setattr(nd, k, v)
    return nd


def _lk(nt, a, b):
    nt.links.new(a, b)


def make_world(scene, cal, hdri="sunless", disc=True):
    """World = HDRI (sunless by default) x 2^EV, plus a camera-ray-only limb-darkened sun disc and its AOVs.
    Disc radiance = E_sun * SUN_SCALE * 2^EV / Omega_disc * limb(mu) (mean of limb over the disc = 1), so the disc integrates
    to exactly the irradiance carried by the Sun lamp. Geometry>Position in a world shader is the ray direction."""
    w = bpy.data.worlds.new("v3_world")
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = _n(nt, "ShaderNodeOutputWorld")
    env = _n(nt, "ShaderNodeTexEnvironment", interpolation="Linear")
    path = ASSETS / "hdri" / (f"{HDRI_ID}_{HDRI_RES}_sunless.exr" if hdri == "sunless" else f"{HDRI_ID}_{HDRI_RES}.exr")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = "Linear Rec.709"
    env.image = img
    bg = _n(nt, "ShaderNodeBackground")
    bg.inputs["Strength"].default_value = gain()
    _lk(nt, env.outputs["Color"], bg.inputs["Color"])
    if not disc:
        _lk(nt, bg.outputs[0], out.inputs["Surface"])
        scene.world = w
        return w
    s = sun_dir(cal)
    rho = math.radians(SUN_ANGULAR_DIAMETER_DEG) / 2
    u = SUN_LIMB_U
    geo = _n(nt, "ShaderNodeNewGeometry")
    d = _n(nt, "ShaderNodeVectorMath", operation="NORMALIZE")
    _lk(nt, geo.outputs["Position"], d.inputs[0])
    cr = _n(nt, "ShaderNodeVectorMath", operation="CROSS_PRODUCT")
    cr.inputs[1].default_value = tuple(s)
    _lk(nt, d.outputs[0], cr.inputs[0])
    sin_t = _n(nt, "ShaderNodeVectorMath", operation="LENGTH")                     # |d x s| = sin(theta), accurate near 0
    _lk(nt, cr.outputs[0], sin_t.inputs[0])
    dt = _n(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    dt.inputs[1].default_value = tuple(s)
    _lk(nt, d.outputs[0], dt.inputs[0])
    q = _n(nt, "ShaderNodeMath", operation="DIVIDE")                              # q = sin(theta)/sin(rho) = r/R on the solar disc
    _lk(nt, sin_t.outputs["Value"], q.inputs[0])
    q.inputs[1].default_value = math.sin(rho)
    inside = _n(nt, "ShaderNodeMath", operation="LESS_THAN")
    _lk(nt, q.outputs[0], inside.inputs[0])
    inside.inputs[1].default_value = 1.0
    front = _n(nt, "ShaderNodeMath", operation="GREATER_THAN")
    _lk(nt, dt.outputs["Value"], front.inputs[0])
    front.inputs[1].default_value = 0.0
    q2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    _lk(nt, q.outputs[0], q2.inputs[0])
    _lk(nt, q.outputs[0], q2.inputs[1])
    one_m = _n(nt, "ShaderNodeMath", operation="SUBTRACT", use_clamp=True)
    one_m.inputs[0].default_value = 1.0
    _lk(nt, q2.outputs[0], one_m.inputs[1])
    mu = _n(nt, "ShaderNodeMath", operation="SQRT")
    _lk(nt, one_m.outputs[0], mu.inputs[0])
    limb = _n(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")                     # (1-u+u mu)/(1-u/3), mean over the disc = 1
    _lk(nt, mu.outputs[0], limb.inputs[0])
    limb.inputs[1].default_value = u / (1 - u / 3)
    limb.inputs[2].default_value = (1 - u) / (1 - u / 3)
    lp = _n(nt, "ShaderNodeLightPath")
    g1 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    _lk(nt, inside.outputs[0], g1.inputs[0])
    _lk(nt, front.outputs[0], g1.inputs[1])
    gate = _n(nt, "ShaderNodeMath", operation="MULTIPLY")                         # 1 on the solar disc seen by a camera ray
    _lk(nt, g1.outputs[0], gate.inputs[0])
    _lk(nt, lp.outputs["Is Camera Ray"], gate.inputs[1])
    amp = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    _lk(nt, limb.outputs[0], amp.inputs[0])
    _lk(nt, gate.outputs[0], amp.inputs[1])
    amp2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    _lk(nt, amp.outputs[0], amp2.inputs[0])
    amp2.inputs[1].default_value = gain() / disc_solid_angle()
    col = _n(nt, "ShaderNodeVectorMath", operation="SCALE")
    col.inputs[0].default_value = tuple(float(x) * SUN_SCALE for x in cal["E_sun_rgb"])
    _lk(nt, amp2.outputs[0], col.inputs["Scale"])
    em = _n(nt, "ShaderNodeEmission")
    _lk(nt, col.outputs[0], em.inputs["Color"])
    add = _n(nt, "ShaderNodeAddShader")
    _lk(nt, bg.outputs[0], add.inputs[0])
    _lk(nt, em.outputs[0], add.inputs[1])
    _lk(nt, add.outputs[0], out.inputs["Surface"])
    a1 = _n(nt, "ShaderNodeOutputAOV", aov_name="SunDisc")
    _lk(nt, col.outputs[0], a1.inputs["Color"])
    a2 = _n(nt, "ShaderNodeOutputAOV", aov_name="SunMask")
    _lk(nt, gate.outputs[0], a2.inputs["Value"])
    scene.world = w
    return w


def add_view_layer_passes(scene):
    vl = scene.view_layers[0]
    vl.use_pass_combined = True
    vl.use_pass_z = True
    for name, typ in (("SunDisc", "COLOR"), ("SunMask", "VALUE")):
        if name not in vl.aovs:
            a = vl.aovs.add()
            a.name, a.type = name, typ


def make_sun_lamp(scene, cal, scale=None):
    """Sun lamp at the measured direction: 0.53 deg diameter, strength (W/m2) = HDRI-integrated sun irradiance x SUN_SCALE x 2^EV."""
    scale = SUN_SCALE if scale is None else scale
    E = np.array(cal["E_sun_rgb"]) * scale * gain()
    L = bpy.data.lights.new("Sun", "SUN")
    L.angle = math.radians(SUN_ANGULAR_DIAMETER_DEG)
    L.energy = float(E.max())
    L.color = tuple(float(x) for x in E / E.max())
    ob = bpy.data.objects.new("Sun", L)
    scene.collection.objects.link(ob)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(sun_dir(cal))     # lamp emits along local -Z = -sun_dir
    for attr in ("visible_camera",):
        if hasattr(ob, attr):
            setattr(ob, attr, False)
    return ob


def cam_basis(az_deg, pitch_deg):
    """Camera-local axes in world coords for a camera heading az (atan2(y,x), deg) and pitch up: returns (X right, Y up, Z back)."""
    az, el = math.radians(az_deg), math.radians(pitch_deg)
    f = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    X = f.cross(Vector((0, 0, 1))).normalized()
    Z = -f
    Y = Z.cross(X)
    return X, Y, Z


def make_camera(scene, name, loc, az_deg, pitch_deg, focus_m):
    cam = bpy.data.cameras.new(name)
    cam.lens, cam.sensor_width, cam.sensor_height, cam.sensor_fit = FOCAL_MM, SENSOR_W_MM, SENSOR_H_MM, "HORIZONTAL"
    cam.clip_start, cam.clip_end = 0.05, 20000.0
    cam.dof.use_dof = True
    cam.dof.focus_distance = float(focus_m)
    cam.dof.aperture_fstop = F_NUMBER
    cam.dof.aperture_blades = IRIS_BLADES
    cam.dof.aperture_rotation = math.radians(IRIS_ROTATION_DEG)
    cam.dof.aperture_ratio = 1.0
    ob = bpy.data.objects.new(name, cam)
    scene.collection.objects.link(ob)
    set_camera_pose(ob, loc, az_deg, pitch_deg)
    return ob


def set_camera_pose(ob, loc, az_deg, pitch_deg):
    X, Y, Z = cam_basis(az_deg, pitch_deg)
    R = Matrix(((X.x, Y.x, Z.x), (X.y, Y.y, Z.y), (X.z, Y.z, Z.z)))
    ob.matrix_world = Matrix.Translation(Vector(loc)) @ R.to_4x4()


def sun_in_camera(cam_ob, cal):
    """(d_cam, sun_px (x, y from top-left corner, continuous), cos_off) for the sun seen by cam_ob (analytic, from the pose)."""
    R = cam_ob.matrix_world.to_3x3()
    s = sun_dir(cal)
    c = Vector((s.dot(R.col[0]), s.dot(R.col[1]), s.dot(R.col[2])))          # sun direction in camera-local axes (-z = forward)
    d_cam = -c                                                              # light travel direction (from sun toward the sensor)
    if c.z < 0:
        x = RES_X / 2 + F_PX * c.x / -c.z
        y = RES_Y / 2 - F_PX * c.y / -c.z
    else:
        x = y = float("nan")
    return [d_cam.x, d_cam.y, d_cam.z], [x, y], max(-c.z, 0.0)


def configure_cycles(scene, samples=256, denoise=True, res_scale=1.0):
    scene.render.engine = "CYCLES"
    r = scene.render
    r.resolution_x, r.resolution_y = int(round(RES_X * res_scale)), int(round(RES_Y * res_scale))
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.01
    c.adaptive_min_samples = 32
    c.use_denoising = bool(denoise)
    if denoise:
        c.denoiser = "OPENIMAGEDENOISE"
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if hasattr(c, "denoising_use_gpu"):
            c.denoising_use_gpu = True
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 8, 3, 3, 8, 24
    c.sample_clamp_direct = c.sample_clamp_indirect = 0.0                    # no clamping: the sun must not be clipped
    c.film_exposure = 1.0                                                   # linear multiplier (the photographic EV lives in the world and the sun lamp)
    c.pixel_filter_type = "BLACKMAN_HARRIS"
    c.filter_width = 1.5
    c.use_light_tree = True
    c.caustics_reflective = c.caustics_refractive = False
    scene.view_settings.view_transform = "AgX"                              # previews only; EXR plates are scene-linear
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.display_settings.display_device = "sRGB"
    scene.sequencer_colorspace_settings.name = "sRGB"
    r.film_transparent = False
    ims = r.image_settings
    ims.media_type = "MULTI_LAYER_IMAGE"                                   # Blender 5: multilayer EXR is a media type
    ims.file_format, ims.color_depth, ims.exr_codec = "OPEN_EXR_MULTILAYER", "32", "ZIP"
    # GPU
    try:
        pref = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                pref.compute_device_type = kind
                pref.get_devices()
                devs = [dv for dv in pref.devices if dv.type == kind]
                if devs:
                    for dv in pref.devices:
                        dv.use = dv.type == kind
                    c.device = "GPU"
                    log("cycles device", kind, [dv.name for dv in devs])
                    break
            except Exception:
                continue
    except Exception as e:
        log("GPU setup failed, CPU:", e)
    add_view_layer_passes(scene)


# ----------------------------------------------------------------------------------------------------------
# Assets: append from the Poly Haven blends, share mesh data between instances
# ----------------------------------------------------------------------------------------------------------
_TEMPLATES = {}


def asset_templates(mid):
    """Append every object of models/<mid>/*.blend once (materials and images come along) -> {name: object}.
    Templates live in a hidden collection; instances are new objects that share the mesh data (one BVH per mesh)."""
    if mid not in _TEMPLATES:
        blend = next((ASSETS / "models" / mid).glob("*.blend"))
        with bpy.data.libraries.load(str(blend), link=False) as (src, dst):
            dst.objects = list(src.objects)
        col = bpy.data.collections.get("_templates") or bpy.data.collections.new("_templates")
        if col.name not in bpy.context.scene.collection.children:
            bpy.context.scene.collection.children.link(col)
        got = {}
        for o in dst.objects:
            if o is not None:
                col.objects.link(o)
                o.hide_render = o.hide_viewport = True
                got[o.name] = o
        _TEMPLATES[mid] = got
    return _TEMPLATES[mid]


def instance(tmpl, collection, loc, rot_z_deg=0.0, scale=1.0, rot_xy_deg=(0.0, 0.0), name=None):
    o = bpy.data.objects.new(name or tmpl.name, tmpl.data)
    collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (math.radians(rot_xy_deg[0]), math.radians(rot_xy_deg[1]), math.radians(rot_z_deg))
    o.scale = (scale, scale, scale) if np.isscalar(scale) else scale
    return o


# ----------------------------------------------------------------------------------------------------------
# Composition (sun frame: b = forward along the sun azimuth, a = to the right of it; metres) and ground
# ----------------------------------------------------------------------------------------------------------
TERRAIN_RMS_M = 0.10                 # macro undulation of the ground (random-Fourier terrain), same function for vertices and placement
GROUND_CELL_M = 2.0                  # base grid; Cycles adaptive subdivision (1 px) carves the micro relief from the scanned displacement
GROUND_DISP_M = 0.05                 # displacement height of the scanned gravel (tile 2.48 m)
GROUND_FADE_M = (24.0, 120.0)        # ground cross-fades into the HDRI terrain between these camera distances
T1_AB = (-2.4, 8.2)                  # hero quiver tree (quiver_tree_01) in the sun frame
HERO_A = dict(a=0.0, b=0.0, off_deg=7.5, pitch_deg=6.0, focus_m=8.2)
HERO_B = dict(u=0.262, v=-0.050, off_deg=3.5, pitch_deg=6.8)       # sun ray crosses the tree plane at (u, v) m: a limb edge cuts the disc
_SF = {}


def set_frame(cal):
    az = math.radians(cal["sun_azimuth_deg"])
    h = Vector((math.cos(az), math.sin(az), 0.0))
    _SF.update(h=h, r=Vector((h.y, -h.x, 0.0)), az=cal["sun_azimuth_deg"])


def wxy(a, b):
    return _SF["r"] * a + _SF["h"] * b


_TER = {}


def ground_z(x, y):
    """Macro terrain height (m); vectorised. Random Fourier modes, wavelengths 6..120 m, rms TERRAIN_RMS_M."""
    if not _TER:
        rng = np.random.default_rng(SEED + 1)
        n = 30
        lam = np.exp(rng.uniform(np.log(6.0), np.log(120.0), n))
        amp = (lam / 20.0) ** 0.9
        amp *= TERRAIN_RMS_M / math.sqrt((amp ** 2).sum() / 2)
        _TER.update(k=2 * math.pi / lam, th=rng.uniform(0, 2 * math.pi, n), ph=rng.uniform(0, 2 * math.pi, n), A=amp)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    z = 0.0
    for k, th, ph, A in zip(_TER["k"], _TER["th"], _TER["ph"], _TER["A"]):
        z = z + A * np.sin(k * (x * math.cos(th) + y * math.sin(th)) + ph)
    return z


def _mix(nt, kind, fac, a, b):
    """Mix node (RGBA or FLOAT); fac/a/b are sockets or constants."""
    n = _n(nt, "ShaderNodeMix", data_type=kind)
    ia, ib, io = (6, 7, 2) if kind == "RGBA" else (2, 3, 0)
    for idx, v in ((0, fac), (ia, a), (ib, b)):
        if isinstance(v, (int, float, tuple, list)):
            n.inputs[idx].default_value = v
        else:
            nt.links.new(v, n.inputs[idx])
    return n.outputs[io]


def ground_material(scene):
    m = bpy.data.materials.new("v3_ground")
    m.use_nodes = True
    m.displacement_method = "BOTH"
    nt = m.node_tree
    nt.nodes.clear()
    out = _n(nt, "ShaderNodeOutputMaterial")
    pr = _n(nt, "ShaderNodeBsdfPrincipled")
    tc = _n(nt, "ShaderNodeTexCoord")

    def layer(tid, size_m, rot_deg, off):
        mp = _n(nt, "ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1 / size_m, 1 / size_m, 1)
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(rot_deg))
        mp.inputs["Location"].default_value = (off[0], off[1], 0)
        _lk(nt, tc.outputs["Object"], mp.inputs["Vector"])
        res = {}
        for mpname, key, cs in (("Diffuse", "col", "sRGB"), ("Rough", "rough", "Non-Color"), ("Displacement", "disp", "Non-Color")):
            ext = TEX_MAPS[mpname]
            img = bpy.data.images.load(str(ASSETS / "textures" / tid / f"{tid}_{mpname}_{TEXTURES[tid]}.{ext}"), check_existing=True)
            img.colorspace_settings.name = cs
            tx = _n(nt, "ShaderNodeTexImage", interpolation="Linear", extension="REPEAT")
            tx.image = img
            _lk(nt, mp.outputs[0], tx.inputs["Vector"])
            res[key] = tx.outputs["Color"]
        return res

    def noise(scale, detail=3.0, lo=0.40, hi=0.60, w=0.0):
        nz = _n(nt, "ShaderNodeTexNoise", noise_dimensions="4D" if w else "3D")
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = detail
        if w:
            nz.inputs["W"].default_value = w
        _lk(nt, tc.outputs["Object"], nz.inputs["Vector"])
        mr = _n(nt, "ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = lo, hi
        _lk(nt, nz.outputs["Fac"], mr.inputs["Value"])
        return mr.outputs["Result"]

    a1 = layer("gravelly_sand", 2.48, 0.0, (0.0, 0.0))
    a2 = layer("gravelly_sand", 2.48 * 0.63, 47.0, (0.31, 0.57))             # same scan at another scale/rotation: breaks the tiling
    b1 = layer("sandy_gravel_02", 2.53, 113.0, (0.17, 0.83))
    m1, m2 = noise(0.21), noise(0.075, lo=0.52, hi=0.62)                     # patch masks, ~5 m and ~13 m
    col = _mix(nt, "RGBA", m1, a1["col"], a2["col"])
    col = _mix(nt, "RGBA", m2, col, b1["col"])
    rgh = _mix(nt, "FLOAT", m1, a1["rough"], a2["rough"])
    rgh = _mix(nt, "FLOAT", m2, rgh, b1["rough"])
    dsp = _mix(nt, "FLOAT", m1, a1["disp"], a2["disp"])
    dsp = _mix(nt, "FLOAT", m2, dsp, b1["disp"])
    # large-scale albedo variation (dry / dusty patches), +-12 %
    v = noise(0.045, 2.0, 0.3, 0.7, 7.3)
    tint = _mix(nt, "RGBA", v, (0.88, 0.85, 0.82, 1.0), (1.10, 1.07, 1.02, 1.0))
    mulc = _n(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    mulc.inputs[0].default_value = 1.0
    _lk(nt, col, mulc.inputs[6])
    _lk(nt, tint, mulc.inputs[7])
    # low scrub / dead brush cover: dark brown-green patches (~3 m) made of clumps (~0.8 m), ~30 % of the ground
    patch = noise(0.30, 4.0, 0.48, 0.60, 3.1)
    clump = noise(1.25, 3.0, 0.42, 0.62, 9.7)
    veg = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    _lk(nt, patch, veg.inputs[0])
    _lk(nt, clump, veg.inputs[1])
    scrub = _mix(nt, "RGBA", veg.outputs[0], mulc.outputs[2], (0.050, 0.043, 0.026, 1.0))
    # aerial darkening with camera distance (the HDRI terrain behind is scrub-dark too)
    cd0 = _n(nt, "ShaderNodeCameraData")
    far = _n(nt, "ShaderNodeMapRange")
    far.inputs["From Min"].default_value, far.inputs["From Max"].default_value = 25.0, 110.0
    far.inputs["To Min"].default_value, far.inputs["To Max"].default_value = 0.0, 0.55
    _lk(nt, cd0.outputs["View Distance"], far.inputs["Value"])
    dark = _mix(nt, "RGBA", far.outputs["Result"], scrub, (0.045, 0.038, 0.025, 1.0))
    _lk(nt, dark, pr.inputs["Base Color"])
    rgh2 = _mix(nt, "FLOAT", veg.outputs[0], rgh, 0.95)
    _lk(nt, rgh2, pr.inputs["Roughness"])
    pr.inputs["Specular IOR Level"].default_value = 0.35
    disp = _n(nt, "ShaderNodeDisplacement")
    disp.inputs["Midlevel"].default_value = 0.5
    disp.inputs["Scale"].default_value = GROUND_DISP_M
    _lk(nt, dsp, disp.inputs["Height"])
    _lk(nt, disp.outputs[0], out.inputs["Displacement"])
    # fade into the HDRI terrain with camera distance
    cd = _n(nt, "ShaderNodeCameraData")
    fade = _n(nt, "ShaderNodeMapRange")
    fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = GROUND_FADE_M
    fade.inputs["To Min"].default_value, fade.inputs["To Max"].default_value = 0.0, 1.0
    _lk(nt, cd.outputs["View Distance"], fade.inputs["Value"])
    tr = _n(nt, "ShaderNodeBsdfTransparent")
    mx = _n(nt, "ShaderNodeMixShader")
    _lk(nt, fade.outputs["Result"], mx.inputs[0])
    _lk(nt, pr.outputs[0], mx.inputs[1])
    _lk(nt, tr.outputs[0], mx.inputs[2])
    _lk(nt, mx.outputs[0], out.inputs["Surface"])
    return m


def build_ground(scene, col):
    half_a, b0, b1 = 110.0, -40.0, 220.0
    na, nb = int(2 * half_a / GROUND_CELL_M) + 1, int((b1 - b0) / GROUND_CELL_M) + 1
    A, Bb = np.meshgrid(np.linspace(-half_a, half_a, na), np.linspace(b0, b1, nb), indexing="ij")
    X = _SF["r"].x * A + _SF["h"].x * Bb
    Y = _SF["r"].y * A + _SF["h"].y * Bb
    Z = ground_z(X, Y)
    verts = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    idx = np.arange(na * nb).reshape(na, nb)
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new("v3_ground")
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(quads.size)
    me.loops.foreach_set("vertex_index", quads.ravel())
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(quads), 4, np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    me.update(calc_edges=True)
    me.materials.append(ground_material(scene))
    ob = bpy.data.objects.new("v3_ground", me)
    col.objects.link(ob)
    md = ob.modifiers.new("adaptive", "SUBSURF")
    md.subdivision_type = "CATMULL_CLARK"
    md.levels = md.render_levels = 2
    md.use_adaptive_subdivision = True
    md.adaptive_space = "PIXEL"
    md.adaptive_pixel_size = 1.0
    sc = scene.cycles
    sc.dicing_rate, sc.preview_dicing_rate, sc.offscreen_dicing_scale, sc.max_subdivisions = 1.0, 1.0, 8.0, 14
    return ob


# model variant helpers ------------------------------------------------------------------------------------
import re as _re


def variants(mid):
    """{variant: {lod: object_name}} for a Poly Haven model blend (LOD suffix optional, absent = LOD0)."""
    v = {}
    for n in asset_templates(mid):
        mm = _re.match(r"^(.*?)(?:_LOD(\d))?$", n)
        if mm.group(1) != "leaf_UV":
            v.setdefault(mm.group(1), {})[int(mm.group(2) or 0)] = n
    return v


def lod_for(d, avail):
    ks = sorted(avail)
    return ks[min(0 if d < 10 else 1 if d < 28 else 2 if d < 70 else 3, len(ks) - 1)]


# ----------------------------------------------------------------------------------------------------------
# Scene content: hero objects + seeded scatter, cameras, build
# ----------------------------------------------------------------------------------------------------------
HERO_TREE_YAW_DEG, HERO_TREE_SINK_M = 20.0, 0.05
HERO_ITEMS = [   # model, (a, b) sun-frame position [m], yaw deg, scale, sink as a fraction of the object height
    ("namaqualand_boulder_03", (2.2, 10.8), 35.0, 1.0, 0.10),
    ("namaqualand_boulder_04", (-7.0, 15.5), 200.0, 1.0, 0.10),
    ("namaqualand_boulder_05", (-1.0, 6.2), 70.0, 1.0, 0.15),
    ("namaqualand_boulder_06", (3.6, 7.0), 10.0, 1.0, 0.12),
    ("quiver_tree_02", (7.5, 17.0), 140.0, 1.0, 0.0),
    ("quiver_tree_02", (-11.0, 24.0), 300.0, 1.25, 0.0),
    ("quiver_tree_01", (13.0, 36.0), 80.0, 0.9, 0.0),
    ("quiver_tree_01", (-16.0, 48.0), 230.0, 1.1, 0.0),
]
SCATTER = [   # model, count, scale range, forward range b [m], sink fraction of height, max tilt deg, clump size [m] (0 = uniform)
    ("namaqualand_stones_01", 1500, (0.7, 1.6), (5, 80), 0.35, 14, 1.2),
    ("namaqualand_rocks_01", 700, (0.8, 1.7), (5, 90), 0.30, 10, 1.6),
    ("namaqualand_boulders_01", 260, (0.8, 2.0), (6, 110), 0.20, 6, 3.0),
    ("wild_rooibos_bush", 650, (0.8, 1.6), (6, 100), 0.05, 4, 2.2),
    ("searsia_lucida", 140, (0.6, 1.2), (8, 110), 0.0, 3, 3.5),
    ("cheiridopsis_succulent", 300, (0.7, 1.4), (5, 60), 0.10, 4, 1.3),
    ("crystalline_iceplant", 500, (0.8, 1.6), (5, 60), 0.10, 4, 1.0),
    ("dead_quiver_branch_01", 40, (0.8, 1.6), (5, 50), 0.30, 6, 0.0),
    ("bark_debris_01", 40, (0.8, 1.5), (5, 50), 0.30, 6, 0.0),
]


def tree_pose():
    p = wxy(*T1_AB)
    return p.x, p.y, float(ground_z(p.x, p.y)) - HERO_TREE_SINK_M


def hero_b_camera(cal):
    """Camera position / heading for hero_B: the sun ray from the camera passes the hero tree's plane (perpendicular to the sun
    direction, through the crown) at plane coords (u, v); u, v come from a transmittance map of the tree seen along the sun
    (research notes in REPORT.md): there a limb edge crosses a disc of the sun's size, V ~ 0.5."""
    s = sun_dir(cal)
    el = math.degrees(math.asin(s.z))
    Xc, Yc, _ = cam_basis(cal["sun_azimuth_deg"] + 180.0, -el)
    tx, ty, tz = tree_pose()
    Q = Vector((tx, ty, tz + 2.2)) + HERO_B["u"] * Xc + HERO_B["v"] * Yc
    t = (Q.z - CAM_HEIGHT_M) / s.z
    for _ in range(4):                                              # camera stands on the (undulating) ground
        C = Q - t * s
        t = (Q.z - (float(ground_z(C.x, C.y)) + CAM_HEIGHT_M)) / s.z
    C = Q - t * s
    return dict(loc=(C.x, C.y, float(ground_z(C.x, C.y)) + CAM_HEIGHT_M), az=cal["sun_azimuth_deg"] + HERO_B["off_deg"],
                pitch=HERO_B["pitch_deg"], focus=t)


def hero_a_camera(cal):
    p = wxy(HERO_A["a"], HERO_A["b"])
    return dict(loc=(p.x, p.y, float(ground_z(p.x, p.y)) + CAM_HEIGHT_M), az=cal["sun_azimuth_deg"] + HERO_A["off_deg"],
                pitch=HERO_A["pitch_deg"], focus=HERO_A["focus_m"])


def sweep_camera(cal, i, n=48):
    """Frame i of the 48-frame sweep: the camera trucks sideways 3.4 m through the sun-tree line (the sun is at infinity, so
    only parallax can change what occludes it) while panning to keep the tree roughly centred; pitch eases 7.2 -> 6.4 deg."""
    t = i / (n - 1)
    hb = hero_b_camera(cal)
    L = -1.7 + 3.4 * t
    C0 = Vector(hb["loc"])
    xy = C0 + _SF["r"] * L
    off = HERO_B["off_deg"] + 0.9 * math.degrees(math.atan2(L, hb["focus"] * 0.975))
    z = float(ground_z(xy.x, xy.y)) + CAM_HEIGHT_M
    tx, ty, tz = tree_pose()
    return dict(loc=(xy.x, xy.y, z), az=cal["sun_azimuth_deg"] + off, pitch=7.2 - 0.8 * t,
                focus=float((Vector((tx, ty, tz + 2.2)) - Vector((xy.x, xy.y, z))).length))


def place_scene(scene, col, cal):
    rng = np.random.default_rng(SEED)
    s = sun_dir(cal)
    cams = [hero_a_camera(cal), hero_b_camera(cal)]
    cam_xy = [Vector(c["loc"][:2] + (0.0,)) for c in cams]
    tx, ty, tz = tree_pose()
    n_inst = 0
    t1 = asset_templates("quiver_tree_01")["quiver_tree_01_LOD0"]
    instance(t1, col, (tx, ty, tz), rot_z_deg=HERO_TREE_YAW_DEG, name="hero_tree")
    n_inst += 1

    def dist_cam(x, y):
        return min((Vector((x, y, 0)) - c).length for c in cam_xy)

    def sun_ray_clear(x, y, ztop, halfw):
        """True if an object (top height ztop, half width halfw) cannot reach the sun ray of a hero camera."""
        for c in cams:
            cx, cy, cz = c["loc"]
            d = (Vector((x, y, 0)) - Vector((cx, cy, 0)))
            along = d.dot(Vector((s.x, s.y, 0)).normalized())                    # horizontal distance along the sun azimuth
            if along <= 0:
                continue
            across = abs(d.dot(Vector((-s.y, s.x, 0)).normalized()))
            ray_z = cz + along * math.tan(math.asin(s.z))
            if across < halfw + 0.6 + 0.05 * along and ztop > ray_z - 0.3 and along < 14:
                return False
        return True

    def put(mid, variant, x, y, yaw, scale, sink_frac, tilt, d):
        v = variants(mid)
        vv = v[variant]
        lod = lod_for(d, list(vv))
        tmpl = asset_templates(mid)[vv[lod]]
        h = tmpl.dimensions.z * scale
        z = float(ground_z(x, y)) - sink_frac * h
        tl = (rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt)) if tilt else (0.0, 0.0)
        return instance(tmpl, col, (x, y, z), rot_z_deg=yaw, scale=scale, rot_xy_deg=tl), h

    for mid, (a, b), yaw, scale, sink in HERO_ITEMS:
        p = wxy(a, b)
        vs = sorted(variants(mid))
        put(mid, vs[0] if mid != "quiver_tree_01" else vs[0], p.x, p.y, yaw, scale, sink, 3.0, 0.0)
        n_inst += 1
    for mid, count, (s0, s1), (b0, b1), sink, tilt, clump in SCATTER:
        vs = sorted(variants(mid))
        placed = tries = 0
        centres = []
        while placed < count and tries < count * 40:
            tries += 1
            if clump and centres and rng.random() < 0.8:                       # 80 % of the instances grow in clumps
                cb, ca = centres[int(rng.integers(len(centres)))]
                b, a = cb + rng.normal(0, clump), ca + rng.normal(0, clump)
                if not (b0 <= b <= b1):
                    continue
            else:
                b = math.exp(rng.uniform(math.log(b0), math.log(b1)))
                a = rng.uniform(-(5.0 + 0.55 * b), 5.0 + 0.55 * b)
                if clump and rng.random() < 0.12:
                    centres.append((b, a))
            p = wxy(a, b)
            if dist_cam(p.x, p.y) < 2.5 or (Vector((p.x - tx, p.y - ty, 0))).length < 0.9:
                continue
            vi = vs[int(rng.integers(len(vs)))]
            d = dist_cam(p.x, p.y)
            sc = rng.uniform(s0, s1)
            lod = lod_for(d, list(variants(mid)[vi]))
            tm = asset_templates(mid)[variants(mid)[vi][lod]]
            ztop = float(ground_z(p.x, p.y)) + tm.dimensions.z * sc
            if tm.dimensions.z * sc > 0.6 and not sun_ray_clear(p.x, p.y, ztop, 0.5 * max(tm.dimensions.x, tm.dimensions.y) * sc):
                continue
            put(mid, vi, p.x, p.y, rng.uniform(0, 360), sc, sink, tilt, d)
            placed += 1
        n_inst += placed
        log(f"scatter {mid}: {placed}/{count}")
    return n_inst, cams


def build_scene(cal, save=True):
    sc = reset_scene()
    set_frame(cal)
    configure_cycles(sc, samples=256, denoise=True)
    make_world(sc, cal, "sunless", disc=True)
    make_sun_lamp(sc, cal)
    col = bpy.data.collections.new("v3_scene")
    sc.collection.children.link(col)
    build_ground(sc, col)
    n, cams = place_scene(sc, col, cal)
    for name, c in (("hero_A", cams[0]), ("hero_B", cams[1])):
        make_camera(sc, name, c["loc"], c["az"], c["pitch"], c["focus"])
    make_camera(sc, "sweep", cams[1]["loc"], cams[1]["az"], cams[1]["pitch"], cams[1]["focus"])
    sc.camera = bpy.data.objects["hero_A"]
    sc.frame_start = sc.frame_end = 1
    # drop the unused templates (keeps only the meshes the instances use) and save with relative paths
    tcol = bpy.data.collections.get("_templates")
    if tcol:
        for o in list(tcol.objects):
            bpy.data.objects.remove(o)
        bpy.data.collections.remove(tcol)
    _TEMPLATES.clear()
    for _ in range(2):
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    log(f"scene: {n} instances, {len(bpy.data.meshes)} meshes, {len(bpy.data.materials)} materials, {len(bpy.data.images)} images")
    if save:
        BLEND.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.file.make_paths_relative()
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True, relative_remap=True)
        log("saved", BLEND.relative_to(ROOT), f"{BLEND.stat().st_size / 1e6:.1f} MB")
    return sc


# ----------------------------------------------------------------------------------------------------------
# Minimal scanline OpenEXR reader (Blender multilayer output: float32/half, NONE / ZIPS / ZIP), no dependencies
# ----------------------------------------------------------------------------------------------------------
def read_exr_channels(path):
    """-> {channel_name: (H, W) float32}, row 0 = top of the picture. Single- or multi-part scanline EXR (Blender 5 writes one
    part per pass); float32/half; NONE / ZIPS / ZIP. Tiled and deep files are rejected."""
    import struct
    b = Path(path).read_bytes()
    if b[:4] != b"\x76\x2f\x31\x01":
        raise ValueError("not an OpenEXR file")
    flags = struct.unpack_from("<i", b, 4)[0]
    if flags & (0x200 | 0x800):
        raise NotImplementedError("tiled / deep EXR")
    multipart = bool(flags & 0x1000)
    pos, parts = 8, []
    while True:
        if multipart and b[pos] == 0:                       # empty header ends the header list
            pos += 1
            break
        hdr = {}
        while b[pos] != 0:
            e = b.index(b"\0", pos)
            name = b[pos:e].decode()
            pos = e + 1
            pos = b.index(b"\0", pos) + 1                   # attribute type string
            size = struct.unpack_from("<i", b, pos)[0]
            pos += 4
            hdr[name] = b[pos:pos + size]
            pos += size
        pos += 1
        parts.append(hdr)
        if not multipart:
            break
    dt = {1: np.dtype("<f2"), 2: np.dtype("<f4")}
    tabs = []
    for h in parts:                                          # offset tables, part after part
        x0, y0, x1, y1 = struct.unpack("<4i", h["dataWindow"])
        lpb = {0: 1, 2: 1, 3: 16}[h["compression"][0]]
        n = struct.unpack("<i", h["chunkCount"])[0] if "chunkCount" in h else -(-(y1 - y0 + 1) // lpb)
        tabs.append(np.frombuffer(b, "<u8", n, pos))
        pos += 8 * n
    out = {}
    for pi, (h, offs) in enumerate(zip(parts, tabs)):
        ch, d, p = [], h["channels"], 0
        while d[p] != 0:
            e = d.index(b"\0", p)
            ch.append((d[p:e].decode(), struct.unpack_from("<i", d, e + 1)[0]))
            p = e + 1 + 16
        comp = h["compression"][0]
        x0, y0, x1, y1 = struct.unpack("<4i", h["dataWindow"])
        W, H = x1 - x0 + 1, y1 - y0 + 1
        lpb = {0: 1, 2: 1, 3: 16}[comp]
        arr = {nm: np.empty((H, W), np.float32) for nm, _ in ch}
        for off in offs:
            o = int(off) + (4 if multipart else 0)
            y, sz = struct.unpack_from("<ii", b, o)
            data = b[o + 8:o + 8 + sz]
            n = min(lpb, H - (y - y0))
            raw = n * sum(W * dt[t].itemsize for _, t in ch)
            if comp != 0 and sz < raw:
                a = np.frombuffer(zlib.decompress(data), np.uint8).astype(np.int64)
                a = np.concatenate([a[:1], (a[0] + np.cumsum(a[1:] - 128)) & 255]).astype(np.uint8)   # undo the delta predictor
                r = np.empty_like(a)
                r[0::2], r[1::2] = a[:(len(a) + 1) // 2], a[(len(a) + 1) // 2:]                     # undo the byte reorder
                data = r.tobytes()
            q = 0
            for j in range(n):
                for nm, t in ch:
                    arr[nm][y - y0 + j] = np.frombuffer(data, dt[t], W, q)
                    q += W * dt[t].itemsize
        out.update(arr)
    return out


def read_plate(path):
    """Multilayer plate -> dict(rgba (H,W,4), depth (H,W), sun_disc (H,W,3), sun_mask (H,W)) float32."""
    c = read_exr_channels(path)

    def pick(*cands):
        for k in cands:
            if k in c:
                return c[k]
        raise KeyError(f"none of {cands} in {sorted(c)}")
    L = next(k.split(".Combined")[0] for k in c if k.endswith("Combined.R"))
    return {
        "rgba": np.stack([pick(f"{L}.Combined.{k}") for k in "RGBA"], -1),
        "depth": pick(f"{L}.Depth.Z", f"{L}.Z.Z", f"{L}.Depth.V"),
        "sun_disc": np.stack([pick(f"{L}.SunDisc.{k}") for k in "RGB"], -1),
        "sun_mask": pick(f"{L}.SunMask.X", f"{L}.SunMask.V", f"{L}.SunMask.R"),
    }


def render_still(scene, path):
    """Render the active camera to a multilayer EXR at `path`; returns seconds."""
    scene.render.filepath = str(path)
    scene.render.use_file_extension = True
    t = time.time()
    for attempt in range(4):
        try:
            bpy.ops.render.render(write_still=True)
            break
        except RuntimeError as e:           # an 8 GB card shared with other programs can fail the OptiX BVH build ("Illegal address"): wait and retry
            log(f"render failed ({str(e).splitlines()[0][:80]}), attempt {attempt + 1}/4")
            if attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))
    return time.time() - t


def write_preview(rgb, path, ev=0.0):
    """AgX-viewed 8-bit preview of a scene-linear (H, W, 3) array (previews only; the plates are never tone mapped)."""
    H, W = rgb.shape[:2]
    sc = bpy.data.scenes.new("_preview")
    sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = "AgX", "None", ev
    sc.display_settings.display_device = "sRGB"
    ims = sc.render.image_settings
    ims.media_type = "IMAGE"
    ims.file_format = "JPEG" if str(path).lower().endswith(".jpg") else "PNG"
    ims.quality = 93
    ims.color_mode = "RGB"
    im = bpy.data.images.new("_prev", W, H, float_buffer=True)
    im.colorspace_settings.name = "Linear Rec.709"
    a = np.ones((H, W, 4), np.float32)
    a[..., :3] = np.nan_to_num(rgb[::-1])
    im.pixels.foreach_set(a.ravel())
    im.save_render(str(path), scene=sc)
    bpy.data.images.remove(im)
    bpy.data.scenes.remove(sc)


# ----------------------------------------------------------------------------------------------------------
# Rendering, plate records (frames.json), previews
# ----------------------------------------------------------------------------------------------------------
PREVIEWS = SCN / "previews"
HERO_SAMPLES, SWEEP_SAMPLES = 768, 192          # Cycles samples (adaptive); chosen so a hero plate stays < 3 min, a sweep frame < 90 s on the RTX 5050
DENOISE_DEFAULT = True


def disc_reference(cam_ob, cal, n=40000):
    """(analytic SunMask integral [px] of the whole disc, fraction of the disc inside the frame) for camera cam_ob."""
    R = cam_ob.matrix_world.to_3x3()
    s = sun_dir(cal)
    rho = math.radians(SUN_ANGULAR_DIAMETER_DEG) / 2
    rng = np.random.default_rng(1)
    ct = 1 - rng.random(n) * (1 - math.cos(rho))
    st, ph = np.sqrt(1 - ct ** 2), rng.random(n) * 2 * math.pi
    e1 = s.cross(Vector((0, 0, 1))).normalized()
    e2 = s.cross(e1)
    d = np.array(s)[None] * ct[:, None] + (np.array(e1)[None] * np.cos(ph)[:, None] + np.array(e2)[None] * np.sin(ph)[:, None]) * st[:, None]
    cx, cy, cz = (d @ np.array(R.col[i]) for i in range(3))
    front = cz < 0
    x = RES_X / 2 + F_PX * cx / np.where(front, -cz, 1)
    y = RES_Y / 2 - F_PX * cy / np.where(front, -cz, 1)
    inside = front & (x >= 0) & (x < RES_X) & (y >= 0) & (y < RES_Y)
    _, _, cos_off = sun_in_camera(cam_ob, cal)
    area = disc_solid_angle() * F_PX ** 2 / max(cos_off, 1e-6) ** 3 if cos_off > 0 else 0.0
    return area, float(inside.mean())


def plate_record(name, cam_ob, cal, plate_path, secs, samples, denoised, kind, index=None):
    d_cam, sun_px, cos_off = sun_in_camera(cam_ob, cal)
    P = read_plate(plate_path)
    m = P["sun_mask"]
    area, f_in = disc_reference(cam_ob, cal)
    ref = area * f_in
    vis = float(m.sum()) / ref if ref > 1e-6 else None
    E = P["sun_disc"].reshape(-1, 3).sum(0) * cos_off ** 3 / F_PX ** 2 if cos_off > 0 else np.zeros(3)
    Et = np.array(cal["E_sun_rgb"]) * SUN_SCALE * gain()
    c = np.array(cam_ob.matrix_world.translation)
    rec = {
        "name": name, "kind": kind, "index": index, "file": f"{name}.exr", "file_rgba": f"{name}_rgba.exr",
        "d_cam": [round(float(x), 7) for x in d_cam],
        "sun_px": [round(float(sun_px[0]), 3), round(float(sun_px[1]), 3)],
        "sun_px_index": [round(float(sun_px[0]) - 0.5, 3), round(float(sun_px[1]) - 0.5, 3)],
        "sun_angle_from_axis_deg": round(math.degrees(math.acos(min(cos_off, 1.0))), 4),
        "in_frame_fraction": round(f_in, 4),
        "visible_fraction": None if vis is None else round(min(vis, 1.0), 4),
        "occluded": None if vis is None else bool(vis < 0.98),
        "sun_mask_sum_px": round(float(m.sum()), 3), "sun_mask_ref_px": round(float(ref), 3),
        "sun_pass_irradiance_rgb": [round(float(x), 5) for x in E],
        "sun_irradiance_target_rgb": [round(float(x), 5) for x in Et],
        "camera": {"location_m": [round(float(v), 4) for v in c], "heading_az_deg": round(cam_az(cam_ob), 4), "pitch_deg": round(cam_pitch(cam_ob), 4),
                   "focus_m": round(cam_ob.data.dof.focus_distance, 3)},
        "render_seconds": round(secs, 1), "samples": samples, "denoised": denoised,
        "peak_pixel": round(float(P["rgba"][..., :3].max()), 1),
        "sky_median_rgb": [round(float(x), 4) for x in np.median(P["rgba"][:200, :, :3].reshape(-1, 3), 0)],
    }
    return rec, P


def cam_az(ob):
    f = -ob.matrix_world.to_3x3().col[2]
    return math.degrees(math.atan2(f.y, f.x))


def cam_pitch(ob):
    f = -ob.matrix_world.to_3x3().col[2]
    return math.degrees(math.asin(f.z))


def _exr_io():
    import importlib.util
    spec = importlib.util.spec_from_file_location("v3_exr_io", ROOT / "src" / "physical_lens_flare" / "exr_io.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_frames_json():
    p = PLATES / "frames.json"
    return json.loads(p.read_text()) if p.exists() else {"meta": {}, "frames": []}


def write_frames_json(cal, recs):
    fj = load_frames_json()
    byname = {f["name"]: f for f in fj["frames"]}
    for r in recs:
        byname[r["name"]] = r
    order = lambda f: (0 if f["kind"] == "hero" else 1, f.get("index") or 0, f["name"])
    fj["frames"] = sorted(byname.values(), key=order)
    fj["meta"] = {
        "generator": "scripts/build_scene_v3.py", "blender": bpy.app.version_string,
        "resolution_px": [RES_X, RES_Y], "sensor_mm": [SENSOR_W_MM, SENSOR_H_MM], "focal_mm": FOCAL_MM, "f_number": F_NUMBER,
        "f_px": round(F_PX, 4), "iris_blades": IRIS_BLADES, "iris_rotation_deg": IRIS_ROTATION_DEG,
        "exposure_ev": EXPOSURE_EV, "sun_scale": SUN_SCALE, "sun_angular_diameter_deg": SUN_ANGULAR_DIAMETER_DEG,
        "sun_irradiance_rgb_before_scale_and_exposure": cal["E_sun_rgb"],
        "sun_direction_world": cal["sun_dir_cycles"],
        "conventions": {
            "d_cam": "unit vector the sunlight travels along, in the camera frame: +z toward the sensor (an on-axis sun is (0,0,1)), +x right, +y up "
                     "as seen in the picture (= Blender camera-local axes); d_cam = -(unit vector from the camera to the sun)",
            "sun_px": "continuous image coordinates of the sun centre, origin at the top-left CORNER of the top-left pixel, x right, y down; "
                      "pixel (i, j) covers [i, i+1) x [j, j+1); the optical axis is at (960, 540). sun_px_index = sun_px - 0.5 (pixel-centre indexing)",
            "visible_fraction": "sum(SunMask) / analytic sum(SunMask) of the unoccluded in-frame disc (SunMask = camera-ray fraction that sees the solar disc, "
                                "occluders and depth of field included); occluded = visible_fraction < 0.98",
            "planes": "<name>.exr is a Blender multilayer EXR (float32, ZIP): ViewLayer.Combined (RGBA), ViewLayer.Depth.Z, ViewLayer.SunDisc (RGB radiance of "
                      "the solar disc alone, the part of Combined contributed by the world's sun disc), ViewLayer.SunMask.X; <name>_rgba.exr is Combined only, "
                      "uncompressed float32 RGBA readable by physical_lens_flare.exr_io.read_exr",
        },
    }
    PLATES.mkdir(parents=True, exist_ok=True)
    (PLATES / "frames.json").write_text(json.dumps(fj, indent=1))


def render_plates(cal, jobs, samples=None, denoise=None, res_scale=1.0, out_dir=None, write_json=True):
    """jobs: list of (name, camera_name, pose_or_None, kind, index). Renders the open scene."""
    sc = bpy.context.scene
    dn = DENOISE_DEFAULT if denoise is None else denoise
    out_dir = Path(out_dir) if out_dir else PLATES
    out_dir.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    recs = []
    for name, camname, pose, kind, index in jobs:
        n_s = samples or (HERO_SAMPLES if kind == "hero" else SWEEP_SAMPLES)
        configure_cycles(sc, samples=n_s, denoise=dn, res_scale=res_scale)
        cam = bpy.data.objects[camname]
        if pose:
            set_camera_pose(cam, pose["loc"], pose["az"], pose["pitch"])
            cam.data.dof.focus_distance = pose["focus"]
        sc.camera = cam
        path = out_dir / f"{name}.exr"
        secs = render_still(sc, path)
        if res_scale != 1.0:
            log(f"{name}: test render {secs:.1f} s at x{res_scale}")
            P = read_plate(path)
            write_preview(P["rgba"][..., :3], PREVIEWS / f"{name}_test_agx.jpg")
            continue
        rec, P = plate_record(name, cam, cal, path, secs, n_s, dn, kind, index)
        _exr_io().write_exr(out_dir / f"{name}_rgba.exr", P["rgba"])
        write_preview(P["rgba"][..., :3], PREVIEWS / f"{name}_agx.jpg")
        recs.append(rec)
        log(f"{name}: {secs:.1f} s, {n_s} spp, denoise={dn}, sun visible {rec['visible_fraction']}, d_cam {rec['d_cam']}, sun_px {rec['sun_px']}")
        if write_json:
            write_frames_json(cal, [rec])
    return recs


# ----------------------------------------------------------------------------------------------------------
# CLI / launcher
# ----------------------------------------------------------------------------------------------------------
def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["assets", "hdri", "build", "render", "previews"], help="run one stage only")
    p.add_argument("--hero-only", action="store_true", help="render hero_A and hero_B only (no sweep)")
    p.add_argument("--frames", metavar="A:B", help="render sweep frames [A, B) of 0..47")
    p.add_argument("--rebuild-hdri", action="store_true")
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--res-scale", type=float, default=1.0, help="test renders at a fraction of 1920x1080")
    p.add_argument("--denoise", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--only", nargs="*", help="render only these plate names (hero_A hero_B)")
    return p.parse_args(argv)


def render_stage(cal, a, reopen):
    """Open the saved .blend (unless it is the scene just built) and render the requested plates."""
    if reopen:
        bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    set_frame(cal)
    want_all = not a.hero_only and not a.frames
    jobs = []
    if a.hero_only or want_all or a.only:
        jobs += [(n, n, None, "hero", None) for n in ("hero_A", "hero_B")]
    if a.frames or want_all:
        lo, hi = (int(x) for x in a.frames.split(":")) if a.frames else (0, 48)
        jobs += [(f"sweep_{i:02d}", "sweep", sweep_camera(cal, i), "sweep", i) for i in range(lo, hi)]
    if a.only:
        jobs = [j for j in jobs if j[0] in a.only]
    dn = {"auto": None, "on": True, "off": False}[a.denoise]
    return render_plates(cal, jobs, samples=a.samples, denoise=dn, res_scale=a.res_scale)


def previews_stage():
    """AgX previews (JPEG) of every plate listed in frames.json; the plates themselves stay scene-linear."""
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    for f in load_frames_json()["frames"]:
        p = PLATES / f["file"]
        if p.exists():
            write_preview(read_plate(p)["rgba"][..., :3], PREVIEWS / f"{f['name']}_agx.jpg")
            log("preview", f["name"])


def main(argv):
    a = parse_args(argv)
    stages = [a.stage] if a.stage else ["assets", "hdri", "build", "render", "previews"]
    t0 = time.time()
    if "assets" in stages:
        ensure_assets()
    if "hdri" in stages:
        prepare_hdri(a.rebuild_hdri)
    cal = load_cal() if any(s in stages for s in ("build", "render")) else None
    if "build" in stages:
        build_scene(cal, save=True)
    if "render" in stages:
        render_stage(cal, a, reopen="build" not in stages)
    if "previews" in stages:
        previews_stage()
    log("done", stages, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    if not IN_BLENDER:
        exe = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
        sys.exit(subprocess.call([exe, "-b", "--factory-startup", "-P", str(Path(__file__).resolve()), "--", *sys.argv[1:]]))
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
