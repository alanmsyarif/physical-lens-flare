#!/usr/bin/env python
"""Measure lens-flare statistics on real (display-referred sRGB) photographs.

Run from the repo root, e.g.
    python -I research/tools/measure_flare_stats.py \
        --photos research/reference_photos --sources research/reference_photos/sources.json \
        --out research/reference_photos

Per photo (sRGB assumed, linearised with the sRGB EOTF; camera tone curve is NOT undone):
  * source (sun / strong point light) position + clipped-core radius      (auto, optional hint in sources.json)
  * starburst: dominant angular harmonic of rings around the source (Lomb-Scargle, handles frame cropping),
    spike count, angular spacing, spike length / frame diagonal, radial fall-off exponent
  * ghosts: multi-scale LoG blobs in an axis corridor (source -> frame centre -> beyond), their
    position t along the axis (t=1 source, t=0 frame centre, t<0 far side, units of source distance),
    size (fraction of frame diagonal, degrees), hue / saturation of the *added* light, brightness vs local background
  * veiling: dark-percentile luminance in radial bins around the source (near vs far black level)
  * halo: colour and radial extent of the glow just outside the clipped core
Outputs OUT/stats.json and annotated OUT/contact_sheet_NN.png.  Image bytes are treated as DATA only.

sources.json keys read per photo: file, focal_length_mm, f_number, camera, lens, short, plus optional curation:
  source_xy_hint [fx, fy]   start the source search there      source_xy_exact [fx, fy]  force the star centre (extended source)
  ghosts_manual [[fx, fy, r_frac_diag], ...] hand-picked ghosts (snapped to local contrast max, photometry stays automatic)
  ghosts_manual "skip"      no unambiguous ghost: no ghost numbers      ghosts_usable false   keep out of the ghost summary
  framing native|minor_crop|cropped|source_at_edge   only native and minor_crop feed the ghost-t summary
Self-check: spike counts match known blade counts (Nikkor Z 50/1.4 9 -> 18, Loxia 2/35 10 -> 10, Sigma 24-70 11 -> 22,
Nikon 28-300 9 -> 18), see REALISM_TARGETS.md section 1 row 1.
"""
import argparse, json, math, os, sys, glob
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy import signal

sys.stdout.reconfigure(encoding="utf-8")
W_MAX = 1600            # analysis width cap (px)
LOG_EPS = 0.01          # log(Y + eps) for contrast measures
SPIKE_SNR = 5.0         # whitened periodogram peak needed to call a starburst 'clear'


# ----------------------------------------------------------------------------- basics
def srgb_to_lin(a):
    a = np.asarray(a, np.float32)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lin_to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def hsv_of(rgb):
    """hue (deg), saturation, value of a linear-RGB triple (negatives clipped)."""
    c = np.clip(np.asarray(rgb, float), 0, None)
    mx, mn = c.max(), c.min()
    if mx <= 0:
        return 0.0, 0.0, 0.0
    d = mx - mn
    if d == 0:
        h = 0.0
    elif mx == c[0]:
        h = (60 * ((c[1] - c[2]) / d)) % 360
    elif mx == c[1]:
        h = 60 * ((c[2] - c[0]) / d + 2)
    else:
        h = 60 * ((c[0] - c[1]) / d + 4)
    return float(h), float(d / mx), float(mx)


def hue_name(h, s):
    if s < 0.12:
        return "neutral"
    names = [(15, "red"), (45, "orange"), (70, "yellow"), (160, "green"), (200, "cyan"), (255, "blue"),
             (290, "violet"), (335, "magenta"), (361, "red")]
    for lim, n in names:
        if h < lim:
            return n
    return "red"


def load_photo(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    full_w, full_h = im.size
    if full_w > W_MAX:
        im = im.resize((W_MAX, round(full_h * W_MAX / full_w)), Image.LANCZOS)
    s = np.asarray(im, np.float32) / 255.0
    lin = srgb_to_lin(s)
    return im, s, lin, (full_w, full_h)


# ----------------------------------------------------------------------------- source
def find_source(Y, V, hint=None):
    H, W = Y.shape
    diag = math.hypot(W, H)
    sat = V >= 0.985
    lab, n = ndi.label(sat, structure=np.ones((3, 3)))
    G = ndi.gaussian_filter(Y, 0.03 * diag)
    comps = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == i
        a = int(m.sum())
        if a < 4:
            continue
        ys, xs = np.nonzero(m)
        cy, cx = ys.mean() + sl[0].start, xs.mean() + sl[1].start
        bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        comps.append(dict(i=i, area=a, cx=cx, cy=cy, fill=a / (bw * bh), asp=max(bw, bh) / max(1, min(bw, bh)),
                          glow=float(G[int(round(cy)), int(round(cx))])))
    if hint is not None:
        hx, hy = hint[0] * W, hint[1] * H
        if comps:
            c = min(comps, key=lambda c: math.hypot(c["cx"] - hx, c["cy"] - hy))
            if math.hypot(c["cx"] - hx, c["cy"] - hy) < 0.06 * diag:
                return c["cx"], c["cy"], math.sqrt(c["area"] / math.pi), "hint+blob"
        # hint without a clipped blob: use brightest blurred spot near hint
        yy, xx = np.mgrid[0:H, 0:W]
        near = (np.hypot(xx - hx, yy - hy) < 0.05 * diag)
        Gs = ndi.gaussian_filter(Y, 0.004 * diag)
        k = np.where(near, Gs, -1)
        iy, ix = np.unravel_index(int(np.argmax(k)), k.shape)
        return float(ix), float(iy), 2.0, "hint"
    good = [c for c in comps if c["area"] < 0.02 * W * H and c["fill"] > 0.35 and c["asp"] < 3.0]
    if good:
        c = max(good, key=lambda c: c["glow"] * math.sqrt(c["area"]))
        return c["cx"], c["cy"], math.sqrt(c["area"] / math.pi), "auto-blob"
    Gs = ndi.gaussian_filter(Y, 0.004 * diag)
    iy, ix = np.unravel_index(int(np.argmax(Gs)), Gs.shape)
    return float(ix), float(iy), 2.0, "auto-peak"


def refine_core(V, cx, cy, r0):
    """centroid + equivalent radius of the clipped core connected to (cx,cy)."""
    H, W = V.shape
    sat = V >= 0.985
    lab, _ = ndi.label(sat, structure=np.ones((3, 3)))
    l = lab[int(round(min(max(cy, 0), H - 1))), int(round(min(max(cx, 0), W - 1)))]
    if l == 0:
        return cx, cy, max(r0, 2.0), 0
    m = lab == l
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean()), float(math.sqrt(m.sum() / math.pi)), int(m.sum())


# ----------------------------------------------------------------------------- polar helpers
def polar_maps(shape, cx, cy):
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    return np.hypot(dx, dy), np.arctan2(dy, dx)


def ring(img, cx, cy, r, n=1440):
    H, W = img.shape
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs, ys = cx + r * np.cos(th), cy + r * np.sin(th)
    ok = (xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1)
    v = ndi.map_coordinates(img, [ys, xs], order=1, mode="nearest")
    return th, v, ok


# ----------------------------------------------------------------------------- starburst
def analyse_spikes(Y, V, cx, cy, r_core):
    H, W = Y.shape
    diag = math.hypot(W, H)
    Z = np.log(Y + LOG_EPS)
    r_lo = max(3.0 * r_core, 0.02 * diag)
    r_hi = 0.30 * diag
    radii = np.geomspace(r_lo, r_hi, 10)
    ms = np.arange(3, 60.01, 0.5)
    pgs, used = [], []
    prof_acc, cnt = np.zeros(1440), np.zeros(1440)
    for r in radii:
        th, v, ok = ring(Z, cx, cy, r)
        if ok.mean() < 0.7:
            continue
        # remove slow angular trend (scene gradient) with a circular running mean of ~ 40 deg
        k = 160
        vv = np.where(ok, v, np.nan)
        pad = np.concatenate([vv[-k:], vv, vv[:k]])
        tr = np.array([np.nanmean(pad[i:i + 2 * k + 1]) for i in range(len(vv))])
        y = vv - tr
        y = np.where(np.isfinite(y), y, 0.0)
        sd = y[ok].std()
        if sd < 1e-4:
            continue
        pg = signal.lombscargle(th[ok], y[ok] - y[ok].mean(), ms, normalize=True)
        pgs.append(pg)
        used.append(float(r))
        prof_acc[ok] += y[ok] / sd
        cnt[ok] += 1
    out = dict(n_rings=len(used))
    if not pgs:
        out.update(spike_count=None, note="no valid rings (source too close to frame edge)")
        return out
    P = np.mean(pgs, axis=0)
    # whiten: scene content has a red angular spectrum; divide by a running median over +-5 harmonics
    rm = ndi.median_filter(P, size=21, mode="nearest")
    Pw = P / np.maximum(rm, 1e-12)
    band = (ms >= 6) & (ms <= 40)
    ib = int(np.argmax(np.where(band, Pw, -1)))
    snr = float(Pw[ib])
    m_star = float(ms[ib])
    # thin spikes make a harmonic comb (N,2N,3N..) whose tallest tooth need not be the fundamental (Beilstein: 30 vs 10).
    # Fundamental = lowest sizeable peak f whose 2f is also a sizeable peak; else keep the tallest peak.
    pk0, _ = signal.find_peaks(np.where(ms >= 6, Pw, 0), distance=4)
    top_peak = m_star
    for i in (sorted(pk0, key=lambda i: ms[i]) if snr >= SPIKE_SNR else []):
        f = float(ms[i])
        if f > 40 or Pw[i] < 0.3 * snr:
            continue
        j = int(np.argmin(np.abs(ms - 2 * f)))
        if abs(ms[j] - 2 * f) < 0.6 and Pw[max(j - 1, 0):j + 2].max() >= 0.2 * snr:
            m_star = f
            break
    # (sub-harmonic power at N/2 only signals alternating spike strength; the top peak is the spike count)
    sub = None
    if m_star / 2 >= 6 and abs(m_star / 2 - round(m_star / 2)) < 1e-6:
        sub = round(float(Pw[int(np.argmin(np.abs(ms - m_star / 2)))]), 2)
    pk, _ = signal.find_peaks(np.where(band, Pw, 0), distance=4)
    top = sorted(pk, key=lambda i: -Pw[i])[:4]
    out.update(rings_used_px=[round(u, 1) for u in used], harmonic=m_star, tallest_peak_harmonic=top_peak, harmonic_peak_over_median=round(snr, 2), half_harmonic_power=sub,
               harmonic_top=[(float(ms[i]), round(float(Pw[i]), 2)) for i in top])
    # spike angles: fold the averaged profile at the dominant harmonic
    prof = np.where(cnt > 0, prof_acc / np.maximum(cnt, 1), 0)
    m_int = int(round(m_star))
    ang_spacing, ang_list = None, []
    if snr >= SPIKE_SNR and m_int >= 6:
        ps = ndi.gaussian_filter1d(prof, 4, mode="wrap")
        mind = int(0.55 * 1440 / m_int)
        pks, props = signal.find_peaks(np.concatenate([ps, ps[:mind]]), distance=mind, prominence=0.25)
        pks = np.unique(pks % 1440)
        ang_list = np.degrees(th[pks]).tolist()
        if len(pks) >= 3:
            a = np.sort(np.degrees(th[pks]))
            d = np.diff(np.concatenate([a, [a[0] + 360]]))
            ang_spacing = dict(median_deg=float(np.median(d)), std_deg=float(d.std()), n_found=int(len(pks)))
    out["spike_angles_deg"] = [round(a, 1) for a in ang_list]
    out["spacing"] = ang_spacing
    out["spike_count_est"] = m_int if snr >= SPIKE_SNR else None
    out["spike_clear"] = bool(snr >= SPIKE_SNR)
    # --- spike length / falloff using the detected angles
    lens, hit, slopes = [], 0, []
    if ang_list and out["spike_clear"]:
        half = math.pi / max(m_int, 1)
        rs = np.linspace(2.0 * r_core, 0.9 * diag, 200)
        for a in np.radians(ang_list):
            def prof_at(angle):
                xs, ys = cx + rs * math.cos(angle), cy + rs * math.sin(angle)
                ok = (xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1)
                return ndi.map_coordinates(V, [ys, xs], order=1, mode="nearest"), ok
            ps, ok_s = prof_at(a)
            pl, ok_l = prof_at(a - half)
            pr, ok_r = prof_at(a + half)
            exc = ps - 0.5 * (pl + pr)
            exc = ndi.uniform_filter1d(exc, 5)
            below = exc < 0.02
            ok_all = ok_s & ok_l & ok_r
            end = None
            for i in range(len(rs) - 3):
                if below[i:i + 3].all():
                    end = i
                    break
            if end is None:
                end = int(np.nonzero(ok_all)[0].max()) if ok_all.any() else 0
                if ok_all.any() and not ok_all.all():
                    hit += 1
                elif ok_all.all():
                    hit += 1
            lens.append(float(rs[end] / diag))
            sel = (np.arange(len(rs)) < end) & (exc > 0.005)
            if sel.sum() >= 8:
                slopes.append(float(np.polyfit(np.log(rs[sel]), np.log(exc[sel]), 1)[0]))
    out["spike_length_over_diag"] = None if not lens else dict(
        median=round(float(np.median(lens)), 4), max=round(float(np.max(lens)), 4), min=round(float(np.min(lens)), 4),
        n=len(lens), n_reaching_frame_edge=hit)
    out["spike_excess_slope_logV_vs_logr"] = None if not slopes else round(float(np.median(slopes)), 2)
    return out


# ----------------------------------------------------------------------------- ghosts
def _kernels(r):
    R = int(math.ceil(2.1 * r)) + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    d = np.hypot(xx, yy)
    k_disc = (d <= r).astype(np.float32)
    k_rim = ((d >= 0.8 * r) & (d <= 1.15 * r)).astype(np.float32)
    k_ann = ((d >= 1.4 * r) & (d <= 2.0 * r)).astype(np.float32)
    return k_disc, k_rim, k_ann


def _nconv(Zm, M, k):
    num = signal.fftconvolve(Zm, k, mode="same")
    den = signal.fftconvolve(M, k, mode="same")
    return num / np.maximum(den, 1e-6), den / k.sum()


def ghost_candidates(Ys, sx, sy, sr, z_thr=3.0, dz_thr=0.05):
    """Axis-significance ghost proposals.  A candidate is a disc (or ring) of radius r centred ON the
    source->frame-centre axis whose log-luminance excess over its annulus is a z_thr-sigma outlier relative
    to the same measurement made on lines parallel to the axis (scene texture / gradients = the null)."""
    hs, ws = Ys.shape
    diag = math.hypot(ws, hs)
    Z = np.log(Ys + LOG_EPS).astype(np.float32)
    M = np.ones_like(Z)
    C = np.array([ws / 2.0, hs / 2.0]); S = np.array([sx, sy])
    axis = S - C; dist_s = float(np.linalg.norm(axis))
    u = axis / dist_s; nrm = np.array([-u[1], u[0]])
    ts = np.arange(-1.7, 1.25, 0.004)
    cand = []
    for r in np.geomspace(0.005 * diag, 0.16 * diag, 14):
        kd, kr, ka = _kernels(r)
        mean_a, cov_a = _nconv(Z, M, ka)
        mean_d, cov_d = _nconv(Z, M, kd)
        mean_r, cov_r = _nconv(Z, M, kr)
        resp = np.maximum(mean_d, mean_r) - mean_a
        cov = np.minimum(cov_d, cov_a)
        def sample(off):
            P = C[None, :] + ts[:, None] * axis[None, :] + off * nrm[None, :]
            ok = (P[:, 0] >= 0) & (P[:, 0] <= ws - 1) & (P[:, 1] >= 0) & (P[:, 1] <= hs - 1)
            Pc = np.clip(P, [0, 0], [ws - 1, hs - 1])
            v = ndi.map_coordinates(resp, [Pc[:, 1], Pc[:, 0]], order=1)
            c = ndi.map_coordinates(cov, [Pc[:, 1], Pc[:, 0]], order=1)
            return np.where(ok & (c > 0.8), v, np.nan)
        ax_v = np.nanmax(np.stack([sample(o) for o in (-0.25 * r, 0.0, 0.25 * r)]), axis=0)
        offs = [o * r for o in (-6.0, -4.2, -3.0, -2.2, 2.2, 3.0, 4.2, 6.0)]
        ctl = np.stack([sample(o) for o in offs])
        with np.errstate(all="ignore"):
            med = np.nanmedian(ctl, axis=0)
            mad = np.nanmedian(np.abs(ctl - med), axis=0)
            nval = np.isfinite(ctl).sum(0)
        sd = np.maximum(1.4826 * mad, 0.03)
        z = (ax_v - med) / sd
        good = np.isfinite(z) & (nval >= 4) & (z > z_thr) & ((ax_v - med) > dz_thr)
        # local maxima along t
        for i in np.nonzero(good)[0]:
            lo, hi = max(0, i - 6), min(len(ts), i + 7)
            if np.nanmax(np.where(good[lo:hi], (ax_v - med)[lo:hi], -9)) > (ax_v - med)[i] + 1e-9:
                continue
            p = C + ts[i] * axis
            if np.linalg.norm(p - S) < 1.2 * r + 1.8 * sr + 3:
                continue
            cand.append(dict(x=float(p[0]), y=float(p[1]), r=float(r), t=float(ts[i]), z=float(z[i]),
                             dz=float((ax_v - med)[i])))
    # non-maximum suppression across scales / positions: strongest first
    cand.sort(key=lambda c: -(c["dz"] * min(c["z"], 8.0)))
    kept = []
    for c in cand:
        if any(math.hypot(c["x"] - k["x"], c["y"] - k["y"]) < 0.9 * max(c["r"], k["r"]) for k in kept):
            continue
        kept.append(c)
    return kept, dict(u=u, nrm=nrm, dist=dist_s, diag=diag)


def ghost_photometry(lins, x, y, r, sx, sy, sr, others):
    hs, ws = lins.shape[:2]
    yy, xx = np.mgrid[0:hs, 0:ws].astype(np.float32)
    rr = np.hypot(xx - x, yy - y)
    disc = rr <= 0.7 * r
    ann = (rr >= 1.5 * r) & (rr <= 2.3 * r) & (np.hypot(xx - sx, yy - sy) > 2.5 * sr)
    for o in others:
        ann &= np.hypot(xx - o[0], yy - o[1]) > 1.2 * o[2]
    if disc.sum() < 5 or ann.sum() < 20:
        return None
    inside = lins[disc].mean(0)
    bg = np.median(lins[ann], 0)
    return inside, bg


def analyse_ghosts(lin, Y, cx, cy, r_core, manual=None, max_keep=14):
    """Ghost detection in the source->centre axis corridor; works at <=800 px width.
    manual: optional list of [x_frac, y_frac, r_frac_of_diag] replacing auto proposals (human-curated)."""
    H, W = Y.shape
    f = min(1.0, 800.0 / W)
    if f < 1.0:
        Ys = ndi.zoom(Y, f, order=1)
        lins = np.stack([ndi.zoom(lin[..., c], f, order=1) for c in range(3)], -1)
    else:
        Ys, lins = Y, lin
    hs, ws = Ys.shape
    sx, sy, sr = cx * f, cy * f, r_core * f
    diag = math.hypot(ws, hs)
    C = np.array([ws / 2.0, hs / 2.0]); S = np.array([sx, sy])
    dist_s = float(np.linalg.norm(S - C))
    res = dict(source_to_centre_frac_diag=round(dist_s / diag, 4))
    if dist_s < 0.04 * diag:
        res.update(axis_valid=False, ghosts=[], note="source within 4% of frame centre: axis undefined")
        return res
    u = (S - C) / dist_s; nrm = np.array([-u[1], u[0]])
    if manual == "skip":
        res.update(axis_valid=False, ghosts=[], ghost_source="skipped",
                   note="curated: no unambiguous lens ghost visible (scene texture / crop makes axis analysis unreliable)")
        return res
    if manual:
        props = []
        for mx, my, mr in manual:
            x, y, r = mx * ws, my * hs, mr * diag
            # eyeballed positions are +-10 px off: snap within +-2 r to the max inside/annulus contrast
            best = (-1.0, x, y)
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    px, py = x + dx * r / 1.5, y + dy * r / 1.5
                    ph = ghost_photometry(lins, px, py, r, sx, sy, sr, [])
                    if ph is not None:
                        q = float(luma(ph[0])) / max(float(luma(ph[1])), 1e-4)
                        if q > best[0]:
                            best = (q, px, py)
            x, y = best[1], best[2]
            if any(math.hypot(x - q["x"], y - q["y"]) < max(r, q["r"]) for q in props):
                continue   # two hand-picked entries snapped onto the same ghost
            props.append(dict(x=x, y=y, r=r, t=float(np.dot(np.array([x, y]) - C, u) / dist_s), z=None, dz=None))
        res["ghost_source"] = "manual (human-curated positions snapped to local max contrast, automatic photometry)"
    else:
        props, _ = ghost_candidates(Ys, sx, sy, sr)
        res["ghost_source"] = "auto (axis-significance matched-disc proposals)"
    props.sort(key=lambda p: -(p["dz"] or 0) if p["dz"] is not None else 0)
    props = props[:max_keep] if not manual else props
    res["n_proposals"] = len(props)
    out = []
    for i, p in enumerate(props):
        ph = ghost_photometry(lins, p["x"], p["y"], p["r"], sx, sy, sr,
                              [(q["x"], q["y"], q["r"]) for q in props if q is not p])
        if ph is None:
            continue
        inside, bg = ph
        yi, yb = float(luma(inside)), float(luma(bg))
        ratio = yi / max(yb, 1e-4)
        add = inside - bg
        h, s_, v = hsv_of(add)
        perp = float(np.dot(np.array([p["x"], p["y"]]) - C, nrm))
        tier = "strong" if ratio >= 1.30 else ("moderate" if ratio >= 1.10 else "faint")
        out.append(dict(
            id=i, t_along_axis=round(p["t"], 3), perp_offset_frac_diag=round(perp / diag, 4),
            radius_frac_diag=round(p["r"] / diag, 4), local_contrast_ratio=round(ratio, 3),
            lift_stops=round(math.log2(max(ratio, 1e-3)), 3), added_luminance_lin=round(yi - yb, 4),
            hue_deg=round(h, 1), saturation=round(s_, 3), hue_name=hue_name(h, s_), tier=tier,
            centre_xy_frac=[round(p["x"] / ws, 4), round(p["y"] / hs, 4)],
            added_rgb_lin=[round(float(c), 4) for c in add], bg_luminance_lin=round(yb, 4),
            axis_z=None if p["z"] is None else round(p["z"], 1)))
    out.sort(key=lambda g: -g["t_along_axis"])
    res.update(axis_valid=True, ghosts=out, axis_unit=[float(u[0]), float(u[1])],
               n_strong=sum(g["tier"] == "strong" for g in out), n_moderate=sum(g["tier"] == "moderate" for g in out),
               n_faint=sum(g["tier"] == "faint" for g in out), n_visible=sum(g["tier"] != "faint" for g in out))
    return res


# ----------------------------------------------------------------------------- veiling + halo
def analyse_veil_halo(lin, Y, V, cx, cy, r_core):
    H, W = Y.shape
    diag = math.hypot(W, H)
    R, A = polar_maps((H, W), cx, cy)
    edges = np.array([0.03, 0.06, 0.10, 0.15, 0.22, 0.32, 0.45, 0.65, 1.2]) * diag
    bins = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (R >= a) & (R < b)
        if m.sum() < 200:
            continue
        y = Y[m]
        bins.append(dict(r_in=round(float(a / diag), 3), r_out=round(float(b / diag), 3), n=int(m.sum()),
                         p1=round(float(np.percentile(y, 1)), 5), p5=round(float(np.percentile(y, 5)), 5),
                         p50=round(float(np.median(y)), 5), p5_srgb8=int(round(255 * float(lin_to_srgb(np.percentile(y, 5)))))))
    far = [b for b in bins if b["r_in"] >= 0.32]
    near = [b for b in bins if b["r_out"] <= 0.15]
    dark = float(np.percentile(Y, 1))
    out = dict(radial_bins=bins, global_p1_lin=round(dark, 5), global_p01_lin=round(float(np.percentile(Y, 0.1)), 5),
               frac_pixels_black_le_2_of_255=round(float((V <= 2 / 255.0).mean()), 4))
    if far and near:
        f5 = float(np.median([b["p5"] for b in far]))
        n5 = float(np.median([b["p5"] for b in near]))
        out.update(near_p5_lin=round(n5, 5), far_p5_lin=round(f5, 5), near_minus_far_p5_lin=round(n5 - f5, 5),
                   near_over_far_p5=round(n5 / max(f5, 1e-5), 2))
    # --- halo: median-over-angle luminance & colour just outside the core
    m = (R >= 1.3 * r_core) & (R <= 3.0 * r_core + 3)
    if m.sum() > 20:
        rgb = np.median(lin[m], 0)
        h, s, v = hsv_of(rgb)
        out["halo_inner"] = dict(rgb_lin=[round(float(c), 4) for c in rgb], hue_deg=round(h, 1), saturation=round(s, 3),
                                 hue_name=hue_name(h, s), luminance_lin=round(float(luma(rgb)), 4),
                                 r_lo_px=round(float(1.3 * r_core), 1), r_hi_px=round(float(3.0 * r_core + 3), 1))
    m2 = (R >= 0.04 * diag) & (R <= 0.10 * diag)
    if m2.sum() > 200:
        rgb = np.median(lin[m2], 0)
        h, s, v = hsv_of(rgb)
        out["halo_mid_4_10pct_diag"] = dict(rgb_lin=[round(float(c), 4) for c in rgb], hue_deg=round(h, 1),
                                            saturation=round(s, 3), hue_name=hue_name(h, s),
                                            luminance_lin=round(float(luma(rgb)), 4))
    # radial luminance profile (median over angles), r50 / r10 of the glow above far background
    rb = np.geomspace(max(1.5 * r_core, 2), 0.7 * diag, 28)
    med = []
    for a, b in zip(rb[:-1], rb[1:]):
        mm = (R >= a) & (R < b)
        med.append(float(np.median(Y[mm])) if mm.sum() > 50 else np.nan)
    med = np.array(med)
    rc = np.sqrt(rb[:-1] * rb[1:])
    if np.isfinite(med[0]) and np.isfinite(med[-3:]).any():
        bgv = np.nanmedian(med[-4:])
        ex = np.clip(med - bgv, 0, None)
        if ex[0] > 0:
            def rfrac(fr):
                j = np.nonzero(ex < fr * ex[0])[0]
                return float(rc[j[0]] / diag) if len(j) else None
            out["halo_radius_frac_diag"] = dict(r50=rfrac(0.5), r10=rfrac(0.1), r01=rfrac(0.01))
            out["halo_profile"] = [[round(float(r / diag), 4), round(float(v), 4)] for r, v in zip(rc, med) if np.isfinite(v)]
    return out


# ----------------------------------------------------------------------------- annotate
def font(sz):
    for p in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def annotate(im, st, label, box=(640, 440), grid=False, ids=False):
    W0, H0 = im.size
    sc = min(box[0] / W0, box[1] / H0)
    Wn, Hn = max(1, round(W0 * sc)), max(1, round(H0 * sc))
    ov = im.resize((Wn, Hn), Image.LANCZOS).convert("RGB")
    d = ImageDraw.Draw(ov)
    ax = st["analysis_size"]
    kx, ky = Wn / ax[0], Hn / ax[1]
    s = st["source"]
    sx, sy = s["x_px"] * kx, s["y_px"] * ky
    diag = math.hypot(Wn, Hn)
    if grid:
        for q in range(1, 10):
            d.line([q * Wn / 10, 0, q * Wn / 10, Hn], fill=(90, 90, 90), width=1)
            d.line([0, q * Hn / 10, Wn, q * Hn / 10], fill=(90, 90, 90), width=1)
            d.text((q * Wn / 10 + 2, Hn - 11), f"{q/10:.1f}", fill=(200, 200, 200), font=font(9))
            d.text((2, q * Hn / 10 + 1), f"{q/10:.1f}", fill=(200, 200, 200), font=font(9))
    d.line([sx - 9, sy, sx + 9, sy], fill=(0, 255, 0), width=1)
    d.line([sx, sy - 9, sx, sy + 9], fill=(0, 255, 0), width=1)
    d.ellipse([Wn / 2 - 3, Hn / 2 - 3, Wn / 2 + 3, Hn / 2 + 3], outline=(0, 200, 255))
    g = st.get("ghosts", {})
    if g.get("axis_valid"):
        u = g["axis_unit"]
        # axis in image-pixel space is isotropic: draw from far side to source side
        p0 = (Wn / 2 - u[0] * diag, Hn / 2 - u[1] * diag)
        p1 = (Wn / 2 + u[0] * diag, Hn / 2 + u[1] * diag)
        d.line([p0, p1], fill=(0, 200, 255), width=1)
        for gh in g["ghosts"]:
            cxg, cyg = gh["centre_xy_frac"][0] * Wn, gh["centre_xy_frac"][1] * Hn
            r = gh["radius_frac_diag"] * diag
            col = {"strong": (255, 60, 60), "moderate": (255, 200, 0), "faint": (160, 160, 160)}[gh["tier"]]
            d.ellipse([cxg - r, cyg - r, cxg + r, cyg + r], outline=col)
            d.text((cxg + r + 2, cyg - 5), f"#{gh['id']} t={gh['t_along_axis']:.2f}" if ids else f"{gh['t_along_axis']:.2f}",
                   fill=col, font=font(10))
    sp = st.get("starburst", {})
    if sp.get("spike_clear") and sp.get("spike_angles_deg"):
        L = (sp.get("spike_length_over_diag") or {}).get("median", 0.1) * diag
        for a_ in sp["spike_angles_deg"]:
            ar = math.radians(a_)
            d.line([sx, sy, sx + L * math.cos(ar), sy + L * math.sin(ar)], fill=(255, 0, 255), width=1)
    d.rectangle([0, 0, Wn, 26], fill=(0, 0, 0))
    d.text((3, 2), label[:90], fill=(255, 255, 0), font=font(11))
    sc_txt = f"spikes~{sp.get('spike_count_est')} (snr {sp.get('harmonic_peak_over_median')})  ghosts vis={g.get('n_visible')} faint={g.get('n_faint')}"
    d.text((3, 14), sc_txt, fill=(180, 255, 180), font=font(11))
    tile = Image.new("RGB", box, (12, 12, 12))
    tile.paste(ov, ((box[0] - Wn) // 2, 0))
    return tile


# ----------------------------------------------------------------------------- main
CROP = {  # sensor crop factor by camera-model substring (used when EXIF has no 35 mm equivalent)
    "5D": 1.0, "6D": 1.0, "1D X": 1.0, "D750": 1.0, "D810": 1.0, "D800": 1.0, "D850": 1.0, "D4": 1.0, "D5": 1.0,
    "D3X": 1.0, "D3": 1.0, "Z 8": 1.0, "Z8": 1.0, "ILCE-7": 1.0, "SL2": 1.0, "ILCE-6": 1.5, "NEX": 1.5, "X-T": 1.5,
    "D7": 1.5, "D5100": 1.5, "D5200": 1.5, "D5300": 1.5, "D3100": 1.5, "D3200": 1.5, "D3300": 1.5, "D3400": 1.5,
    "D80": 1.5, "D90": 1.5, "D300": 1.5, "D40": 1.5, "D60": 1.5, "D70": 1.5, "D200": 1.5, "EOS 60D": 1.6, "EOS 80D": 1.6,
    "1100D": 1.6, "550D": 1.6, "600D": 1.6, "650D": 1.6, "450D": 1.6, "400D": 1.6, "30D": 1.6, "40D": 1.6, "T3": 1.6,
    "REBEL": 1.6, "NX200": 1.5, "K-50": 1.5, "K-m": 1.5, "E-M": 2.0, "GH5": 2.0, "E-5": 2.0, "A580": 1.5,
}


def crop_factor(src):
    f, f35 = src.get("focal_length_mm"), src.get("focal_length_35mm_eq")
    if f and f35:
        return f35 / f
    model = (src.get("camera") or "")
    for k in sorted(CROP, key=len, reverse=True):
        if k in model:
            return CROP[k]
    return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="substring filter on file name")
    ap.add_argument("--per-sheet", type=int, default=9)
    ap.add_argument("--review", default=None, help="dir for large annotated review images (grid + ghost ids)")
    a = ap.parse_args()
    srcs = json.load(open(a.sources, encoding="utf-8"))
    results = []
    tiles = []
    for src in srcs:
        fn = src["file"]
        if a.only and a.only not in fn:
            continue
        path = os.path.join(a.photos, fn)
        if not os.path.exists(path):
            print("missing", fn)
            continue
        im, s, lin, fullsz = load_photo(path)
        H, W = lin.shape[:2]
        Y = luma(lin).astype(np.float32)
        V = luma(s).astype(np.float32)
        diag = math.hypot(W, H)
        cx, cy, r0, how = find_source(Y, V, src.get("source_xy_hint"))
        cx, cy, r_core, area = refine_core(V, cx, cy, r0)
        if src.get("source_xy_exact"):   # extended source (sun in a slit): star centre set by hand
            cx, cy, how = src["source_xy_exact"][0] * W, src["source_xy_exact"][1] * H, "manual-centre"
        cf = crop_factor(src)
        f = src.get("focal_length_mm") or 50.0
        fov_diag = math.degrees(2 * math.atan(43.27 / cf / (2 * f)))
        st = dict(file=fn, analysis_size=[W, H], file_size=list(fullsz), crop_factor=round(cf, 2),
                  diag_fov_deg=round(fov_diag, 1),
                  source=dict(x_px=round(cx, 1), y_px=round(cy, 1), x_frac=round(cx / W, 4), y_frac=round(cy / H, 4),
                              core_radius_px=round(r_core, 1), core_radius_frac_diag=round(r_core / diag, 4),
                              core_area_px=area, method=how,
                              in_frame=bool(0 <= cx < W and 0 <= cy < H),
                              dist_to_centre_frac_diag=round(math.hypot(cx - W / 2, cy - H / 2) / diag, 4),
                              field_angle_deg=round(math.hypot(cx - W / 2, cy - H / 2) / diag * fov_diag, 2)),
                  exposure=dict(f_number=src.get("f_number"), focal_length_mm=src.get("focal_length_mm"),
                                exposure_time=src.get("exposure_time"), iso=src.get("iso"),
                                camera=src.get("camera"), lens=src.get("lens")))
        st["framing"] = src.get("framing")
        st["ghosts_usable"] = src.get("ghosts_usable", True)
        st["note"] = src.get("note")
        st["starburst"] = analyse_spikes(Y, V, cx, cy, r_core)
        st["ghosts"] = analyse_ghosts(lin, Y, cx, cy, r_core, src.get("ghosts_manual"))
        for g in st["ghosts"].get("ghosts", []):
            g["radius_deg"] = round(g["radius_frac_diag"] * fov_diag, 3)
        st["veiling_halo"] = analyse_veil_halo(lin, Y, V, cx, cy, r_core)
        st["spike_length_deg"] = None
        sl = st["starburst"].get("spike_length_over_diag")
        if sl:
            st["spike_length_deg"] = round(sl["median"] * fov_diag, 2)
        results.append(st)
        sp = st["starburst"]
        print(f"{fn[:48]:48s} src=({cx/W:.2f},{cy/H:.2f}) {how:9s} core={r_core:5.1f}px  m*={sp.get('harmonic')} "
              f"snr={sp.get('harmonic_peak_over_median')} len={ (sp.get('spike_length_over_diag') or {}).get('median')}  "
              f"ghosts s/m/f={st['ghosts'].get('n_strong')}/{st['ghosts'].get('n_moderate')}/{st['ghosts'].get('n_faint')}")
        lab = f"{src.get('short', fn)[:36]} | {src.get('focal_length_mm')}mm f/{src.get('f_number')}"
        tiles.append(annotate(im, st, lab))
        if a.review:
            os.makedirs(a.review, exist_ok=True)
            annotate(im, st, lab, box=(1000, 1000), grid=True, ids=True).save(os.path.join(a.review, os.path.splitext(fn)[0] + "_review.png"))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "stats.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(photos=results, summary=summarise(results)), fh, indent=1, ensure_ascii=False)
    # contact sheets
    n = a.per_sheet
    for k in range(0, len(tiles), n):
        chunk = tiles[k:k + n]
        cols = 3
        rows = (len(chunk) + cols - 1) // cols
        th = 440
        sheet = Image.new("RGB", (cols * 640, rows * th), (12, 12, 12))
        for j, t in enumerate(chunk):
            sheet.paste(t, ((j % cols) * 640, (j // cols) * th))
        sheet.save(os.path.join(a.out, f"contact_sheet_{k // n + 1:02d}.png"))
    print("wrote", os.path.join(a.out, "stats.json"), len(results), "photos")


def summarise(res):
    def rng(vals):
        v = [x for x in vals if x is not None]
        return None if not v else dict(min=round(float(np.min(v)), 4), median=round(float(np.median(v)), 4),
                                       max=round(float(np.max(v)), 4), n=len(v))
    use = [r for r in res if r.get("ghosts_usable", True)]
    allg = [g for r in use for g in r["ghosts"].get("ghosts", [])]
    vis = [g for g in allg if g["tier"] != "faint"]
    vis_t = [g for r in use if r.get("framing") in ("native", "minor_crop") for g in r["ghosts"].get("ghosts", []) if g["tier"] != "faint"]
    return dict(
        n_photos=len(res),
        spike_count_est=rng([r["starburst"].get("spike_count_est") for r in res if r["starburst"].get("spike_clear")]),
        spike_length_over_diag=rng([(r["starburst"].get("spike_length_over_diag") or {}).get("median") for r in res
                                    if r["starburst"].get("spike_clear")]),
        n_visible_ghosts_per_photo=rng([r["ghosts"].get("n_visible") for r in use if r["ghosts"].get("axis_valid")]),
        ghost_t=rng([g["t_along_axis"] for g in vis_t]),
        ghost_hue_names={h: sum(g["hue_name"] == h for g in vis) for h in sorted({g["hue_name"] for g in vis})},
        ghost_radius_frac_diag=rng([g["radius_frac_diag"] for g in vis]),
        ghost_contrast_ratio=rng([g["local_contrast_ratio"] for g in vis]),
        ghost_saturation=rng([g["saturation"] for g in vis]),
        near_over_far_p5=rng([r["veiling_halo"].get("near_over_far_p5") for r in res]),
        core_radius_frac_diag=rng([r["source"]["core_radius_frac_diag"] for r in res]),
    )


if __name__ == "__main__":
    main()
