"""Per-frame direct ghost renderer (numba): every two-bounce path traced for the actual light direction, no baked regimes.

Output = a TRANSFER image: ghost energy per pixel relative to the total energy of the in-focus (primary) image of the
same source at the same field angle (= (1, 1, 1) for the primary). The chain multiplies by E_src and by the relative
illumination at the source's image position. Frames: see optics_engine (camera frame, picture coordinates, row 0 = top).

Method (API and normalisation: docs/V3_ARCHITECTURE.md; ringing validation: research/optics_v3/validate_ringing.py)
* Production tracer = numba port of the verified numpy tracer in optics_engine (tested against it): exact sphere
  intersection, Snell, per-ray TMM reflectance (mean of s and p) at the local incidence angle (tabulated against the cosine in
  the lower-index medium, exact by reciprocity), 9-blade iris via the shared iris_sdf at EVERY stop crossing, barrel
  clipping, sensor stack and the sensor mirror as extra reflectors (136 paths).
* Per path: coarse scout of the whole front aperture, refined scout of the surviving pupil box, pruning by peak
  on-sensor irradiance, ray budget by visibility x footprint area, R3 low-discrepancy sampling of (pupil x, y, lambda),
  tent-filtered splatting (the only filter).
* Wave optics: Fresnel straight-edge ringing at the iris (Hullin et al. 2011 idea; scaling derived from the Collins
  integral). A ray crossing the stop at signed distance d inside the edge gets the half-plane intensity F(v), v = d*s,
  s = sqrt(2 |h_eff| / lambda), h_eff = 1 / (n^T H^-1 n), H = W + B^-1 A (A, B: stop->sensor ray transfer measured by
  re-tracing perturbed rays from the stop crossing; W: wavefront curvature of the family at the stop). Only the nearest
  blade's edge wave is applied (no inter-edge interference, no vertex waves); barrel edges stay hard; the model is gated
  off (hard edge) when the Fresnel zone exceeds 0.3 r_stop.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange
from scipy.special import fresnel

from . import optics_engine as oe

N_C = 513                    # nodes of the reflectance tables over c_low in [0, 1]
V_LEAK = 4.0                 # Fresnel units kept outside the geometric iris edge (energy leaks into the shadow)
V_MAX = 120.0                # beyond this the edge profile is taken as 1 (ripple < 0.3 %)
NO_CROSS = -1.0e30
_A1, _A2, _A3 = 0.8191725133961645, 0.6710436067037893, 0.5497004779019703   # R3 (generalised golden ratio) sequence
_FV0 = -V_LEAK - 0.2
_FDV = 0.005
_EPS_Q = 2.0e-3              # mm, stop-plane position perturbation for the transfer matrix
_EPS_P = 1.0e-4              # direction-cosine perturbation


def fresnel_edge_profile(v: np.ndarray) -> np.ndarray:
    """Half-plane diffraction intensity I(v)/I_inf, v = d*sqrt(2/(lambda z)), positive on the lit side."""
    s, c = fresnel(np.asarray(v, dtype=np.float64))
    return 0.5 * ((c + 0.5) ** 2 + (s + 0.5) ** 2)


_F_TABLE = fresnel_edge_profile(np.arange(_FV0, V_MAX + _FDV, _FDV))


# =============================================================================
# numba kernels
# =============================================================================

@njit(cache=True, fastmath=True)
def _iris_sdf_nb(x, y, r, nxk, nyk, kappa):
    """Same formula as optics_engine.iris_sdf; also returns the index of the nearest blade."""
    px = x / r
    py = y / r
    pp = px * px + py * py - 1.0
    best = -1.0e30
    kb = 0
    for k in range(nxk.shape[0]):
        q = px * nxk[k] + py * nyk[k] - 1.0
        arg = 1.0 + 2.0 * kappa * (1.0 - kappa) * q + kappa * kappa * pp
        if arg < 0.0:
            arg = 0.0
        sk = (kappa * pp + 2.0 * (1.0 - kappa) * q) / (1.0 + np.sqrt(arg))
        if sk > best:
            best = sk
            kb = k
    return best * r, kb


@njit(cache=True, fastmath=True)
def _tab_lin(rtab, t, wi, c):
    n = rtab.shape[2] - 1
    x = c * n
    i = int(x)
    if i >= n:
        return rtab[t, wi, n]
    f = x - i
    return rtab[t, wi, i] * (1.0 - f) + rtab[t, wi, i + 1] * f


@njit(cache=True, fastmath=True)
def _edge_f(v, fv0, fdv, ftab):
    x = (v - fv0) / fdv
    if x <= 0.0:
        return ftab[0]
    i = int(x)
    if i >= ftab.shape[0] - 1:
        return 1.0
    f = x - i
    return ftab[i] * (1.0 - f) + ftab[i + 1] * f


@njit(cache=True, fastmath=True)
def _trace_ray(px, py, pz, dx, dy, dz, wi, seq_k, seq_m, L, I, R, cross):
    """One ray along a path. seq_m: 0 refract forward, 1 refract backward, 2 reflect (incident from the 'before'
    side), 3 reflect (incident from the 'after' side). L = lens arrays, I = iris, R = ringing (see _Ctx).
    Returns (alive, x_sensor, y_sensor, weight, dir_x, dir_y); cross[8c..8c+6] = (signed edge distance (inside +),
    x, y, dir_x, dir_y, dir_z, nearest blade) of the c-th iris crossing."""
    zv, cv, sd, kind, nb, na, tab_id, rtab, die_hx, die_hy, z_sensor = L
    r_stop, kappa, nxk, nyk = I
    ring_s, ring_on, v_leak, fv0, fdv, ftab = R
    w = 1.0
    ncross = 0
    for s in range(seq_k.shape[0]):
        k = seq_k[s]
        m = seq_m[s]
        c = cv[k]
        zk = zv[k]
        if c == 0.0:
            if abs(dz) <= 1e-12:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
            t = (zk - pz) / dz
            if t <= 1e-9:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
            hx = px + t * dx
            hy = py + t * dy
            hz = zk
            nx = 0.0
            ny = 0.0
            nz = -1.0
        else:
            dz0 = pz - zk
            b = c * (px * dx + py * dy + dz0 * dz) - dz
            q = c * (px * px + py * py + dz0 * dz0) - 2.0 * dz0
            disc = b * b - c * q
            if disc <= 0.0:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
            sq = np.sqrt(disc)
            rr = 1.0 / c
            s1 = (-b - sq) * rr
            s2 = (-b + sq) * rr
            cap1 = (s1 > 1e-9) and ((1.0 - c * (pz + s1 * dz - zk)) > 0.0)
            cap2 = (s2 > 1e-9) and ((1.0 - c * (pz + s2 * dz - zk)) > 0.0)
            if cap1 and ((not cap2) or s1 <= s2):
                t = s1
            elif cap2:
                t = s2
            else:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
            hx = px + t * dx
            hy = py + t * dy
            hz = pz + t * dz
            nx = c * hx
            ny = c * hy
            nz = c * (hz - zk) - 1.0
            # |n| = c*|h - centre| = 1 analytically (exact sphere hit): no renormalisation needed
        kd = kind[k]
        if kd == 1:                                    # iris: signed edge distance at EVERY crossing
            sdf, kb = _iris_sdf_nb(hx, hy, r_stop, nxk, nyk, kappa)
            dist = -sdf
            cc = ncross if ncross < 3 else 2
            if ncross < 3:
                o = 8 * ncross
                cross[o] = dist
                cross[o + 1] = hx
                cross[o + 2] = hy
                cross[o + 3] = dx
                cross[o + 4] = dy
                cross[o + 5] = dz
                cross[o + 6] = kb
            ncross += 1
            sc = 0.0
            if ring_on:
                sc = ring_s[wi, cc, kb]
            if sc > 0.0:
                v = dist * sc
                if v < -v_leak:
                    return False, 0.0, 0.0, 0.0, 0.0, 0.0
                w *= _edge_f(v, fv0, fdv, ftab)
            elif dist < 0.0:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
            px = hx
            py = hy
            pz = hz
            continue
        elif kd == 2:
            if abs(hx) > die_hx or abs(hy) > die_hy:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            if hx * hx + hy * hy > sd[k] * sd[k]:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
        if m == 0 or m == 2:
            n_inc = nb[wi, k]
            n_sub = na[wi, k]
        else:
            n_inc = na[wi, k]
            n_sub = nb[wi, k]
        dot = dx * nx + dy * ny + dz * nz
        if dot > 0.0:
            nx = -nx
            ny = -ny
            nz = -nz
            cos_i = dot
        else:
            cos_i = -dot
        if cos_i > 1.0:
            cos_i = 1.0
        tir = False
        if n_inc <= n_sub:
            rf = _tab_lin(rtab, tab_id[k], wi, cos_i)
        else:
            sl2 = (n_inc / n_sub) ** 2 * (1.0 - cos_i * cos_i)
            if sl2 >= 1.0:
                tir = True
                rf = 1.0
            else:
                rf = _tab_lin(rtab, tab_id[k], wi, np.sqrt(1.0 - sl2))
        if m >= 2:
            w *= rf
            dx = dx + 2.0 * cos_i * nx
            dy = dy + 2.0 * cos_i * ny
            dz = dz + 2.0 * cos_i * nz
        else:
            if tir:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
            eta = n_inc / n_sub
            kk = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
            if kk <= 0.0:
                return False, 0.0, 0.0, 0.0, 0.0, 0.0
            fac = eta * cos_i - np.sqrt(kk)
            dx = eta * dx + fac * nx
            dy = eta * dy + fac * ny
            dz = eta * dz + fac * nz
            w *= (1.0 - rf)
        px = hx
        py = hy
        pz = hz
    if dz <= 1e-9:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    t = (z_sensor - pz) / dz
    if t <= 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    return True, px + t * dx, py + t * dy, w, dx, dy


@njit(parallel=True, cache=True, fastmath=True)
def _scout(xi, eta, wis, d0x, d0y, d0z, seq_k, seq_m, L, I, R, want_cross,
           o_alive, o_xs, o_ys, o_w, o_dx, o_dy, o_cross):
    n = xi.shape[0]
    nch = 96
    per = (n + nch - 1) // nch
    for ch in prange(nch):
        cross = np.empty(24)
        for i in range(ch * per, min(n, (ch + 1) * per)):
            for j in range(24):
                cross[j] = NO_CROSS
            px = xi[i] - d0x / d0z * 5.0
            py = eta[i] - d0y / d0z * 5.0
            a, xs, ys, w, ddx, ddy = _trace_ray(px, py, -5.0, d0x, d0y, d0z, wis[i], seq_k, seq_m, L, I, R, cross)
            o_alive[i] = a
            o_xs[i] = xs
            o_ys[i] = ys
            o_w[i] = w
            o_dx[i] = ddx
            o_dy[i] = ddy
            if want_cross:
                for j in range(24):
                    o_cross[i, j] = cross[j]


@njit(parallel=True, cache=True, fastmath=True)
def _trace_states(px, py, pz, dx, dy, dz, wi, seq_k, seq_m, L, I, R, o_alive, o_xs, o_ys):
    """Continue explicit ray states (position, direction) through a (sub-)sequence; used for the stop->sensor map."""
    n = px.shape[0]
    nch = 8
    per = (n + nch - 1) // nch
    for ch in prange(nch):
        cross = np.empty(24)
        for i in range(ch * per, min(n, (ch + 1) * per)):
            a, xs, ys, w, ddx, ddy = _trace_ray(px[i], py[i], pz[i], dx[i], dy[i], dz[i], wi, seq_k, seq_m, L, I, R,
                                                cross)
            o_alive[i] = a
            o_xs[i] = xs
            o_ys[i] = ys


@njit(parallel=True, cache=True, fastmath=True)
def _render(n_chunks, per_chunk, u0, v0, w0, bx0, bx1, by0, by1, d0x, d0y, d0z, seq_k, seq_m, L, I, R, rgbw,
            hw, hh, pitch_x, pitch_y, ix0, iy0, tent, bufs, stats):
    """Launch n_chunks*per_chunk R3-sampled rays in the box; splat into per-thread buffers bufs[tid]."""
    n_wl = rgbw.shape[0]
    hb = bufs.shape[1]
    wb = bufs.shape[2]
    for c in prange(n_chunks):
        tid = get_thread_id()
        cross = np.empty(24)
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        sn = 0.0
        for kk in range(per_chunk):
            k = c * per_chunk + kk
            u = u0 + k * _A1
            u -= np.floor(u)
            v = v0 + k * _A2
            v -= np.floor(v)
            ww = w0 + k * _A3
            ww -= np.floor(ww)
            xi = bx0 + (bx1 - bx0) * u
            eta = by0 + (by1 - by0) * v
            wi = int(ww * n_wl)
            if wi >= n_wl:
                wi = n_wl - 1
            px = xi - d0x / d0z * 5.0
            py = eta - d0y / d0z * 5.0
            a, xs, ys, w, ddx, ddy = _trace_ray(px, py, -5.0, d0x, d0y, d0z, wi, seq_k, seq_m, L, I, R, cross)
            if not a:
                continue
            c0 = w * rgbw[wi, 0]
            c1 = w * rgbw[wi, 1]
            c2 = w * rgbw[wi, 2]
            s0 += c0
            s1 += c1
            s2 += c2
            sn += 1.0
            fu = (hw - xs) / pitch_x - 0.5 - ix0
            fv = (hh + ys) / pitch_y - 0.5 - iy0
            if tent:
                i0 = int(np.floor(fu))
                j0 = int(np.floor(fv))
                fx = fu - i0
                fy = fv - j0
                for oj in range(2):
                    jj = j0 + oj
                    if jj < 0 or jj >= hb:
                        continue
                    wy = fy if oj == 1 else 1.0 - fy
                    for oi in range(2):
                        ii = i0 + oi
                        if ii < 0 or ii >= wb:
                            continue
                        f = wy * (fx if oi == 1 else 1.0 - fx)
                        bufs[tid, jj, ii, 0] += f * c0
                        bufs[tid, jj, ii, 1] += f * c1
                        bufs[tid, jj, ii, 2] += f * c2
            else:
                ii = int(np.floor(fu + 0.5))
                jj = int(np.floor(fv + 0.5))
                if ii >= 0 and ii < wb and jj >= 0 and jj < hb:
                    bufs[tid, jj, ii, 0] += c0
                    bufs[tid, jj, ii, 1] += c1
                    bufs[tid, jj, ii, 2] += c2
        stats[c, 0] = s0
        stats[c, 1] = s1
        stats[c, 2] = s2
        stats[c, 3] = sn


# =============================================================================
# lens pack and per-render context
# =============================================================================

def build_pack(lens: oe.LensSystem, wl_nm: np.ndarray) -> dict[str, Any]:
    """Arrays for the kernels at the given wavelengths (cached on the lens; independent of the f-number)."""
    key = tuple(np.round(np.asarray(wl_nm, float), 4))
    hit = lens._pack_cache.get(key)
    if hit is not None:
        return hit
    surfs = lens.surfaces
    n_ent, n_wl = len(surfs), len(wl_nm)
    zv = np.array(lens.z_vertices, float)
    cv = np.array([0.0 if (not np.isfinite(s.R) or abs(s.R) > 1e9) else 1.0 / s.R for s in surfs])
    sd = np.array([s.semi_diam for s in surfs], float)
    kind = np.array([1 if s.is_stop else (2 if s.kind == "sensor" else 0) for s in surfs], dtype=np.int64)
    n_after = np.array([[float(oe.refractive_index(s.glass, lam)) for s in surfs] for lam in wl_nm])
    nb = np.ones_like(n_after)
    nb[:, 1:] = n_after[:, :-1]
    na = n_after.copy()
    tab_id = np.full(n_ent, -1, dtype=np.int64)
    n_tab = 0
    for k in range(n_ent):
        if kind[k] != 1:
            tab_id[k] = n_tab
            n_tab += 1
    rtab = np.zeros((max(n_tab, 1), n_wl, N_C))
    cgrid = np.linspace(0.0, 1.0, N_C)
    for k, s in enumerate(surfs):
        if kind[k] == 1:
            continue
        for wi, lam in enumerate(wl_nm):
            n1, n2 = nb[wi, k], na[wi, k]
            if kind[k] == 2:
                rtab[tab_id[k], wi, :] = s.r_const
            elif abs(n1 - n2) < 1e-12:
                rtab[tab_id[k], wi, :] = 0.0
            else:
                rtab[tab_id[k], wi, :] = oe.tmm_reflectance(min(n1, n2), max(n1, n2), cgrid, float(lam), s.coating)[2]
    pack = dict(zv=zv, cv=cv, sd=sd, kind=kind, nb=nb, na=na, tab_id=tab_id, rtab=rtab,
                die_hx=float(lens.die_half_mm[0]), die_hy=float(lens.die_half_mm[1]), z_sensor=float(lens.z_sensor))
    lens._pack_cache[key] = pack
    return pack


def make_seq(lens: oe.LensSystem, i: int | None, j: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Path arrays: primary (i is None) or ghost (reflect at i, then j < i, then forward). i may be the sensor."""
    nr = lens.n_refract
    if i is None:
        return np.arange(nr, dtype=np.int64), np.zeros(nr, dtype=np.int64)
    ks = list(range(i)) + [i] + list(range(i - 1, j, -1)) + [j] + list(range(j + 1, nr))
    ms = [0] * i + [2] + [1] * (i - 1 - j) + [3] + [0] * (nr - j - 1)
    return np.array(ks, dtype=np.int64), np.array(ms, dtype=np.int64)


class _Ctx:
    """Everything a kernel call needs, for one lens / wavelength set / f-number / source direction."""

    def __init__(self, lens: oe.LensSystem, d: np.ndarray, wl: np.ndarray, r_stop: float):
        self.lens, self.wl, self.d, self.r_stop = lens, wl, d, r_stop
        self.pack = build_pack(lens, wl)
        p = self.pack
        self.kappa = min(1.0, r_stop / lens.iris_blade_radius_mm)
        ang = lens.iris_rotation_rad + 2.0 * math.pi * np.arange(lens.iris_blades) / lens.iris_blades
        self.nxk, self.nyk = np.cos(ang), np.sin(ang)
        self.nblades = lens.iris_blades
        self.L = (p["zv"], p["cv"], p["sd"], p["kind"], p["nb"], p["na"], p["tab_id"], p["rtab"], p["die_hx"],
                  p["die_hy"], p["z_sensor"])
        self.no_ring = np.zeros((len(wl), 3, self.nblades))

    def I(self, r_stop: float | None = None) -> tuple:
        r = self.r_stop if r_stop is None else r_stop
        return (float(r), float(min(1.0, r / self.lens.iris_blade_radius_mm)), self.nxk, self.nyk)

    def R(self, ring_s: np.ndarray | None = None) -> tuple:
        on = ring_s is not None
        return (ring_s if on else self.no_ring, bool(on), float(V_LEAK), float(_FV0), float(_FDV), _F_TABLE)


def _scout_rays(ctx: _Ctx, seq, xi, eta, wi, want_cross: bool = False) -> dict[str, np.ndarray]:
    n = len(xi)
    out = dict(alive=np.zeros(n, bool), xs=np.zeros(n), ys=np.zeros(n), w=np.zeros(n), dx=np.zeros(n),
               dy=np.zeros(n), cross=np.zeros((n, 24)) if want_cross else np.zeros((0, 24)))
    _scout(np.ascontiguousarray(xi), np.ascontiguousarray(eta), np.full(n, int(wi), dtype=np.int64),
           float(ctx.d[0]), float(ctx.d[1]), float(ctx.d[2]), seq[0], seq[1], ctx.L, ctx.I(), ctx.R(), want_cross,
           out["alive"], out["xs"], out["ys"], out["w"], out["dx"], out["dy"], out["cross"])
    return out


def _r2(n: int, u0: float, v0: float):
    """2-D R2 low-discrepancy points (Roberts 2018) used for the scouts; the renderer uses the 3-D R3 sequence."""
    k = np.arange(n, dtype=np.float64)
    return (u0 + k * 0.7548776662466927) % 1.0, (v0 + k * 0.5698402909980532) % 1.0


def _front_window(lens: oe.LensSystem, d: np.ndarray) -> tuple[float, float, float, float]:
    """Launch-plane (z = 0) rectangle that contains every ray that can enter the first surface."""
    s0 = lens.surfaces[0]
    r0 = s0.semi_diam
    sag = abs(s0.R) - math.sqrt(max(s0.R ** 2 - r0 ** 2, 0.0)) if np.isfinite(s0.R) else 0.0
    tx, ty = d[0] / d[2], d[1] / d[2]
    return (-r0 - abs(tx) * sag - 0.5, r0 + abs(tx) * sag + 0.5, -r0 - abs(ty) * sag - 0.5, r0 + abs(ty) * sag + 0.5)


def primary_power(lens: oe.LensSystem, d_cam, wl_nm, n_rays: int = 262144, f_number: float | None = None) -> np.ndarray:
    """Power (mm^2 x transmission, launch-plane measure) of the primary beam through lens + stack, per wavelength.

    R2-sampled window around the real chief ray's launch point; the window grows until the beam does not touch it.
    """
    d = np.asarray(d_cam, float)
    d = d / np.linalg.norm(d)
    wl = np.atleast_1d(np.asarray(wl_nm, float))
    r_stop = lens.r_stop if f_number is None else lens.stop_radius_for(f_number)
    ctx = _Ctx(lens, d, wl, r_stop)
    seq = make_seq(lens, None, None)
    theta = math.acos(min(1.0, d[2]))
    x0 = float(oe._chief_table(lens, 550.0)["x0_of_theta"](theta))
    psi = math.atan2(d[1], d[0])
    cx, cy = x0 * math.cos(psi), x0 * math.sin(psi)
    w0 = _front_window(lens, d)
    half = 1.25 * r_stop * lens.ep_mag + 0.5
    u, v = _r2(n_rays, 0.1234, 0.5678)
    for _ in range(6):
        x_lo, x_hi = max(cx - half, w0[0]), min(cx + half, w0[1])
        y_lo, y_hi = max(cy - half, w0[2]), min(cy + half, w0[3])
        xi, eta = x_lo + (x_hi - x_lo) * u, y_lo + (y_hi - y_lo) * v
        area = (x_hi - x_lo) * (y_hi - y_lo)
        out = np.zeros(len(wl))
        touch = False
        cell = math.sqrt(area / n_rays) * 4
        for i in range(len(wl)):
            res = _scout_rays(ctx, seq, xi, eta, i)
            a = res["alive"]
            out[i] = res["w"][a].sum() * area / n_rays
            if a.any():
                for arr, lo, hi, wlo, whi in ((xi, x_lo, x_hi, w0[0], w0[1]), (eta, y_lo, y_hi, w0[2], w0[3])):
                    if (arr[a].min() - lo < cell and lo > wlo + 1e-9) or (hi - arr[a].max() < cell and hi < whi - 1e-9):
                        touch = True
        if not touch:
            break
        half *= 1.4
    return out


@njit(parallel=True, cache=True, fastmath=True)
def _scout_dirs(xi, eta, wis, rdir, ray_dir, seq_k, seq_m, L, I, R, o_alive, o_w):
    """_scout with a direction per ray (rdir[ray_dir[i]]): many source directions in one launch."""
    n = xi.shape[0]
    nch = 96
    per = (n + nch - 1) // nch
    for ch in prange(nch):
        cross = np.empty(24)
        for i in range(ch * per, min(n, (ch + 1) * per)):
            for j in range(24):
                cross[j] = NO_CROSS
            k = ray_dir[i]
            d0x = rdir[k, 0]
            d0y = rdir[k, 1]
            d0z = rdir[k, 2]
            px = xi[i] - d0x / d0z * 5.0
            py = eta[i] - d0y / d0z * 5.0
            a, xs, ys, w, ddx, ddy = _trace_ray(px, py, -5.0, d0x, d0y, d0z, wis[i], seq_k, seq_m, L, I, R, cross)
            o_alive[i] = a
            o_w[i] = w


PRIMARY_BATCH_RAYS = 1 << 21                 # rays per kernel launch in primary_power_batch (memory bound)


def primary_power_batch(lens: oe.LensSystem, dirs, wl_nm, n_rays: int = 262144, f_number: float | None = None) -> np.ndarray:
    """primary_power for many source directions at once -> (n_dirs, n_wl): the same windows, R2 points, growth rounds and
    sums as calling primary_power per direction, traced in a few large parallel launches instead of one small launch
    per direction and wavelength (relative_illumination: 627 directions x 5 wavelengths)."""
    dirs = np.asarray(dirs, float)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    wl = np.atleast_1d(np.asarray(wl_nm, float))
    n_wl = len(wl)
    r_stop = lens.r_stop if f_number is None else lens.stop_radius_for(f_number)
    ctx = _Ctx(lens, dirs[0], wl, r_stop)
    seq = make_seq(lens, None, None)
    chief = oe._chief_table(lens, 550.0)["x0_of_theta"]
    u, v = _r2(n_rays, 0.1234, 0.5678)
    nd = len(dirs)
    centre, win0 = np.zeros((nd, 2)), np.zeros((nd, 4))
    for k, d in enumerate(dirs):
        theta = math.acos(min(1.0, d[2]))
        x0 = float(chief(theta))
        psi = math.atan2(d[1], d[0])
        centre[k] = x0 * math.cos(psi), x0 * math.sin(psi)
        win0[k] = _front_window(lens, d)
    half = np.full(nd, 1.25 * r_stop * lens.ep_mag + 0.5)
    out = np.zeros((nd, n_wl))
    todo = np.arange(nd)
    per_dir = n_wl * n_rays
    wis_one = np.repeat(np.arange(n_wl, dtype=np.int64), n_rays)
    for _ in range(6):
        if not len(todo):
            break
        again = []
        for c0 in range(0, len(todo), max(1, PRIMARY_BATCH_RAYS // per_dir)):
            chunk = todo[c0:c0 + max(1, PRIMARY_BATCH_RAYS // per_dir)]
            m = len(chunk)
            box = np.empty((m, 4))
            for j, k in enumerate(chunk):
                cx, cy = centre[k]
                w0 = win0[k]
                box[j] = (max(cx - half[k], w0[0]), min(cx + half[k], w0[1]),
                          max(cy - half[k], w0[2]), min(cy + half[k], w0[3]))
            xi = box[:, 0, None] + (box[:, 1] - box[:, 0])[:, None] * u[None, :]      # (m, n_rays): per direction
            eta = box[:, 2, None] + (box[:, 3] - box[:, 2])[:, None] * v[None, :]
            xi_all = np.ascontiguousarray(np.repeat(xi[:, None, :], n_wl, axis=1).reshape(-1))
            eta_all = np.ascontiguousarray(np.repeat(eta[:, None, :], n_wl, axis=1).reshape(-1))
            o_a = np.zeros(m * per_dir, bool)
            o_w = np.zeros(m * per_dir)
            _scout_dirs(xi_all, eta_all, np.tile(wis_one, m), np.ascontiguousarray(dirs[chunk]),
                        np.repeat(np.arange(m, dtype=np.int64), per_dir), seq[0], seq[1], ctx.L, ctx.I(), ctx.R(),
                        o_a, o_w)
            o_a = o_a.reshape(m, n_wl, n_rays)
            o_w = o_w.reshape(m, n_wl, n_rays)
            for j, k in enumerate(chunk):
                x_lo, x_hi, y_lo, y_hi = box[j]
                w0 = win0[k]
                area = (x_hi - x_lo) * (y_hi - y_lo)
                cell = math.sqrt(area / n_rays) * 4
                touch = False
                for i in range(n_wl):
                    a = o_a[j, i]
                    out[k, i] = o_w[j, i][a].sum() * area / n_rays
                    if a.any():
                        for arr, lo, hi, wlo, whi in ((xi[j], x_lo, x_hi, w0[0], w0[1]), (eta[j], y_lo, y_hi, w0[2], w0[3])):
                            if (arr[a].min() - lo < cell and lo > wlo + 1e-9) or (hi - arr[a].max() < cell and hi < whi - 1e-9):
                                touch = True
                if touch:
                    again.append(k)
        todo = np.array(again, dtype=np.int64)
        half[todo] *= 1.4
    return out


# =============================================================================
# Fresnel-ringing scale estimator
# =============================================================================

def _ring_scales(ctx: _Ctx, seq, scouts: list[dict], lam_idx: np.ndarray, r_stop: float) -> np.ndarray:
    """Fresnel scale s (1/mm in the stop plane) per (sample wavelength, stop crossing c, blade k); 0 = not applicable.

    v = d*s with s = sqrt(2 |h_eff| / lambda), h_eff = 1/(n^T H^-1 n) for the edge normal n of blade k and
    H = W + B^-1 A: W = d(direction cosines)/d(position) of the traced family at the stop, (A, B) = transfer from
    (position, direction cosines) at the stop to the sensor position, measured by re-tracing perturbed rays.
    """
    nbl = ctx.nblades
    kinds = ctx.pack["kind"]
    out = np.zeros((len(lam_idx), 3, nbl))
    stop_pos = np.where(kinds[seq[0]] == 1)[0]
    nrm = np.stack([ctx.nxk, ctx.nyk], axis=1)
    z_stop = float(ctx.pack["zv"][seq[0][stop_pos[0]]]) if len(stop_pos) else 0.0
    big = ctx.I(1.0e9)
    for c, pos in enumerate(stop_pos[:3]):
        sub = (np.ascontiguousarray(seq[0][pos + 1:]), np.ascontiguousarray(seq[1][pos + 1:]))
        for li, (wi, res) in enumerate(zip(lam_idx, scouts)):
            cr = res["cross"][:, 8 * c:8 * c + 8]
            ok = res["alive"] & (cr[:, 0] >= 0.0) & (cr[:, 0] < 0.25 * r_stop)
            reps, Ws = [], {}
            for k in range(nbl):
                sel = np.where(ok & (cr[:, 6] == k))[0]
                if len(sel) < 25:
                    continue
                q, p = cr[sel, 1:3], cr[sel, 3:5]
                coef = np.linalg.lstsq(np.c_[q, np.ones(len(q))], p, rcond=None)[0]
                W = 0.5 * (coef[:2].T + coef[:2])
                tan = np.array([-nrm[k, 1], nrm[k, 0]])
                order = sel[np.argsort(q @ tan)]
                for frac in (0.25, 0.5, 0.75):
                    reps.append((k, order[int(frac * (len(order) - 1))]))
                Ws[k] = W
            if not reps:
                continue
            idx = np.array([r[1] for r in reps])
            q0, p0, sg = cr[idx, 1:3], cr[idx, 3:5], np.sign(cr[idx, 5])
            sg[sg == 0] = 1.0
            n_r = len(idx)
            st = np.zeros((8, n_r, 4))                      # qx, qy, px, py per perturbation
            st[:] = np.concatenate([q0, p0], axis=1)[None]
            for m, (col, eps) in enumerate([(0, _EPS_Q), (0, -_EPS_Q), (1, _EPS_Q), (1, -_EPS_Q),
                                            (2, _EPS_P), (2, -_EPS_P), (3, _EPS_P), (3, -_EPS_P)]):
                st[m, :, col] += eps
            st = st.reshape(8 * n_r, 4)
            pz2 = np.maximum(1.0 - st[:, 2] ** 2 - st[:, 3] ** 2, 1e-12)
            dzs = np.tile(sg, 8) * np.sqrt(pz2)
            n_s = len(st)
            o_a, o_x, o_y = np.zeros(n_s, bool), np.zeros(n_s), np.zeros(n_s)
            _trace_states(np.ascontiguousarray(st[:, 0]), np.ascontiguousarray(st[:, 1]), np.full(n_s, z_stop),
                          np.ascontiguousarray(st[:, 2]), np.ascontiguousarray(st[:, 3]), dzs, int(wi), sub[0], sub[1],
                          ctx.L, big, ctx.R(), o_a, o_x, o_y)
            xy = np.stack([o_x, o_y], axis=1).reshape(8, n_r, 2)
            good = o_a.reshape(8, n_r).all(axis=0)
            lam_mm = float(ctx.wl[wi]) * 1e-6
            acc: dict[int, list] = {}
            for r in np.where(good)[0]:
                A = np.stack([(xy[0, r] - xy[1, r]) / (2 * _EPS_Q), (xy[2, r] - xy[3, r]) / (2 * _EPS_Q)], axis=1)
                B = np.stack([(xy[4, r] - xy[5, r]) / (2 * _EPS_P), (xy[6, r] - xy[7, r]) / (2 * _EPS_P)], axis=1)
                if abs(np.linalg.det(B)) < 1e-9:
                    continue
                k = reps[r][0]
                H = Ws[k] + np.linalg.solve(B, A)
                acc.setdefault(k, []).append(0.5 * (H + H.T))
            for k, Hs in acc.items():
                H = np.mean(Hs, axis=0)
                if abs(np.linalg.det(H)) < 1e-16:
                    continue
                den = abs(nrm[k] @ np.linalg.solve(H, nrm[k]))
                if den > 1e-12:
                    out[li, c, k] = math.sqrt(2.0 / (den * lam_mm))
    for li in range(len(lam_idx)):                         # blades without data: median of the other blades
        for c in range(3):
            v = out[li, c]
            good = v > 0
            if good.sum() >= 3:
                v[~good] = np.median(v[good])
            else:
                v[:] = 0.0
    # applicable only if the Fresnel zone (1/s) is small against the opening and all sample wavelengths are valid
    out[(1.0 / np.maximum(out, 1e-12)) > 0.3 * r_stop] = 0.0
    out[:, (out > 0).sum(axis=0) < len(lam_idx)] = 0.0
    return out


# =============================================================================
# path planning and rendering
# =============================================================================

class _Frame:
    def __init__(self, lens: oe.LensSystem, width: int, height: int):
        self.width, self.height = width, height
        self.pitch_x = lens.sensor_width_mm / width
        self.pitch_y = lens.sensor_height_mm / height
        self.hw, self.hh = 0.5 * lens.sensor_width_mm, 0.5 * lens.sensor_height_mm


# smooth_rpp: below this many rays per covered pixel a path's splat is blurred by its ray spacing (density estimation).
# Each ray carries ONE of n_wavelengths: at a few rays per pixel the R3 lattice shows as coloured diagonal hatching on big
# defocused ghosts (uncoated / single-coated lenses in preview). Hero stays the unsmoothed reference.
_QUALITY = {"hero": dict(rays_per_pair=1.6e6, rpp_cap=500.0, n1=128, n2=192, n_norm=262144, smooth_rpp=0.0),
            "preview": dict(rays_per_pair=1.2e5, rpp_cap=40.0, n1=80, n2=128, n_norm=65536, smooth_rpp=32.0),
            # draft: live updates after a lens-look / f-stop change (research/speed/draft_quality.py)
            "draft": dict(rays_per_pair=1.5e4, rpp_cap=6.0, n1=32, n2=48, n_norm=65536, smooth_rpp=32.0, ringing=False,
                          smooth_binned=True)}
SMOOTH_BIN_RATIO = 1.25                     # draft: paths blurred together per sigma bin (bins 25 % apart)
SMOOTH_SIGMA_PX = 1.0                       # sigma = SMOOTH_SIGMA_PX * sqrt(smooth_rpp / rpp - 1)
_R2_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _r2_shifted(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if n not in _R2_CACHE:
        _R2_CACHE[n] = _r2(n, 0.0, 0.0)
    u, v = _R2_CACHE[n]
    return (u + rng.random()) % 1.0, (v + rng.random()) % 1.0


def _plan_path(ctx: _Ctx, pair, win, rng, q: dict, frame: _Frame, wl, lamS, band_w, p_rgb, ringing: bool,
               skip_threshold: float, n_wl: int) -> dict[str, Any]:
    """Scout one path; returns a plan dict (status 'kept') or a record with status 'skipped' / 'dead'."""
    lens = ctx.lens
    i, j = pair if pair is not None else (None, None)
    rec: dict[str, Any] = {"pair": pair, "labels": (lens.surfaces[i].label, lens.surfaces[j].label)
                           if pair is not None else ("primary", "primary")}
    seq = make_seq(lens, i, j)
    n1 = q["n1"] ** 2
    surv = None
    wl1 = sorted({int(round(f * (n_wl - 1))) for f in (0.07, 0.5, 0.93)})
    for _ in range(3):
        u, v = _r2_shifted(n1, rng)
        xi = win[0] + (win[1] - win[0]) * u
        eta = win[2] + (win[3] - win[2]) * v
        xa, ea = [], []
        for wi in wl1:
            r1 = _scout_rays(ctx, seq, xi, eta, wi)
            m = r1["alive"] & (r1["w"] > 0)
            xa.append(xi[m])
            ea.append(eta[m])
        xa, ea = np.concatenate(xa), np.concatenate(ea)
        if len(xa):
            surv = (xa, ea)
            break
        n1 *= 4
    if surv is None:
        rec.update(status="dead", reason="no surviving rays")
        return rec
    cell = math.sqrt((win[1] - win[0]) * (win[3] - win[2]) / n1)
    pad = 2.5 * cell
    bx = (max(win[0], surv[0].min() - pad), min(win[1], surv[0].max() + pad),
          max(win[2], surv[1].min() - pad), min(win[3], surv[1].max() + pad))
    n2 = q["n2"] ** 2
    u, v = _r2_shifted(n2, rng)
    xi2 = bx[0] + (bx[1] - bx[0]) * u
    eta2 = bx[2] + (bx[3] - bx[2]) * v
    a_box = (bx[1] - bx[0]) * (bx[3] - bx[2])
    scouts = [_scout_rays(ctx, seq, xi2, eta2, wi, want_cross=ringing) for wi in lamS]
    alive = np.concatenate([r["alive"] for r in scouts])
    if alive.sum() < 5:
        rec.update(status="dead", reason="refined scout lost the rays")
        return rec
    dA = a_box / n2
    # channel-weighted energy per scout ray (spectral band i represents the wavelengths nearest to sample i)
    xs = np.concatenate([r["xs"][r["alive"]] for r in scouts])
    ys = np.concatenate([r["ys"][r["alive"]] for r in scouts])
    wc = np.concatenate([r["w"][r["alive"], None] * (band_w[i] / p_rgb)[None, :] * dA
                         for i, r in enumerate(scouts)])                       # (n_alive, 3)
    rec["energy_scout_rel"] = float(wc.sum(axis=0) @ oe.REC709_LUMA)
    if len(xs) > 40000:                                   # subsample (the rays are an LD set already)
        sel = np.linspace(0, len(xs) - 1, 40000).astype(np.int64)
        fac = len(xs) / 40000.0
        xs, ys, wc = xs[sel], ys[sel], wc[sel] * fac
    fu = (frame.hw - xs) / frame.pitch_x - 0.5
    fv = (frame.hh + ys) / frame.pitch_y - 0.5
    in_frame = (fu > -1) & (fu < frame.width) & (fv > -1) & (fv < frame.height)
    lum = wc @ oe.REC709_LUMA
    rec["energy_in_frame_rel"] = float(rec["energy_scout_rel"] * lum[in_frame].sum() / max(lum.sum(), 1e-300))
    if not in_frame.any():
        rec.update(status="skipped", reason="off frame")
        return rec
    sx0, sx1 = np.percentile(fu[in_frame], [0.05, 99.95])
    sy0, sy1 = np.percentile(fv[in_frame], [0.05, 99.95])
    area_px = max((sx1 - sx0 + 2.0) * (sy1 - sy0 + 2.0), 4.0)
    n_in = int(in_frame.sum())
    bsz = max(1.0, math.sqrt(area_px / max(n_in / 12.0, 1.0)))
    key = np.floor(fu[in_frame] / bsz).astype(np.int64) * 100003 + np.floor(fv[in_frame] / bsz).astype(np.int64)
    _, inv = np.unique(key, return_inverse=True)
    peak = float(max(np.bincount(inv, weights=wc[in_frame][:, c]).max() for c in range(3)) / (bsz * bsz))
    rec.update(peak_irradiance=peak, area_px=float(area_px))
    if peak < skip_threshold:
        rec.update(status="skipped", reason="peak irradiance below threshold")
        return rec
    vis = math.log10(max(peak / skip_threshold, 1.0))
    rpp = min(q["rpp_cap"], 20.0 * 10.0 ** (0.5 * vis))
    n_launch = rpp * area_px / max(float(alive.mean()) * float(in_frame.mean()), 1e-3)
    ring_full, box, margin = None, bx, 4
    if ringing:
        s3 = _ring_scales(ctx, seq, scouts, lamS, ctx.r_stop)
        if (s3 > 0).any():
            ring_full = np.zeros((n_wl, 3, ctx.nblades))
            g = s3 * np.sqrt(wl[lamS])[:, None, None]                 # s*sqrt(lambda) is nearly wavelength independent
            for c in range(3):
                for k in range(ctx.nblades):
                    if (s3[:, c, k] > 0).all():
                        ring_full[:, c, k] = np.interp(wl, wl[lamS], g[:, c, k]) / np.sqrt(wl)
            s_min = ring_full[ring_full > 0].min() if (ring_full > 0).any() else 0.0
            if s_min > 0:
                leak = 1.6 * V_LEAK / s_min                  # launch-plane margin that holds the shadow leakage
                box = (max(win[0], bx[0] - leak), min(win[1], bx[1] + leak), max(win[2], bx[2] - leak),
                       min(win[3], bx[3] + leak))
                n_launch *= (box[1] - box[0]) * (box[3] - box[2]) / a_box
                k_px = max((sx1 - sx0 + 2.0) / max(bx[1] - bx[0], 1e-9), (sy1 - sy0 + 2.0) / max(bx[3] - bx[2], 1e-9))
                margin = int(min(256, max(12, math.ceil(0.9 * k_px * leak) + 3)))      # px that hold the shadow leakage
            else:
                ring_full = None
    rec.update(status="kept", ringing=bool(ring_full is not None),
               ring_fringe_mm=float(1.0 / ring_full[ring_full > 0].mean()) if ring_full is not None else 0.0)
    return dict(rec=rec, seq=seq, box=box, n_launch=n_launch, ring=ring_full, ix=(sx0, sx1), iy=(sy0, sy1),
                margin=margin)


def _render_plan(ctx: _Ctx, plan: dict, n_launch: int, layer: np.ndarray, rgbw: np.ndarray, p_rgb: np.ndarray,
                 frame: _Frame, tent: bool, rng: np.random.Generator, smooth_rpp: float = 0.0,
                 smooth_bins: dict | None = None) -> None:
    m = plan["margin"]
    ix0 = max(0, int(math.floor(plan["ix"][0])) - m)
    ix1 = min(frame.width, int(math.ceil(plan["ix"][1])) + m + 2)
    iy0 = max(0, int(math.floor(plan["iy"][0])) - m)
    iy1 = min(frame.height, int(math.ceil(plan["iy"][1])) + m + 2)
    wb, hb = ix1 - ix0, iy1 - iy0
    if wb <= 0 or hb <= 0:
        return
    nthr = get_num_threads()
    n_chunks = 8 * nthr
    per_chunk = max(1, int(math.ceil(n_launch / n_chunks)))
    bufs = np.zeros((nthr, hb, wb, 3), dtype=np.float32)
    stats = np.zeros((n_chunks, 4))
    bx = plan["box"]
    total = n_chunks * per_chunk
    n_wl = rgbw.shape[0]
    scale_c = (bx[1] - bx[0]) * (bx[3] - bx[2]) * n_wl / total / p_rgb
    d = ctx.d
    _render(n_chunks, per_chunk, rng.random(), rng.random(), rng.random(), bx[0], bx[1], bx[2], bx[3],
            float(d[0]), float(d[1]), float(d[2]), plan["seq"][0], plan["seq"][1], ctx.L, ctx.I(), ctx.R(plan["ring"]),
            rgbw * scale_c[None, :], frame.hw, frame.hh, frame.pitch_x, frame.pitch_y, ix0, iy0, bool(tent), bufs, stats)
    buf = bufs.sum(axis=0, dtype=np.float64)
    rpp = total / max(plan["rec"].get("area_px", 1.0), 1.0)
    if smooth_rpp > 0.0 and rpp < smooth_rpp:
        sig = SMOOTH_SIGMA_PX * math.sqrt(smooth_rpp / rpp - 1.0)
        plan["rec"]["smooth_sigma_px"] = sig
        if smooth_bins is not None:                     # draft: blurred later with every path of a similar sigma
            b = int(round(math.log(sig) / math.log(SMOOTH_BIN_RATIO)))
            if b not in smooth_bins:
                smooth_bins[b] = np.zeros_like(layer)
            smooth_bins[b][iy0:iy1, ix0:ix1, :] += buf
            return _plan_stats(plan, total, stats)
        from scipy import ndimage
        buf = ndimage.gaussian_filter(buf, (sig, sig, 0.0), mode="constant")   # energy that leaves the box is <1 % (margin)
    layer[iy0:iy1, ix0:ix1, :] += buf
    _plan_stats(plan, total, stats)


def _plan_stats(plan, total, stats):
    plan["rec"]["rays_launched"] = int(total)
    e_rgb = stats[:, :3].sum(axis=0)
    plan["rec"]["energy_rgb_traced"] = e_rgb
    plan["rec"]["energy_rel"] = float(e_rgb @ oe.REC709_LUMA)           # luminance-weighted energy relative to the primary


def render_paths(lens: oe.LensSystem, d_cam, width: int, height: int, f_number: float, pairs: list,
                 n_wavelengths: int = 31, rays_per_pair: float | None = None, seed: int = 0, *, quality: str = "hero",
                 ringing: bool = True, skip_threshold: float = 1e-9, splat: str = "tent",
                 wavelengths_nm=None) -> tuple[np.ndarray, dict]:
    """Render the listed paths ((i, j) ghost pairs; None = the primary image) -> (layer float32 HxWx3, info).

    ``wavelengths_nm`` overrides the default 400-700 nm grid (monochromatic validation runs)."""
    t_start = time.perf_counter()
    q = _QUALITY[quality]
    ringing = ringing and q.get("ringing", True)
    d = np.asarray(d_cam, float)
    d = d / np.linalg.norm(d)
    if d[2] <= 0:
        raise ValueError("d_cam must travel towards the sensor (+z)")
    wl = np.linspace(400.0, 700.0, n_wavelengths) if wavelengths_nm is None else np.asarray(wavelengths_nm, float)
    n_wavelengths = len(wl)
    rgbw = oe.spectral_rgb_weights(wl)
    r_stop = lens.stop_radius_for(f_number)
    ctx = _Ctx(lens, d, wl, r_stop)
    frame = _Frame(lens, width, height)
    p_lam = primary_power(lens, d, wl, n_rays=q["n_norm"], f_number=f_number)
    p_rgb = rgbw.T @ p_lam
    win = _front_window(lens, d)
    budget = (rays_per_pair if rays_per_pair is not None else q["rays_per_pair"]) * len(pairs)
    lamS = np.array(sorted({int(round(f * (n_wavelengths - 1))) for f in (0.1, 0.3, 0.5, 0.7, 0.9)}))
    band = np.argmin(np.abs(np.arange(n_wavelengths)[:, None] - lamS[None, :]), axis=1)
    band_w = np.stack([rgbw[band == i].sum(axis=0) for i in range(len(lamS))])      # (n_samples, 3)
    rng = np.random.default_rng(seed)
    layer = np.zeros((height, width, 3), dtype=np.float64)
    info: dict[str, Any] = {"paths": [], "primary_power_per_wl": p_lam, "r_stop_mm": r_stop,
                            "iris_curvature": ctx.kappa, "wavelengths_nm": wl}
    t0 = time.perf_counter()
    plans = []
    for pair in pairs:
        res = _plan_path(ctx, pair, win, rng, q, frame, wl, lamS, band_w, p_rgb, ringing, skip_threshold, n_wavelengths)
        if "rec" in res:
            plans.append(res)
            info["paths"].append(res["rec"])
        else:
            info["paths"].append(res)
    info["t_scout_s"] = time.perf_counter() - t0
    tot = sum(p["n_launch"] for p in plans)
    scale = (budget / tot if rays_per_pair is not None else min(1.0, budget / tot)) if tot > 0 else 1.0
    t0 = time.perf_counter()
    bins = {} if q.get("smooth_binned") else None
    for p in plans:
        _render_plan(ctx, p, int(max(2.0e4, p["n_launch"] * scale)), layer, rgbw, p_rgb, frame, splat == "tent", rng,
                     q.get("smooth_rpp", 0.0), bins)
    if bins:
        from scipy import ndimage
        for b, acc in bins.items():
            sig = SMOOTH_BIN_RATIO ** b
            layer += ndimage.gaussian_filter(acc, (sig, sig, 0.0), mode="constant")
    info["t_render_s"] = time.perf_counter() - t0
    info["total_s"] = time.perf_counter() - t_start
    st = [r.get("status") for r in info["paths"]]
    info.update(n_paths=len(pairs), n_kept=st.count("kept"), n_skipped=st.count("skipped"), n_dead=st.count("dead"),
                rays_total=int(sum(p["rec"].get("rays_launched", 0) for p in plans)),
                skipped_energy_rel=float(sum(r.get("energy_in_frame_rel", 0.0) for r in info["paths"]
                                             if r.get("status") == "skipped")))
    # spectral -> linear Rec.709 has negative lobes: narrow-band / strongly dispersed light gives small out-of-gamut negative
    # channel values. They are kept (clipping would add energy); the sum is reported so the caller can clamp after compositing.
    info["out_of_gamut_negative_sum"] = np.minimum(layer, 0.0).sum(axis=(0, 1))
    return layer.astype(np.float32), info


def render_ghost_layer(lens: oe.LensSystem, d_cam, width: int, height: int, f_number: float, n_wavelengths: int = 31,
                       rays_per_pair: float | None = None, seed: int = 0, *, quality: str = "hero", ringing: bool = True,
                       skip_threshold: float = 1e-9, splat: str = "tent", return_info: bool = False):
    """Ghost transfer layer (height, width, 3) float32 for light travelling along ``d_cam`` (camera frame).

    Normalisation: the primary (in-focus) image of the same source has total energy (1, 1, 1); each pixel holds the
    ghost energy relative to that. All 136 two-bounce paths (12 lens + 4 stack surfaces, sensor mirror) are enumerated;
    paths whose peak irradiance is below ``skip_threshold`` (energy fraction per pixel) are skipped and reported in
    ``info`` (return_info=True). ``rays_per_pair``: if given, the total budget is rays_per_pair x (number of paths),
    distributed over the kept paths by visibility x footprint area; if None, the ``quality`` preset caps the budget.
    """
    layer, info = render_paths(lens, d_cam, width, height, f_number, oe.all_ghost_pairs(lens), n_wavelengths,
                               rays_per_pair, seed, quality=quality, ringing=ringing, skip_threshold=skip_threshold,
                               splat=splat)
    return (layer, info) if return_info else layer


def render_primary_layer(lens: oe.LensSystem, d_cam, width: int, height: int, f_number: float, n_wavelengths: int = 31,
                         rays: float = 2.0e6, seed: int = 0, ringing: bool = False) -> tuple[np.ndarray, dict]:
    """Primary (in-focus) image through the same chain: total energy (1, 1, 1). For tests and the ringing validation."""
    return render_paths(lens, d_cam, width, height, f_number, [None], n_wavelengths, rays, seed, ringing=ringing)
