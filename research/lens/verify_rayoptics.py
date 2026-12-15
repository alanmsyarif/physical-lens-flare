#!/usr/bin/env python3
"""Independent check of prescription.json with rayoptics (not the project's optics_engine).

Run from the repo root:
    research\\.venv-rayoptics\\Scripts\\python.exe -I research\\lens\\verify_rayoptics.py [--write]
--write stores the key numbers in prescription.json under "rayoptics".
"""
import json
import pathlib
import sys

import numpy as np
import opticalglass
import opticalglass.opticalmedium as om
import rayoptics
import rayoptics.raytr.trace as rtrace
from opticalglass.modelglass import ModelGlass
from scipy.optimize import root
from rayoptics.environment import FieldSpec, OpticalModel, PupilSpec, WvlSpec
from rayoptics.parax.thirdorder import compute_third_order
from rayoptics.raytr.opticalspec import Field

JSON = pathlib.Path(__file__).resolve().parent / "prescription.json"
DOC = json.loads(JSON.read_text(encoding="utf-8"))
SURF = DOC["surfaces"]
WVL = 587.5618
F_NOM, FNO_NOM, BFL_NOM, L_NOM = (DOC["stated"][k] for k in ("f_mm", "f_number", "back_focus_S_mm", "total_length_L_mm"))
ISTOP = next(j for j, s in enumerate(SURF) if s["is_stop"])
R_STOP = SURF[ISTOP]["semi_diam_mm"]
SD = np.array([s["semi_diam_mm"] for s in SURF])
NAMES = [s["label"].split("_")[0] for s in SURF]
pct = lambda a, b: 100.0 * (a - b) / b


class Sellmeier(om.OpticalMedium):
    def __init__(self, name, sell):
        self._n, self.B, self.C = name, [sell[k] for k in ("B1", "B2", "B3")], [sell[k] for k in ("C1", "C2", "C3")]

    def name(self): return self._n
    def catalog_name(self): return "SCHOTT"
    def get_wl_range(self): return (310.0, 2500.0)
    def meas_rindex(self, wvl): return self.rindex(wvl)

    def calc_rindex(self, wl_nm):
        l2 = (np.asarray(wl_nm) / 1000.0) ** 2
        return np.sqrt(1.0 + sum(b * l2 / (l2 - c) for b, c in zip(self.B, self.C)))


def build(variant, shift=0.0, bfl=None, epd=F_NOM / FNO_NOM):
    """variant 'patent' (nd/vd of the patent, Buchdahl model) or 'catalogue' (SCHOTT Sellmeier). shift = stop move, mm."""
    opm = OpticalModel(do_raytrace_update=True)
    opm.radius_mode = True
    sm, osp = opm["seq_model"], opm["optical_spec"]
    opm.system_spec.dimensions = "mm"
    osp["pupil"] = PupilSpec(osp, key=["object", "epd"], value=epd)
    osp["fov"] = FieldSpec(osp, key=["object", "angle"], value=23.0, flds=[0.0, 0.7, 1.0], is_relative=True)
    osp["wvls"] = WvlSpec([(486.1327, 0.5), (587.5618, 1.0), (656.2725, 0.5)], ref_wl=1)
    sm.gaps[0].thi = 1e10
    for j, s in enumerate(SURF):
        t = s["t_mm"] + shift * ((j + 1 < len(SURF) and SURF[j + 1]["is_stop"]) - s["is_stop"])
        if j == len(SURF) - 1 and bfl is not None:
            t = bfl
        row = [s["R_mm"] or 0.0, t]
        if s["glass_catalog_name"] != "AIR":
            row.append(ModelGlass(s["patent_nd"], s["patent_vd"], s["glass_catalog_name"]) if variant == "patent"
                       else Sellmeier(s["glass_catalog_name"], s["sellmeier"]))
        sm.add_surface(row)
        if s["is_stop"]:
            stop = sm.cur_surface
    sm.set_stop(stop)
    opm.update_model()
    return opm, stop


def first_order(opm, si):
    pd_ = opm["analysis_results"]["parax_data"]
    f = pd_.fod
    m = f.enp_radius / abs(pd_.ax_ray[si][0])               # entrance-pupil radius / stop radius
    return dict(efl=f.efl, bfl=f.bfl, enp_dist=f.enp_dist, enp_r=f.enp_radius,
                exp_dist=f.exp_dist, exp_r=f.exp_radius, fno_json_stop=f.efl / (2 * m * R_STOP))


def make(variant):
    """Model with the image plane exactly at the paraxial focus of this variant."""
    f = first_order(*build(variant))
    return build(variant, bfl=f["bfl"], epd=f["efl"] / FNO_NOM)


def field(theta):
    f = Field()
    f.x, f.y = 0.0, theta / 23.0                            # the field spec is relative (1.0 = 23 deg)
    return f


def aimed(opm, si, theta, xy):
    """Real ray through point xy of the stop plane -> (intercepts S1..S12+STOP, image intercept, exit direction),
    or None if no real ray reaches that point (miss / TIR).  Own Newton aiming: iterate_ray() does not converge for
    off-axis stop targets at 23 deg."""
    f, xy = field(theta), np.asarray(xy, dtype=float)
    pd_ = opm["analysis_results"]["parax_data"]
    m = pd_.fod.enp_radius / abs(pd_.ax_ray[si][0])                       # stop -> entrance pupil magnification

    def trace(a):
        ray = rtrace.trace_base(opm, np.asarray(a), f, WVL, pupil_type="aim pt", apply_vignetting=False)[0]
        return np.array([seg[0] for seg in ray]), ray[-1][1]

    def miss(a):                                                       # residual on the stop plane; big if the ray fails
        try:
            return trace(a)[0][si][:2] - xy
        except Exception:
            return np.full(2, 1e3)

    try:
        chief = rtrace.iterate_ray(opm, si, np.zeros(2), f, WVL)[0]
        sol = root(miss, chief + m * xy, method="hybr", tol=1e-9, options={"factor": 0.1})
        pts, d = trace(sol.x)
    except Exception:
        return None
    if np.hypot(*(pts[si][:2] - xy)) > 1e-5:                              # solver failed: no real ray
        return None
    return pts[1:len(SURF) + 1], pts[-1], d


def main(write):
    out = {}
    print(f"rayoptics {rayoptics.__version__}, opticalglass {opticalglass.__version__}, numpy {np.__version__}")
    print(f"prescription: {JSON}  ({DOC['name']})\n")

    # ---- 1. first-order data ---------------------------------------------------------------------------------
    models = {v: make(v) for v in ("patent", "catalogue")}
    fo = {v: first_order(*models[v]) for v in models}
    gl = ModelGlass(SURF[0]["patent_nd"], SURF[0]["patent_vd"], "x")
    print(f"[0] GLASS MAP (nd, vd from the Sellmeier medium class used here; mismatch = catalogue - patent)")
    print(f"    ModelGlass d-line check: n(587.5618) = {float(gl.rindex(WVL)):.6f} vs patent nd {SURF[0]['patent_nd']}")
    for s_ in SURF:
        if s_["glass_catalog_name"] == "AIR":
            continue
        g = Sellmeier(s_["glass_catalog_name"], s_["sellmeier"])
        nd, nf, nc = (float(g.rindex(w)) for w in (WVL, 486.1327, 656.2725))
        vd = (nd - 1) / (nf - nc)
        print(f"    {NAMES[SURF.index(s_)]:4s} {s_['glass_catalog_name']:8s} nd {nd:.5f} vd {vd:5.2f} | patent {s_['patent_nd']:.5f} / {s_['patent_vd']:4.1f}"
              f" | dnd {nd - s_['patent_nd']:+.5f} dvd {vd - s_['patent_vd']:+.2f}"
              f" | JSON consistent: {abs(nd - s_['nd']) < 2e-6 and abs(vd - s_['vd']) < 0.01}")
    length = sum(s["t_mm"] for s in SURF[:-1])
    print("\n[1] FIRST ORDER, 587.5618 nm, paraxial (rayoptics).  stated = patent value x50")
    print(f"    {'':26s}{'EFL mm':>9s}{'BFL mm':>9s}{'F/# (JSON stop)':>17s}{'L mm':>8s}")
    print(f"    {'stated (patent x50)':26s}{F_NOM:9.4f}{BFL_NOM:9.4f}{FNO_NOM:17.4f}{L_NOM:8.3f}")
    for v, lab in (("patent", "rayoptics, patent nd/vd"), ("catalogue", "rayoptics, SCHOTT Sellmeier")):
        o = fo[v]
        print(f"    {lab:26s}{o['efl']:9.4f}{o['bfl']:9.4f}{o['fno_json_stop']:17.4f}{length:8.3f}")
        print(f"    {'  error vs stated [%]':26s}{pct(o['efl'], F_NOM):+9.3f}{pct(o['bfl'], BFL_NOM):+9.3f}"
              f"{pct(o['fno_json_stop'], FNO_NOM):+17.3f}{pct(length, L_NOM):+8.3f}")
    print(f"    JSON last t_mm = {SURF[-1]['t_mm']} vs rayoptics catalogue BFL {fo['catalogue']['bfl']:.4f} "
          f"(diff {SURF[-1]['t_mm'] - fo['catalogue']['bfl']:+.4f} mm)")
    print(f"    F/# column = EFL / (2 * pupil magnification * JSON stop radius {R_STOP} mm)")
    print("\n[2] PUPILS (distances in mm; ENP from S1 vertex, positive = inside the lens; EXP from S12 vertex)")
    for v in fo:
        o = fo[v]
        print(f"    {v:10s} ENP dist {o['enp_dist']:7.3f} r {o['enp_r']:7.3f} | EXP dist {o['exp_dist']:8.3f} r {o['exp_r']:7.3f}")
    zp = (0.1428 - 0.0270) / 0.2314
    print(f"    patent first/second-set Seidel sums give ENP = (B-II)/A = {zp:.4f} f = {zp * F_NOM:.2f} mm; "
          f"rayoptics patent-glass ENP = {fo['patent']['enp_dist']:.2f} mm ({pct(fo['patent']['enp_dist'], zp * F_NOM):+.2f} %)")
    out["first_order"] = {v: {k: round(x, 4) for k, x in o.items()} for v, o in fo.items()}
    out["error_pct_vs_stated"] = {v: {"efl": round(pct(o["efl"], F_NOM), 3), "bfl": round(pct(o["bfl"], BFL_NOM), 3),
                                      "f_number": round(pct(o["fno_json_stop"], FNO_NOM), 3)} for v, o in fo.items()}

    # ---- 3. stop position from the patent's Seidel sums ------------------------------------------------------
    print("\n[3] STOP POSITION from patent Example 1 Seidel sums (normalisation-free ratios, patent glasses)")
    pat = dict(I=0.2314, II=0.0270, III=(0.0360 - 0.0854) / 2, IV=0.1101, V=0.2718)   # 3III+IV=0.0360, III+IV=0.0854
    inv = lambda s: np.array([s["IV"] / s["III"], s["II"] ** 2 / (s["I"] * s["III"]), s["II"] * s["V"] / s["III"] ** 2])
    z_json = sum(s["t_mm"] for s in SURF[:ISTOP]) / F_NOM
    zs = z_json + np.arange(-0.010, 0.0101, 0.002)
    rows = []
    for z in zs:
        o, _ = build("patent", shift=(z - z_json) * F_NOM)
        d = compute_third_order(o).loc["sum"]
        s = dict(I=d["S-I"], II=d["S-II"], III=d["S-III"], IV=d["S-IV"], V=d["S-V"])
        rows.append(inv(s))
    rows = np.array(rows)
    names = ("IV/III", "II^2/(I*III)", "II*V/III^2")
    zfit = []
    for j, nm in enumerate(names):
        x = rows[:, j]
        o_ = np.argsort(x)
        zfit.append(float(np.interp(inv(pat)[j], x[o_], zs[o_])))
        print(f"    {nm:13s} patent {inv(pat)[j]:9.4f}  rayoptics at JSON stop {rows[len(zs) // 2, j]:9.4f}  -> fitted stop z = {zfit[-1]:.4f} f")
    print(f"    JSON stop z = {z_json:.4f} f ({z_json * F_NOM:.2f} mm from S1); mean fit {np.mean(zfit):.4f} f, "
          f"spread {np.ptp(zfit):.4f} f; |JSON - fit| = {abs(z_json - np.mean(zfit)) * F_NOM:.2f} mm")
    out["stop_z_fit_f"] = [round(z, 4) for z in zfit]

    # ---- 4. real-ray sanity against patent FIG. 2 (values read from the figure by eye, +-0.0005 f) -------------
    print("\n[4] REAL RAYS vs patent FIG. 2 (patent glasses, JSON stop; aberrations in units of f)")
    opm, si = models["patent"]
    efl = fo["patent"]["efl"]
    f0 = field(0.0)
    for rel, nm, fig in ((1.0, "F/1.4", "+0.0093"), (0.7071, "F/2  ", "-0.0036")):
        pk, _ = rtrace.trace_ray(opm, [0.0, rel], f0, WVL, check_apertures=False)
        p, d = pk[0][-1][0], pk[0][-1][1]
        la = -p[1] / (d[1] / d[2])
        print(f"    longitudinal spherical aberration {nm}: {la / efl:+.4f}   (FIG. 2: {fig})")
    dist = {th: 100 * (aimed(opm, si, th, (0.0, 0.0))[1][1] / (efl * np.tan(np.radians(th))) - 1) for th in (16.0, 23.0)}
    print(f"    distortion 16 deg {dist[16.0]:+.2f} %, 23 deg {dist[23.0]:+.2f} %   (FIG. 2: about -1.1 %, -1.95 %)")
    fd, sd, td = (np.array(a) for a in rtrace.trace_astigmatism_curve(opm, num_points=47))
    for th, fig in ((16.0, "S ~ T ~ -0.002"), (23.0, "S ~ +0.002, T ~ -0.0095")):
        print(f"    astigmatism {th:4.1f} deg: S {np.interp(th, fd, sd) / efl:+.4f}  T {np.interp(th, fd, td) / efl:+.4f}   (FIG. 2: {fig})")
    out["fig2_check"] = {"distortion_pct_16_23": [round(dist[16.0], 3), round(dist[23.0], 3)]}

    # ---- 5. clear apertures ----------------------------------------------------------------------------------
    print("\n[5] CLEAR APERTURES (catalogue glasses; real rays aimed at points of the stop plane, stop radius = JSON)")
    opm, si = models["catalogue"]
    g = np.linspace(-1, 1, 21)
    grid = [(R_STOP * x, R_STOP * y) for x in g for y in g if x * x + y * y <= 1]
    rim = [(R_STOP * np.cos(a), R_STOP * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]

    def radii(th, p):
        r = aimed(opm, si, th, p)
        return None if r is None else np.hypot(r[0][:, 0], r[0][:, 1])

    ax = np.max([radii(0.0, p) for p in rim], axis=0)                 # on-axis rays from the stop edge
    print(f"    {'surface':8s}{'|R| mm':>9s}{'SD JSON':>9s}{'FIG.1':>7s}{'on-axis':>9s}{'margin':>8s}")
    print(f"    {'':8s}{'':9s}{'':9s}{'':7s}{'rim ray':>9s}{'[%]':>8s}")
    for j, s_ in enumerate(SURF):
        r = "plane" if s_["R_mm"] is None else f"{abs(s_['R_mm']):.2f}"
        fg = "" if s_["semi_diam_fig1_mm"] is None else f"{s_['semi_diam_fig1_mm']:.1f}"
        print(f"    {NAMES[j]:8s}{r:>9s}{SD[j]:9.2f}{fg:>7s}{ax[j]:9.2f}{pct(SD[j], ax[j]):+8.1f}")
    print(f"    on-axis f/1.4 beam clipped nowhere: {bool(np.all(SD + 1e-4 >= ax))};  surfaces cleared by < 3 %: "
          f"{[NAMES[j] for j in range(len(SD)) if j != ISTOP and pct(SD[j], ax[j]) < 3]}")
    # edge thickness of each element at the JSON semi-diameters (sag formula)
    sag = lambda R, h: 0.0 if R is None else R * (1 - np.sqrt(1 - (h / R) ** 2))
    thin = []
    for j, s_ in enumerate(SURF[:-1]):
        if s_["glass_catalog_name"] == "AIR":
            continue
        nxt = SURF[j + 1]
        hs = [h for h in (min(SD[j], SD[j + 1]), max(SD[j], SD[j + 1]))
              if h < min(abs(s_["R_mm"]), abs(nxt["R_mm"] or 1e9))]
        thin.append((min(s_["t_mm"] + sag(nxt["R_mm"], h) - sag(s_["R_mm"], h) for h in hs), NAMES[j]))
    print("    edge thickness of each element at its semi-diameters, mm: " + ", ".join(f"{n} {t:.2f}" for t, n in thin) +
          f"   (min {min(thin)[0]:.2f}, must be > 0)")
    # vignetting: share of the stop area whose real ray exists and passes every JSON semi-diameter
    vig, reach, first = {}, {}, {}
    for th in (0.0, 8.0, 16.0, 23.0):
        rr = [radii(th, p) for p in grid]
        reach[th] = np.mean([r is not None for r in rr])
        vig[th] = np.mean([r is not None and np.all(r <= SD + 1e-4) for r in rr])
        first[th] = {}
        for r in rr:
            if r is None or np.all(r <= SD + 1e-4):
                continue
            n_ = NAMES[int(np.argmax(r > SD + 1e-4))]
            first[th][n_] = first[th].get(n_, 0) + 1
    print("    geometric transmission of the f/1.4 beam (stop-area share, cos^4 not included): " +
          ", ".join(f"{th:.0f} deg {v:.3f} ({-np.log2(v):.2f} stops)" for th, v in vig.items()))
    print("    share of stop points that have any real ray (no TIR / miss): " +
          ", ".join(f"{th:.0f} deg {v:.3f}" for th, v in reach.items()))
    print(f"    surfaces that clip first at 23 deg (stop-grid points blocked): {first[23.0]}")
    low = max(r[0] for r in (radii(23.0, p) for p in rim) if r is not None)
    print(f"    an unvignetted 23 deg field would need S1 semi-diameter {low:.1f} mm (FIG. 1 draws 19.2): vignetted by design")
    # real-ray F-number of the stop-limited beam
    d = aimed(opm, si, 0.0, (0.0, R_STOP))[2]
    lo, hi = 10.5, R_STOP
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if abs(aimed(opm, si, 0.0, (0.0, mid))[2][1]) < 1 / (2 * FNO_NOM) else (lo, mid)
    print(f"    real marginal ray from stop edge: sin u' = {abs(d[1]):.4f} (1/(2 sin u') = {1 / (2 * abs(d[1])):.3f}); "
          f"stop radius giving sine-F/1.4 = {0.5 * (lo + hi):.2f} mm")
    out["clear_aperture"] = {"on_axis_rim_ray_mm": [round(x, 2) for x in ax],
                             "geometric_transmission": {f"{th:.0f}deg": round(v, 3) for th, v in vig.items()},
                             "stop_radius_sine_F1.4_mm": round(0.5 * (lo + hi), 2)}
    if write:
        DOC["rayoptics"] = {"versions": f"rayoptics {rayoptics.__version__}, opticalglass {opticalglass.__version__}",
                            "script": "verify_rayoptics.py", **out}
        JSON.write_text(json.dumps(DOC, indent=1) + "\n", encoding="utf-8")
        print(f"\nwrote 'rayoptics' block to {JSON}")


if __name__ == "__main__":
    main("--write" in sys.argv)
