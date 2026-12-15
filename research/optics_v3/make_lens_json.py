#!/usr/bin/env python3
"""Write src/physical_lens_flare/data/us3560079_ex1.json: patent prescription + designed AR coatings + digital sensor stack.

Everything that is not in the patent is derived here and recorded in the JSON:
 * Lens AR coatings: for every air-glass surface the FEWEST layers (2..5, materials MgF2/SiO2/Al2O3/ZrO2/TiO2 with
   dispersive indices) that meet an industrial spec on that surface's own substrate index:
   R_mean(420-680 nm) <= 0.30 % at 0 deg and <= 0.80 % at 35 deg (air-side incidence). No colour targets.
 * IR-cut interference filter: short-wave-pass TiO2/SiO2 stack on N-BK7, thicknesses optimised for low visible ripple and
   a reflectance edge near 660 nm at normal incidence (it blue-shifts at oblique incidence through the TMM).
 * Sensor stack (see 'sensor_stack' in the JSON for the sources) and a paraxial refocus of the last air gap.
Run:  python research/optics_v3/make_lens_json.py        (needs numpy, scipy)
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import sys

import numpy as np
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from physical_lens_flare import optics_engine as oe  # noqa: E402

LAM = np.arange(400.0, 701.0, 5.0)


def mat_n(name: str, lam: np.ndarray) -> np.ndarray:
    a, b = oe.THIN_FILM_MATERIALS[name]
    return a + b / (lam * 1e-3) ** 2


def r_unpol(n_sub, mats, d_nm, lam, theta_deg, n_inc=1.0):
    """Vectorised TMM, unpolarised R on a (len(lam), len(theta)) grid. Layers listed from the incidence side."""
    lam = np.asarray(lam, float)[:, None]
    th = np.radians(np.asarray(theta_deg, float))[None, :]
    S2 = (n_inc * np.sin(th)) ** 2
    ns = np.broadcast_to(np.asarray(n_sub, float).reshape(-1, 1) if np.ndim(n_sub) else n_sub, (lam.shape[0], 1))
    cos_s = np.sqrt(1.0 - S2 / ns ** 2 + 0j)
    cos_0 = np.cos(th) + 0j
    out = 0.0
    shape = (lam.shape[0], th.shape[1])
    for pol in ("s", "p"):
        M = [np.ones(shape, complex), np.zeros(shape, complex), np.zeros(shape, complex), np.ones(shape, complex)]
        for m, d in zip(mats, d_nm):
            nk = mat_n(m, lam[:, 0])[:, None] if isinstance(m, str) else np.full((lam.shape[0], 1), float(m))
            ck = np.sqrt(1.0 - S2 / nk ** 2 + 0j)
            delta = 2 * np.pi * nk * d * ck / lam
            eta = nk * ck if pol == "s" else nk / ck
            c, s = np.cos(delta), np.sin(delta)
            a01, a10 = 1j * s / eta, 1j * eta * s
            M = [M[0] * c + M[1] * a10, M[0] * a01 + M[1] * c, M[2] * c + M[3] * a10, M[2] * a01 + M[3] * c]
        e0 = n_inc * cos_0 if pol == "s" else n_inc / cos_0
        es = ns * cos_s if pol == "s" else ns / cos_s
        num = e0 * M[0] + e0 * es * M[1] - M[2] - es * M[3]
        den = e0 * M[0] + e0 * es * M[1] + M[2] + es * M[3]
        out = out + 0.5 * np.abs(num / den) ** 2
    return np.clip(out, 0.0, 1.0)


def design_ar(n_sub_550: float, glass: str, rng):
    """Fewest-layer AR meeting the spec on this substrate. Returns dict(layers, stats)."""
    lam = np.arange(420.0, 681.0, 10.0)
    ns = oe.refractive_index(glass, lam)
    th = np.array([0.0, 20.0, 35.0, 50.0])
    wts = np.array([1.0, 1.0, 0.7, 0.2])[None, :]
    mats_all = ["MgF2", "SiO2", "Al2O3", "ZrO2", "TiO2"]
    best_overall = None
    for nl in (2, 3, 4, 5):
        seqs = [s for s in itertools.product(mats_all, repeat=nl)
                if s[0] == "MgF2" and all(a != b for a, b in zip(s, s[1:])) and s[-1] in ("Al2O3", "ZrO2", "SiO2")]
        best = None
        for seq in seqs:
            for trial in range(2):
                d0 = rng.uniform(25, 120, nl)

                def res(d, seq=seq):
                    return (np.sqrt(wts) * r_unpol(ns[:, None], seq, d, lam, th)).ravel() * 30.0
                try:
                    sol = least_squares(res, d0, bounds=(8.0, 220.0), max_nfev=60)
                except Exception:
                    continue
                if best is None or sol.cost < best[0]:
                    best = (sol.cost, seq, sol.x)
        cost, seq, d = best
        lam_f = np.arange(420.0, 681.0, 5.0)
        nsf = oe.refractive_index(glass, lam_f)
        r0 = r_unpol(nsf[:, None], seq, d, lam_f, [0.0]).mean()
        r35 = r_unpol(nsf[:, None], seq, d, lam_f, [35.0]).mean()
        cand = {"seq": seq, "d": d, "r0": r0, "r35": r35, "nl": nl}
        best_overall = cand
        if r0 <= 0.0030 and r35 <= 0.0080:
            break
    c = best_overall
    return {"layers": [[m, round(float(x), 2)] for m, x in zip(c["seq"], c["d"])],
            "r_mean_0deg_pct": round(100 * c["r0"], 3), "r_mean_35deg_pct": round(100 * c["r35"], 3), "n_layers": c["nl"]}


def design_ir_cut(rng):
    """TiO2/SiO2 short-wave-pass stack on N-BK7 (incident from air). Edge ~660 nm at 0 deg."""
    ns_bk7 = lambda lam: oe.refractive_index("N-BK7", lam)  # noqa: E731
    lam = np.arange(400.0, 1001.0, 4.0)
    nsub = ns_bk7(lam)[:, None]
    n_pairs = 15
    lam0 = 760.0
    nH, nL = mat_n("TiO2", np.array([lam0]))[0], mat_n("SiO2", np.array([lam0]))[0]
    seq = ["SiO2"] + ["TiO2", "SiO2"] * n_pairs                       # air | L (H L)^N | substrate
    d0 = np.array([0.25 * lam0 / (nL if m == "SiO2" else nH) for m in seq])
    vis = (lam >= 420) & (lam <= 630)
    ir = lam >= 690
    th = np.array([0.0, 20.0])

    def res(d):
        R = r_unpol(nsub, seq, d, lam, th)
        r_vis = R[vis] - 0.004
        r_ir = (R[ir][:, 0] - 0.97)
        return np.concatenate([r_vis.ravel() * 3.0, r_ir * 1.0])
    best = None
    for k in range(3):
        d_start = d0 * (1 + 0.05 * rng.standard_normal(d0.shape)) if k else d0.copy()
        sol = least_squares(res, d_start, bounds=(10.0, 400.0), max_nfev=400)
        if best is None or sol.cost < best.cost:
            best = sol
    d = best.x
    R0 = r_unpol(nsub, seq, d, lam, [0.0, 25.0])
    edge = lambda col: float(lam[np.argmax((R0[:, col] > 0.5) & (lam > 550.0))])  # noqa: E731
    stats = {
        "n_layers": len(seq), "total_thickness_um": round(float(d.sum()) / 1000, 2),
        "R_mean_420_630_pct_0deg": round(100 * float(R0[vis, 0].mean()), 3),
        "R_max_420_630_pct_0deg": round(100 * float(R0[vis, 0].max()), 3),
        "R_mean_420_630_pct_25deg": round(100 * float(R0[vis, 1].mean()), 3),
        "R_min_690_1000_pct_0deg": round(100 * float(R0[ir, 0].min()), 2),
        "edge_R50_nm_0deg": edge(0),
        "edge_R50_nm_25deg": edge(1),
    }
    return {"layers": [[m, round(float(x), 2)] for m, x in zip(seq, d)], **stats}


def main() -> None:
    rng = np.random.default_rng(20260101)
    pres = json.loads((ROOT / "research/lens/prescription.json").read_text(encoding="utf-8"))
    surfaces = pres["surfaces"]
    coatings: dict[str, dict] = {}

    # ---- lens AR coatings: air-glass surfaces only; cemented interfaces and the stop stay uncoated -----------------
    for e in surfaces:
        e["group"] = "lens"
        e["coating"] = "none"
    for k, e in enumerate(surfaces):
        if e["is_stop"]:
            continue
        before = surfaces[k - 1]["glass_engine_key"] if k > 0 else "AIR"
        # the stop sits in air: for the surface after the stop the medium before is air
        if before == "AIR" and e["glass_engine_key"] == "AIR":
            continue
        if before != "AIR" and e["glass_engine_key"] != "AIR":
            e["coating"] = "none"          # cemented glass-glass interface: uncoated
            continue
        glass = e["glass_engine_key"] if e["glass_engine_key"] != "AIR" else before
        key = f"AR_{e['label']}"
        n_s = float(oe.refractive_index(glass, 550.0))
        if key not in coatings:
            coatings[key] = design_ar(n_s, glass, rng)
            coatings[key]["substrate"] = glass
            coatings[key]["n_substrate_550"] = round(n_s, 4)
        e["coating"] = key
        print(key, glass, coatings[key])

    # ---- sensor stack ------------------------------------------------------------------------------------------------
    coatings["IRCUT_SWP"] = design_ir_cut(rng)
    coatings["IRCUT_SWP"]["substrate"] = "N-BK7"
    print("IRCUT", {k: v for k, v in coatings["IRCUT_SWP"].items() if k != "layers"})
    coatings["AR_STACK_BK7"] = design_ar(float(oe.refractive_index("N-BK7", 550.0)), "N-BK7", rng)
    coatings["AR_STACK_BK7"]["substrate"] = "N-BK7"
    print("AR_STACK_BK7", coatings["AR_STACK_BK7"])

    bk7 = list(oe.SCHOTT_GLASSES["N-BK7"])
    sell = dict(zip(("B1", "B2", "B3", "C1", "C2", "C3"), bk7))
    air = dict(zip(("B1", "B2", "B3", "C1", "C2", "C3"), (0.0,) * 6))

    def stack_entry(label, t, glass_key, coating, semi=30.0):
        return {"R_mm": None, "t_mm": t, "glass_catalog_name": glass_key, "glass_engine_key": glass_key,
                "sellmeier": sell if glass_key == "N-BK7" else air, "semi_diam_mm": semi, "is_stop": False,
                "label": label, "group": "stack", "coating": coating}
    t_f, gap_fc, t_c, cavity = 1.2, 0.5, 0.8, 0.4          # IR-cut filter glass, filter-cover gap, cover window, cavity
    stack = [
        stack_entry("S13_IRCUT_front", t_f, "N-BK7", "IRCUT_SWP"),
        stack_entry("S14_IRCUT_rear", gap_fc, "AIR", "AR_STACK_BK7"),
        stack_entry("S15_COVER_front", t_c, "N-BK7", "AR_STACK_BK7"),
        stack_entry("S16_COVER_rear", cavity, "AIR", "AR_STACK_BK7"),
    ]
    sensor = {"R_mm": None, "t_mm": 0.0, "glass_catalog_name": "AIR", "glass_engine_key": "AIR", "sellmeier": air,
              "semi_diam_mm": 30.0, "is_stop": False, "is_sensor": True, "reflectance": 0.05, "label": "SENSOR",
              "group": "sensor", "coating": "none"}
    patent_last_gap = float(surfaces[-1]["t_mm"])
    surfaces = surfaces + stack + [sensor]

    # ---- refocus the last lens-to-stack air gap so the paraxial (d-line) focus sits on the sensor plane --------------
    doc = {
        "name": "Nippon Kogaku modified Gauss 50 mm f/1.4 (US 3,560,079 Ex. 1, x50) + full-frame sensor stack",
        "units": "mm", "reference_wavelength_nm": 587.5618,
        "conventions": pres["conventions"] + " Entries with group 'stack' are plane-parallel; the final entry "
                       "(is_sensor) is the sensor mirror with constant 'reflectance'. coating = key in 'coatings' or 'none'; "
                       "layers are listed from the AIR side to the substrate; materials: Cauchy fits in optics_engine.",
        "source": pres["source"], "stated": pres["stated"], "paraxial_numpy": pres["paraxial_numpy"],
        "rayoptics": pres["rayoptics"],
        "iris": {"blades": 9, "blade_radius_mm": pres["paraxial_numpy"]["stop_radius_f1.4_mm"], "rotation_deg": 90.0,
                 "note": "Curved blades of fixed physical edge radius = wide-open stop radius: round at f/1.4, a "
                         "rounded convex nonagon when stopped down (optics_engine.iris_sdf). Blade radius, blade count "
                         "and orientation are modelling choices (the patent says nothing about the iris)."},
        "materials": {m: {"cauchy_um": list(v)} for m, v in oe.THIN_FILM_MATERIALS.items()},
        "coatings": coatings,
        "surfaces": surfaces,
        "sensor": {"crop_width_mm": 36.0, "crop_height_mm": 20.25, "die_width_mm": 36.0, "die_height_mm": 24.0,
                   "reflectance": 0.05},
    }
    tmp = ROOT / "research/optics_v3/_tmp_lens.json"
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    lens = oe.build_lens_from_json(tmp)
    # solve last lens air gap: focus offset is linear in the gap
    idx12 = [i for i, s in enumerate(lens.surfaces) if s.label == "S12_G7_rear"][0]
    off0 = lens.paraxial_focus_offset_mm()
    lens.surfaces[idx12].t += off0
    # recompute to confirm (z vertices are cached in the constructor: rebuild via json)
    surfaces[idx12]["t_mm"] = round(surfaces[idx12]["t_mm"] + off0, 4)
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    lens = oe.build_lens_from_json(tmp)
    off1 = lens.paraxial_focus_offset_mm()
    print(f"focus offset before {off0:+.4f} mm, after {off1:+.6f} mm; S12->stack gap {surfaces[idx12]['t_mm']} mm")
    glass_total = t_f + t_c
    shift = glass_total * (1 - 1 / float(oe.refractive_index("N-BK7", 587.5618)))
    doc["sensor_stack"] = {
        "description": "IR/UV-cut interference filter glass + air gap + sensor cover window + cavity + sensor mirror",
        "glass_total_mm": glass_total, "t_filter_glass_mm": t_f, "t_gap_filter_cover_mm": gap_fc,
        "t_cover_window_mm": t_c, "t_cavity_to_die_mm": cavity,
        "refocus": {"last_lens_gap_mm": surfaces[idx12]["t_mm"], "patent_last_gap_mm": patent_last_gap,
                    "gap_change_mm": round(surfaces[idx12]["t_mm"] - patent_last_gap, 4),
                    "plate_focus_shift_t(1-1/n)_mm": round(shift, 4),
                    "stack_total_thickness_mm": round(t_f + gap_fc + t_c + cavity, 4),
                    "explanation": "gap_change = -(stack thickness - t_glass(1-1/n)) = -(air gaps + t_glass/n): the "
                                   "sensor sits behind the plates; the focus moves back by t(1-1/n) so the lens-to-stack "
                                   "gap shrinks accordingly",
                    "residual_focus_offset_mm": round(off1, 6)},
        "sources": [
            "Total glass in front of the sensor: Nikon D850 2.5 mm, Nikon Z7 ~2.1 mm, Panasonic S1R ~2.4 mm, Sony A7 "
            "1.5-1.8 mm, Leica M 0.8 mm (diglloyd 'Sensor Cover Glass Thickness for Various Cameras', 2021; Lensrentals "
            "'Sensor Stack Thickness' Parts I-III, 2014; accuracy ~0.25-0.5 mm). Model: 2.0 mm of glass (1.2 mm "
            "filter + 0.8 mm cover window; Kolari/diglloyd: permanent cover window is typically 0.8-1 mm).",
            "IR/UV-cut by TiO2/SiO2 interference stacks that reflect near-IR (patents US 10365417, US 9726784 and many "
            "others describe SiO2/TiO2 multilayers evaluated at 0 and 30 deg incidence). The exact camera filter curves "
            "are proprietary: this stack is OUR optimised design with the edge placed near 660 nm (typical camera cut-off "
            "650-700 nm).",
            "Sensor mirror: no measured specular reflectance of a Bayer/microlens CMOS surface was found (searched "
            "patents/papers). 5 % is an ASSUMPTION inside the 'several %' range; sensor-surface reflection exceeding lens-"
            "surface reflection for very bright sources is reported qualitatively in US 10845674; for detectors "
            "R <= 1 - QE (arXiv 2511.06956). Low confidence: change 'sensor.reflectance' / the last entry to tune.",
            "Glass of the stack is N-BK7 as a stand-in (n_d 1.517) for borosilicate / IR-absorbing glass (n_d 1.50-1.54); "
            "gaps (filter-cover 0.5 mm, cavity 0.4 mm) are assumptions.",
        ],
    }
    doc["coating_spec"] = ("per air-glass lens surface: fewest layers (2-5) of MgF2/SiO2/Al2O3/ZrO2/TiO2 with "
                           "R_mean(420-680 nm) <= 0.30 % at 0 deg and <= 0.80 % at 35 deg on that surface's own "
                           "substrate; thicknesses by least squares over 0/20/35/50 deg. Not copied from a vendor.")
    out = ROOT / "src/physical_lens_flare/data/us3560079_ex1.json"
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    tmp.unlink()
    print("wrote", out)


if __name__ == "__main__":
    main()
