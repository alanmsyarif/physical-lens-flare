#!/usr/bin/env python3
"""Write prescription.json: US 3,560,079 (Nippon Kogaku / Nikon, 1971) Example 1, all lengths x50.

Patent data is normalised to f = 1; x50 gives a nominal 50 mm lens (paraxial EFL 50.012 mm with the
patent glasses). Glasses are replaced by the nearest SCHOTT catalogue glass (Sellmeier, lambda in um).
Plain-numpy paraxial trace only; verify_rayoptics.py re-checks the JSON independently with rayoptics.
Run:  python make_prescription.py     (needs numpy only)
"""
import json
import pathlib

import numpy as np

S = 50.0                                   # patent f = 1  ->  50 mm
# --- patent Example 1 (f = 1), transcribed from the Example table; the claim-1 table gives the same numbers
R = [0.7655, 2.5053, 0.5736, 12.4041, 0.3240, -0.2892, -3.8760, -0.4535, -2.3256, -0.6357, 1.5504, -16.8774]
D = [0.1260, 0.0019, 0.1686, 0.0329, 0.3256, 0.0407, 0.1647, 0.0039, 0.0833, 0.0019, 0.0620]  # d1..d11
ND = [1.66446, 1, 1.69350, 1.64831, 1, 1.69895, 1.71300, 1, 1.67790, 1, 1.71300, 1]            # medium AFTER r_k
VD = [35.9, 0, 53.4, 33.8, 0, 30.1, 53.9, 0, 55.5, 0, 53.9, 0]
GLASS = ["N-BASF2", None, "P-LAK35", "N-SF2", None, "N-SF15", "N-LAK8", None, "N-LAK12", None, "N-LAK8", None]
ENGINE_KEY = {"N-BASF2": "N-BaSF2", "P-LAK35": "P-LaK35", "N-SF2": "N-SF2", "N-SF15": "N-SF15",
              "N-LAK8": "N-LaK8", "N-LAK12": "N-LaK12", "AIR": "AIR"}   # spelling used by optics_engine.SCHOTT_GLASSES
# SCHOTT optical glass overview, file 'schott-optical-glass-overview-excel-format-en 202501113.xlsx' (bundled with
# opticalglass 2.0.3); identical to refractiveindex.info (SCHOTT Zemax catalogue 2017-01-20b)
SELL = {  # B1, B2, B3, C1, C2, C3 (C in um^2)
    "N-BASF2": (1.53652081, 0.156971102, 1.30196815, 0.0108435729, 0.0562278762, 131.3397),
    "P-LAK35": (1.3932426, 0.418882766, 1.043807, 0.00715959695, 0.0233637446, 88.3284426),
    "N-SF2":   (1.47343127, 0.163681849, 1.36920899, 0.0109019098, 0.0585683687, 127.404933),
    "N-SF15":  (1.57055634, 0.218987094, 1.50824017, 0.0116507014, 0.0597856897, 132.709339),
    "N-LAK8":  (1.33183167, 0.546623206, 1.19084015, 0.00620023871, 0.0216465439, 82.5827736),
    "N-LAK12": (1.17365704, 0.588992398, 0.978014394, 0.00577031797, 0.0200401678, 95.4873482),
    "AIR":     (0.0,) * 6,
}
LABEL = ["S01_G1_front", "S02_G1_rear", "S03_G2_front", "S04_G2G3_cem", "S05_G3_rear", "STOP",
         "S06_G4_front", "S07_G4G5_cem", "S08_G5_rear", "S09_G6_front", "S10_G6_rear", "S11_G7_front", "S12_G7_rear"]

# Stop plane: 0.450 f (22.50 mm) behind the S1 vertex = 6.03 mm after S5, 10.25 mm before S6.
# From the patent's own second-set Seidel sums: three lens-invariant ratios fit z = 0.4482..0.4523 f in rayoptics,
# and the patent first/second-set difference gives an entrance pupil 0.5004 f behind S1 (= stop at 0.449 f).
Z_STOP_F = 0.450

# Semi-diameters (mm). FIG1 = rim radii measured on patent FIG. 1 (600 dpi scan, +-0.4 mm); AXIAL = rayoptics real
# on-axis ray from the stop edge (paraxial F/1.4), see verify_rayoptics.py.  semi_diam = max(FIG1, ~1.05*AXIAL),
# capped where a lens would get < 0.3 mm edge thickness (G6: surfaces intersect at 17.9 mm).
FIG1 = [19.2, 19.2, 17.0, 17.0, 12.3, None, 12.0, 16.4, 16.4, 16.7, 16.7, 19.3, 19.3]
SEMI = [19.6, 19.2, 17.8, 17.0, 12.9, None, 12.5, 16.4, 17.2, 17.3, 17.3, 19.3, 19.3]


def n_sell(g, wl_nm):
    b, c = SELL[g][:3], SELL[g][3:]
    l2 = (wl_nm / 1000.0) ** 2
    return float(np.sqrt(1.0 + sum(bi * l2 / (l2 - ci) for bi, ci in zip(b, c))))


def nd_vd(g):
    if g == "AIR":
        return 1.0, 0.0
    nd, nf, nc = (n_sell(g, w) for w in (587.5618, 486.1327, 656.2725))
    return nd, (nd - 1.0) / (nf - nc)


def paraxial(c, t, n):
    """Marginal ray from infinity, y1 = 1.  Returns EFL, BFL (last vertex -> focus), ray height per surface."""
    y, nu, n_prev, ys = 1.0, 0.0, 1.0, []
    for k in range(len(c)):
        ys.append(y)
        nu -= y * c[k] * (n[k] - n_prev)                  # n'u' = nu - y c (n' - n)
        n_prev = n[k]
        if k < len(c) - 1:
            y += t[k] * nu / n[k]
    return -1.0 / (nu / n[-1]), -y / (nu / n[-1]), np.array(ys)


def main():
    z5 = sum(D[:4])
    t5 = round((Z_STOP_F - z5) * S, 4)                 # S5 -> stop
    t_stop = round(D[4] * S - t5, 4)                   # stop -> S6
    glass = [g or "AIR" for g in GLASS]
    # 13-entry sequence S1..S5, STOP, S6..S12
    seq = list(range(5)) + [None] + list(range(5, 12))
    Rm = [None if k is None else round(R[k] * S, 4) for k in seq]
    tm = []
    for k in seq:
        tm.append(t_stop if k is None else t5 if k == 4 else None if k == 11 else round(D[k] * S, 4))
    nn = [1.0 if k is None else nd_vd(glass[k])[0] for k in seq]
    cc = [0.0 if r is None else 1.0 / r for r in Rm]
    tm[-1] = 0.0
    efl, bfl, ys = paraxial(cc, tm, nn)                 # unit-height ray -> EFL (mm), BFL (mm)
    tm[-1] = round(bfl, 3)                             # image plane = paraxial focus, d line, catalogue glasses
    y1 = efl / (2 * 1.4)                               # paraxial F/1.4: entrance pupil radius = marginal ray height at S1
    r_stop = round(abs(ys[5]) * y1, 3)

    surfaces = []
    for j, k in enumerate(seq):
        g = "AIR" if k is None else glass[k]
        nd, vd = nd_vd(g)
        b = dict(zip(("B1", "B2", "B3", "C1", "C2", "C3"), SELL[g]))
        surfaces.append({
            "R_mm": Rm[j], "t_mm": tm[j],
            "glass_catalog_name": g, "glass_engine_key": ENGINE_KEY[g],
            "nd": round(nd, 6), "vd": round(vd, 3), "sellmeier": b,
            "patent_nd": 1.0 if k is None else float(ND[k]), "patent_vd": 0.0 if k is None else float(VD[k]),
            "semi_diam_mm": r_stop if k is None else SEMI[j], "semi_diam_fig1_mm": FIG1[j],
            "is_stop": k is None, "label": LABEL[j],
            "patent_symbol": "stop" if k is None else f"r{k + 1}" + (f"/d{k + 1}" if k < 11 else "/S"),
        })
    doc = {
        "name": "Nippon Kogaku modified Gauss 50 mm f/1.4 (US 3,560,079 Example 1, x50)",
        "units": "mm", "reference_wavelength_nm": 587.5618,
        "conventions": ("Same as optics_engine.Surface: R_mm null = plane (np.inf), glass = medium AFTER the surface, "
                        "t_mm = vertex distance to the next entry, last t_mm = vertex S12 -> image plane "
                        "(paraxial focus, d line, catalogue glasses), STOP = flat entry with is_stop. "
                        "sellmeier: lambda in um, C in um^2. semi_diam_mm of the STOP = paraxial F/1.4 radius."),
        "source": {
            "patent": "US 3,560,079, 'Photographic lens of large aperture ratio', Wakimoto & Simizu, Nippon Kogaku K.K.",
            "dates": "filed 1968-12-13 (continuation-in-part of Ser. 460,634, 1965-06-02; Japan priority 1964-11-12), granted 1971-02-02",
            "example": "Example 1 (7 elements / 5 groups, F:1.4, 2w = 46 deg, S = 0.75 f, L = 1.01 f)",
            "url": "https://patents.google.com/patent/US3560079A/en",
            "pdf": "https://patentimages.storage.googleapis.com/pdfs/US3560079.pdf",
            "scaling": "all lengths x50 (patent f = 1 -> 50 mm nominal)",
            "caveat": "Example 1 is a published design example; that it equals the production Nikkor-S 50/1.4 is unverified.",
        },
        "stated": {"f_mm": 50.0, "f_number": 1.4, "half_field_deg": 23.0, "back_focus_S_mm": 37.5,
                   "total_length_L_mm": 50.5, "note": "patent values f=1, S=0.75f, L=1.01f scaled x50"},
        "paraxial_numpy": {"efl_mm": round(efl, 4), "bfl_mm": round(bfl, 4), "stop_radius_f1.4_mm": r_stop,
                           "stop_z_from_S1_mm": round(Z_STOP_F * S, 3)},
        "surfaces": surfaces,
    }
    out = pathlib.Path(__file__).resolve().parent / "prescription.json"
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}\n catalogue-glass paraxial EFL {efl:.4f} BFL {bfl:.4f} stop r(F/1.4) {r_stop} "
          f"S5->stop {t5} stop->S6 {t_stop}")


if __name__ == "__main__":
    main()
