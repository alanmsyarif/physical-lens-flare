"""Finalize research/hdri/hdri_stats.json (run once after hdri_stats_blender.py).

python -I research/tools/hdri_finalize.py

 * verifies each 4k EXR against the md5/size published by the Poly Haven API (api.polyhaven.com/files/<id>)
 * adds provenance (url, CC0, author, evs_cap), a crude clear-sky sanity check of the sun/sky split, a camera
   framing hint for a 50 mm full-frame camera, the foreground-model list, and the recommendation
 * rewrites hdri_stats.json as {"recommended", "recommendation", "equirect_convention", "hdris": [...], ...}
"""
import hashlib, json, math, os, urllib.request

UA = "lensflare-reference-research/1.0 (generic research client)"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
HD = os.path.join(ROOT, "research", "hdri")
PH = os.path.join(ROOT, "research", "polyhaven_api")


def get(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clear_sky_sun_fraction(elev_deg):
    """Direct-horizontal / global-horizontal for a clear sky, ASHRAE clear-sky model (A=1085 W/m2, B=0.207, C=0.136).
    ponytail: crude (+-30 %), only meant to flag HDRIs whose sun/sky split is wildly off; no turbidity/altitude terms."""
    s = math.sin(math.radians(elev_deg))
    eb = 1085.0 * math.exp(-0.207 / s)
    direct, diffuse = eb * s, 0.136 * eb
    return direct / (direct + diffuse)


assets = json.load(open(os.path.join(PH, "assets_hdris.json"), encoding="utf-8"))
models = json.load(open(os.path.join(PH, "assets_models.json"), encoding="utf-8"))
recs = json.load(open(os.path.join(HD, "hdri_stats.json"), encoding="utf-8"))
ADDED = {"id", "polyhaven_url", "download_url", "license", "author", "evs_cap", "tags", "md5_expected", "md5_local", "md5_ok",
         "clear_sky_sun_fraction_expected", "sun_over_sky_odds_vs_clear_sky", "camera_framing_50mm_ff"}
if isinstance(recs, dict):          # already finalized: start again from the measured fields
    recs = [{k: v for k, v in r.items() if k not in ADDED} for r in recs["hdris"]]
out = []
for r in recs:
    pid = r["file"].replace("_4k.exr", "")
    f = get(f"https://api.polyhaven.com/files/{pid}")["hdri"]["4k"]["exr"]
    local = os.path.join(HD, r["file"])
    got = md5(local)
    a = assets[pid]
    f_exp = clear_sky_sun_fraction(r["sun_elevation_deg"])
    f_meas = r["sun_fraction_of_horizontal_E"]
    odds = (f_meas / (1 - f_meas)) / (f_exp / (1 - f_exp))
    yaw = r["sun_atan2_deg"] - 90.0                      # camera looks along -Z local; Euler (90+pitch, 0, yaw) faces azimuth atan2(y,x)
    pitch = r["sun_elevation_deg"] - 4.5                 # sun 4.5 deg above frame centre = upper third for 27 deg vertical FOV (50 mm FF)
    out.append(dict(
        id=pid, **r,
        polyhaven_url=f"https://polyhaven.com/a/{pid}", download_url=f["url"], license="CC0 (Poly Haven)",
        author=", ".join(a["authors"]), evs_cap=a.get("evs_cap"), tags=a.get("tags"),
        md5_expected=f["md5"], md5_local=got, md5_ok=(got == f["md5"] and os.path.getsize(local) == f["size"]),
        clear_sky_sun_fraction_expected=round(f_exp, 3),
        sun_over_sky_odds_vs_clear_sky=round(odds, 2),
        camera_framing_50mm_ff=dict(
            note="sun at upper-third, ~4.5 deg above frame centre; Blender camera object rotation_euler in degrees",
            rotation_euler_deg=[round(90.0 + pitch, 1), 0.0, round(yaw, 1)],
            sun_field_angle_from_centre_deg=4.5),
    ))
assert all(o["md5_ok"] for o in out), [o["id"] for o in out if not o["md5_ok"]]

rec_id = "rogland_sunset"
by = {o["id"]: o for o in out}
ro = by[rec_id]
ns = [(k, v["polycount"]) for k, v in models.items() if "collection: namaqualand" in v.get("categories", [])]
fg = dict(
    note="all Poly Haven models are CC0; ids resolve to https://polyhaven.com/a/<id>; API list in research/polyhaven_api/assets_models.json",
    matching_rogland_sunset="collection 'namaqualand' (30 models, same arid scene): "
                            + ", ".join(f"{k}({p})" for k, p in sorted(ns)),
    rocks="boulder_01, rock_07, namaqualand_boulder_02..06, namaqualand_boulders_01, namaqualand_cliff_01/02, mountainside, coast_rocks_01..05",
    vegetation="quiver_tree_01/02, dead_quiver_trunk, dead_tree_trunk, dead_tree_trunk_02, jacaranda_tree, grass_medium_01/02, shrub_01..04, flower_*",
    structures="modular_wooden_pier, modular_chainlink_fence, large_iron_gate, modular_fire_escape, utility_box_01/02, street_lamp_01/02",
    lighting_props="lightbulb_01, lightbulb_led, street_lamp_01, flood_lights, portable_searchlight, Lantern_01 (point-source test targets)",
    collections={"project_lighthouse": 112, "the_shed": 69, "hidden_alley": 39, "smugglers_cove": 33, "namaqualand": 30, "verdant_trail": 25},
    scenes="Poly Haven has no ready scene files; collections above are the closest (assemble in Blender).")
doc = dict(
    recommended=rec_id,
    recommendation=dict(
        pick=rec_id, file="research/hdri/rogland_sunset_4k.exr",
        sun_peak_over_median_sky=round(ro["sun_peak_over_sky_median"]),
        sun_peak_over_10_30deg_ring=round(ro["sun_peak_over_ring_median"]),
        sun_elevation_deg=round(ro["sun_elevation_deg"], 2), sun_uv=ro["sun_uv"], sun_pixel_xy_from_top_left=ro["sun_pixel_xy_from_top_left"],
        sun_half_peak_diameter_deg=round(ro["sun_halfpeak_equiv_diameter_deg"], 3),
        sun_fraction_of_horizontal_irradiance=round(ro["sun_fraction_of_horizontal_E"], 3),
        clear_sky_expected_sun_fraction=ro["clear_sky_sun_fraction_expected"],
        why=[
            "UNCLIPPED: float32 EXR, 0 non-finite pixels, one single pixel at the max channel (no plateau), peak luminance 1.85e5 vs median sky 0.217 (8.6e5x) and vs 10-30 deg ring median 0.594 (3.1e5x)",
            "closest sun/sky split to a clear sky of the 5 candidates: sun carries 74% of horizontal irradiance vs ~62% expected at 12.8 deg (odds 1.8x); lenong_2 2.0x, sisulu 2.1x, railway_bridge_02 0.45x (sun-weak), kiara_7 6.8x (88% at 8.4 deg), so kiara_7's 3.6e6 contrast is partly artefact",
            "sun at 12.8 deg fits a 50 mm full-frame frame (vertical FOV 27 deg) with a few degrees of camera pitch; sun disc ~0.46 deg half-peak (true 0.53 deg) = ~5 px at 4k, so the disc is resolved; peak RGB ratio ~1 : 0.88 : 0.70 (warm)",
            "arid rocky ridge silhouettes right at the sun (partial occlusion makes structured flare like the reference photos); no clouds; 30 matching CC0 Namaqualand models share the scene",
        ],
        alternates=[
            dict(id="sisulu", note="el 15.2 deg, peak/median-sky 2.1e6, odds 2.1x, park with trees and a bench: best if you want tree/foliage occlusion"),
            dict(id="kiara_7_late-afternoon", note="el 8.4 deg, highest contrast 3.6e6 (peak/ring 8.8e5) and has backplates, but sun fraction 0.88 (6.8x over-sun): scale the sun down ~5x or expect hot flare"),
        ],
        caveats=[
            "Poly Haven radiance units are relative; calibrate exposure with a grey card/known sky value, not with these numbers",
            "the 4k map pixel is 0.088 deg, so the sun is ~6 px across; for smooth ghost shapes render with the 8k/16k map or add the sun as a separate Sun lamp (angle 0.53 deg) and remove it from the map",
            "clear-sky odds use a crude ASHRAE model (+-30%); treat factors below ~2.5x as 'plausible'",
            "calibration knob: both checks (sun share of irradiance 1.8x clear-sky odds; peak/ring 3.1e5 vs physical 1.5e4-2e5) say the map's sun is ~2x too strong relative to its sky; multiply the sun by ~0.5 if you separate it out, leave at 1.0 if you only trust the map",
        ],
        camera_framing_50mm_ff=ro["camera_framing_50mm_ff"]),
    equirect_convention=dict(
        cycles_world_to_uv="u = 0.5 - atan2(y, x) / (2 pi); v = 0.5 + asin(z / |d|) / pi (v from bottom row); +Z up",
        verified_by="research/tools/hdri_orientation_test.py -> research/hdri/orientation_test.json (Blender 5.3 Cycles: +X sees u=0.5, +Y u=0.25, -Y u=0.75, -X u=0/1, +Z top row)",
        image_rows="bpy image.pixels row 0 = bottom of the picture"),
    foreground_models=fg,
    method=dict(tool="research/tools/hdri_stats_blender.py (Blender 5.3 background)", luminance="Rec.709 weights on linear scene-referred values",
                sky_median="median over pixels with elevation > 0 (upper hemisphere)", ring="10-30 deg angular distance from the sun direction",
                sun="brightest smoothed pixel; half-peak equivalent diameter; integrated irradiance over the 8 deg neighbourhood"),
    hdris=out)
json.dump(doc, open(os.path.join(HD, "hdri_stats.json"), "w", encoding="utf-8"), indent=1)
for o in out:
    print(f"{o['id']:24s} md5_ok={o['md5_ok']} el={o['sun_elevation_deg']:.1f} peak/sky={o['sun_peak_over_sky_median']:.2e} f_sun={o['sun_fraction_of_horizontal_E']:.2f} "
          f"expected={o['clear_sky_sun_fraction_expected']:.2f} odds={o['sun_over_sky_odds_vs_clear_sky']} euler={o['camera_framing_50mm_ff']['rotation_euler_deg']}")
