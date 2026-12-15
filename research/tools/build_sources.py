"""Build sources.json (provenance + EXIF) for downloaded Commons photos.

Usage: python -I research/tools/build_sources.py TITLES.txt PHOTO_DIR OUT_sources.json [HINTS.json]
TITLES.txt: one 'File:...' title per line.  HINTS.json: optional {title: {"source_xy_hint":[fx,fy], "short":"...", "note":"..."}}
Metadata comes from research/commons_api/*.json (harvested earlier from the Commons API).
"""
import glob, json, os, re, sys
from PIL import Image
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
titles = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
photo_dir, out = sys.argv[2], sys.argv[3]
hints = json.load(open(sys.argv[4], encoding="utf-8")) if len(sys.argv) > 4 else {}
raw = {}
for fp in glob.glob(os.path.join(ROOT, "research", "commons_api", "*.json")):
    if fp.endswith("candidates.json"):
        continue
    for x in json.load(open(fp, encoding="utf-8")):
        raw[x["title"]] = x
safe = lambda t: (lambda n: os.path.splitext(n)[0][:110] + os.path.splitext(n)[1])(re.sub(r"[^A-Za-z0-9._-]+", "_", t.replace("File:", "")))
strip = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s or "")).strip()
LIC = {"CC BY 2.0": "https://creativecommons.org/licenses/by/2.0/", "CC BY 3.0": "https://creativecommons.org/licenses/by/3.0/",
       "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/", "CC BY-SA 2.0": "https://creativecommons.org/licenses/by-sa/2.0/",
       "CC BY-SA 3.0": "https://creativecommons.org/licenses/by-sa/3.0/", "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
       "CC0": "https://creativecommons.org/publicdomain/zero/1.0/", "Public domain": "https://creativecommons.org/publicdomain/mark/1.0/"}


def num(v):
    try:
        if isinstance(v, str) and "/" in v:
            a, b = v.split("/")
            return float(a) / float(b)
        return float(v)
    except Exception:
        return None


def expo(v):
    x = num(v)
    if not x:
        return None
    return f"1/{round(1 / x)} s" if x < 0.4 else f"{x:g} s"


res = []
for t in titles:
    x = raw[t]
    e, ex = x["exif"], x["ext"]
    p = os.path.join(photo_dir, safe(t))
    sz = Image.open(p).size if os.path.exists(p) else None
    make, model = (e.get("Make") or "").strip(), (e.get("Model") or "").strip()
    cam = model if (not make or model.upper().startswith(make.upper().split()[0])) else f"{make} {model}".strip()
    f35 = num(e.get("FocalLengthIn35mmFilm"))
    d = dict(
        file=safe(t), title=t, page_url=x["descurl"], original_url=x["url"],
        author=strip(ex.get("Artist")) or strip(ex.get("Credit")), license=ex.get("LicenseShortName"),
        license_url=LIC.get(ex.get("LicenseShortName")),
        focal_length_mm=num(e.get("FocalLength")), focal_length_35mm_eq=f35, f_number=num(e.get("FNumber")),
        exposure_time=expo(e.get("ExposureTime")), iso=num(e.get("ISOSpeedRatings")), camera=cam or None,
        lens=(e.get("Lens") or None), date=(ex.get("DateTimeOriginal") or e.get("DateTimeOriginal")),
        software=e.get("Software"), original_size_px=[x["width"], x["height"]], downloaded_size_px=list(sz) if sz else None,
        description=strip(ex.get("ImageDescription"))[:200])
    d.update(hints.get(t, {}))
    res.append(d)
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out, len(res))
