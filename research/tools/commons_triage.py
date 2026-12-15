"""Merge harvested Commons JSONs, filter by licence/size/EXIF, write candidates.json.

Usage: python -I research/tools/commons_triage.py   (run from repo root)
Reads research/commons_api/*.json (except candidates.json), writes research/commons_api/candidates.json
"""
import glob, json, os, re, sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
API_DIR = os.path.join(ROOT, "research", "commons_api")

OK_LIC = re.compile(r"^(CC0|CC BY(?!-NC)|CC-BY|Public domain|PD)", re.I)


def num(v):
    try:
        if isinstance(v, str) and "/" in v:
            a, b = v.split("/")
            return float(a) / float(b)
        return float(v)
    except Exception:
        return None


def strip(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s or "")).strip()


def main():
    seen, rows = {}, []
    for fp in sorted(glob.glob(os.path.join(API_DIR, "*.json"))):
        if os.path.basename(fp) == "candidates.json":
            continue
        for x in json.load(open(fp, encoding="utf-8")):
            if x["title"] in seen:
                continue
            seen[x["title"]] = 1
            rows.append(x)
    print("unique files:", len(rows))
    out = []
    for x in rows:
        ex, e = x["ext"], x["exif"]
        if not OK_LIC.match(ex.get("LicenseShortName") or ""):
            continue
        if (x["width"] or 0) < 2000 or x["mime"] != "image/jpeg":
            continue
        f, f35 = num(e.get("FocalLength")), num(e.get("FocalLengthIn35mmFilm"))
        if f is None or not (33 <= f <= 90):
            continue  # physical focal length 35-85 mm (+-): excludes compacts/phones (3-20 mm)
        out.append(dict(title=x["title"], url=x["url"], descurl=x["descurl"], w=x["width"], h=x["height"],
                        lic=ex.get("LicenseShortName"), artist=strip(ex.get("Artist")), desc=strip(ex.get("ImageDescription"))[:140],
                        make=e.get("Make"), model=e.get("Model"), f=f, f35=f35, N=num(e.get("FNumber")),
                        t=e.get("ExposureTime"), iso=e.get("ISOSpeedRatings"), dt=e.get("DateTimeOriginal"),
                        sw=e.get("Software")))
    print("candidates:", len(out))
    json.dump(out, open(os.path.join(API_DIR, "candidates.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
