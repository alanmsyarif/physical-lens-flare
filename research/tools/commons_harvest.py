"""Harvest file metadata (license, EXIF, size) for a Wikimedia Commons category.

Usage: python -I research/tools/commons_harvest.py "Category:Lens flares" out.json [max_files]
       python -I research/tools/commons_harvest.py "search:sun flare 50mm" out.json 300

Only reads API JSON (treated as data). Sequential, polite, generic User-Agent.
"""
import json, sys, time, urllib.parse, urllib.request, urllib.error

API = "https://commons.wikimedia.org/w/api.php"
UA = "lensflare-reference-research/1.0 (generic research client)"


def get(params, tries=6):
    url = API + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After", "0") or 0) or 5 * (i + 1)
            print(f"HTTP {e.code}, sleeping {wait}s", file=sys.stderr)
            time.sleep(wait)
        except Exception as e:  # network / json hiccup
            print("err", e, file=sys.stderr)
            time.sleep(3 * (i + 1))
    raise RuntimeError("giving up on " + url)


def harvest(category, limit=100000):
    out, cont = [], {}
    while len(out) < limit:
        if category.startswith("search:"):
            gen = dict(generator="search", gsrsearch=category[7:] + " filetype:bitmap", gsrnamespace="6", gsrlimit="50")
        else:
            gen = dict(generator="categorymembers", gcmtitle=category, gcmtype="file", gcmlimit="50")
        p = dict(action="query", format="json", **gen,
                 prop="imageinfo",
                 iiprop="url|size|mime|extmetadata|metadata",
                 iiextmetadatafilter="LicenseShortName|License|Artist|Credit|ImageDescription|"
                                     "DateTimeOriginal|DateTime|Categories|UsageTerms|ObjectName|AttributionRequired",
                 maxlag="5")
        p.update(cont)
        d = get(p)
        for pg in d.get("query", {}).get("pages", {}).values():
            ii = (pg.get("imageinfo") or [{}])[0]
            md = {m["name"]: m["value"] for m in (ii.get("metadata") or []) if isinstance(m, dict) and "name" in m}
            keep = {k: md[k] for k in ("Make", "Model", "LensModel", "Lens", "FocalLength", "FocalLengthIn35mmFilm",
                                        "FNumber", "ApertureValue", "ExposureTime", "ISOSpeedRatings", "ExposureBiasValue",
                                        "DateTimeOriginal", "Software", "MeteringMode", "ExposureProgram", "WhiteBalance",
                                        "ColorSpace", "LensInfo", "LensMake", "Artist", "Copyright") if k in md}
            ext = {k: v.get("value") for k, v in (ii.get("extmetadata") or {}).items()}
            out.append(dict(title=pg.get("title"), pageid=pg.get("pageid"), url=ii.get("url"),
                            descurl=ii.get("descriptionurl"), width=ii.get("width"), height=ii.get("height"),
                            mime=ii.get("mime"), size=ii.get("size"), exif=keep, ext=ext))
        print(category, len(out), file=sys.stderr)
        if "continue" not in d:
            break
        cont = d["continue"]
        time.sleep(1.0)
    return out


if __name__ == "__main__":
    cat, path = sys.argv[1], sys.argv[2]
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
    res = harvest(cat, lim)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=0)
    print("wrote", len(res), "->", path)
