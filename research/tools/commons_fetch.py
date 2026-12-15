"""Download Commons images at a standard thumbnail width.

Usage: python -I research/tools/commons_fetch.py OUTDIR WIDTH "File:A.jpg" "File:B.jpg" ...
   or: python -I research/tools/commons_fetch.py OUTDIR WIDTH @titles.txt     (one title per line)
Writes OUTDIR/<safe title>; prints title -> path. Sequential, polite, generic UA.
"""
import json, os, re, sys, time, urllib.parse, urllib.request, urllib.error
sys.stdout.reconfigure(encoding="utf-8")

API = "https://commons.wikimedia.org/w/api.php"
UA = "lensflare-reference-research/1.0 (generic research client)"


def http(url, tries=6, binary=False):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120) as r:
                b = r.read()
                return b if binary else json.loads(b.decode("utf-8"))
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After", "0") or 0) or 6 * (i + 1)
            print(f"HTTP {e.code} sleeping {wait}s", file=sys.stderr)
            time.sleep(wait)
        except Exception as e:
            print("err", e, file=sys.stderr)
            time.sleep(4 * (i + 1))
    raise RuntimeError("giving up " + url)


def safe(t):
    return (lambda n: os.path.splitext(n)[0][:110] + os.path.splitext(n)[1])(re.sub(r"[^A-Za-z0-9._-]+", "_", t.replace("File:", "")))


def main():
    out, width, titles = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    if len(titles) == 1 and titles[0].startswith("@"):
        titles = [l.strip() for l in open(titles[0][1:], encoding="utf-8") if l.strip()]
    os.makedirs(out, exist_ok=True)
    res = {}
    for i in range(0, len(titles), 40):
        chunk = titles[i:i + 40]
        d = http(API + "?" + urllib.parse.urlencode(dict(action="query", format="json", prop="imageinfo", iiprop="url|size",
                                                         iiurlwidth=width, titles="|".join(chunk))))
        norm = {n["to"]: n["from"] for n in d.get("query", {}).get("normalized", [])}
        for pg in d["query"]["pages"].values():
            ii = (pg.get("imageinfo") or [{}])[0]
            res[pg["title"]] = ii.get("thumburl") or ii.get("url")
        time.sleep(0.5)
    for t, u in res.items():
        p = os.path.join(out, safe(t))
        if not u:
            print("NOURL", t); continue
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            b = http(u, binary=True)
            open(p, "wb").write(b)
            time.sleep(1.2)
        print(t, "->", p)


if __name__ == "__main__":
    main()
