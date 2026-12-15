"""Build numbered contact sheets of triage thumbnails (data only, no network).
Usage: python -I research/tools/triage_sheets.py THUMBDIR OUTDIR [cols rows cellw]
Reads research/commons_api/candidates.json for order/labels.
"""
import json, os, re, sys
from PIL import Image, ImageDraw
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
thumbs, out = sys.argv[1], sys.argv[2]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 4
rows = int(sys.argv[4]) if len(sys.argv) > 4 else 3
cw = int(sys.argv[5]) if len(sys.argv) > 5 else 480
ch = int(cw * 2 / 3)
os.makedirs(out, exist_ok=True)
c = json.load(open(os.path.join(ROOT, "research", "commons_api", "candidates.json"), encoding="utf-8"))
safe = lambda t: (lambda n: os.path.splitext(n)[0][:110] + os.path.splitext(n)[1])(re.sub(r"[^A-Za-z0-9._-]+", "_", t.replace("File:", "")))
per = cols * rows
for s in range(0, len(c), per):
    sheet = Image.new("RGB", (cols * cw, rows * (ch + 28)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for j, x in enumerate(c[s:s + per]):
        p = os.path.join(thumbs, safe(x["title"]))
        try:
            im = Image.open(p).convert("RGB"); im.thumbnail((cw, ch))
        except Exception as e:
            im = Image.new("RGB", (cw, ch), (80, 0, 0))
        cx, cy = (j % cols) * cw, (j // cols) * (ch + 28)
        sheet.paste(im, (cx, cy + 28))
        d.text((cx + 4, cy + 2), f"#{s + j} {x['title'][5:40]}", fill=(255, 255, 0))
        d.text((cx + 4, cy + 14), f"{x['f']:.0f}mm f/{x['N']} {str(x['model'])[:18]}", fill=(180, 220, 255))
    sheet.save(os.path.join(out, f"sheet_{s // per:02d}.jpg"), quality=85)
print("sheets:", (len(c) + per - 1) // per)
