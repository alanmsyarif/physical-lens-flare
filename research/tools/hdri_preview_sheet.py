"""Tone-mapped contact sheet of HDRI npy previews. Usage: python -I hdri_preview_sheet.py NPYDIR OUT.jpg name1 name2 ..."""
import sys, os, numpy as np
from PIL import Image, ImageDraw
npydir, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
SUF = "_1k_small"
if names and names[0].startswith("--suffix="):
    SUF = names[0].split("=", 1)[1]; names = names[1:]
cols = 3; cw, ch = 640, 320
rows = (len(names) + cols - 1) // cols
sheet = Image.new("RGB", (cols * cw, rows * (ch + 16)), (15, 15, 15))
d = ImageDraw.Draw(sheet)
for i, n in enumerate(names):
    a = np.load(os.path.join(npydir, n + SUF + ".npy"))[::-1]           # flip: Blender row 0 = bottom
    Y = (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2])
    ex = 0.5 / max(np.median(Y[: Y.shape[0] // 2]), 1e-6)                  # median of upper half -> 0.5
    x = a * ex
    x = x / (1 + x) * 1.0                                                   # simple Reinhard
    x = np.clip(x, 0, 1) ** (1 / 2.2)
    im = Image.fromarray((x * 255).astype(np.uint8)).resize((cw, ch), Image.BILINEAR)
    cx, cy = (i % cols) * cw, (i // cols) * (ch + 16)
    sheet.paste(im, (cx, cy + 16)); d.text((cx + 3, cy + 2), n, fill=(255, 255, 0))
sheet.save(out, quality=88)
