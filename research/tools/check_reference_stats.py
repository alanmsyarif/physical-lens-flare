"""Smoke check of research/reference_photos/stats.json against facts known independently of the measurement code:
blade counts of the lenses (odd N -> 2N spikes, even N -> N) and the mirror-point ghost.  python -I research/tools/check_reference_stats.py"""
import json, os
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference_photos")
st = {p["file"].split(".")[0][:12]: p for p in json.load(open(os.path.join(root, "stats.json"), encoding="utf-8"))["photos"]}
known = {"Sunstar_tree": 18,   # Nikkor Z 50/1.4, 9 blades
         "Beilstein_-_": 10,   # Zeiss Loxia 2/35, 10 blades
         "Midnight_sun": 18,   # Nikon 28-300, 9 blades
         "Threading_th": 22}   # Sigma 24-70 Art, 11 blades
for k, n in known.items():
    got = st[k]["starburst"]["spike_count_est"]
    assert got == n, (k, got, n)
mirror = [g["t_along_axis"] for k in ("To_the_Sun", "Flickr_-_pau", "Sunset_of_Al", "20220204_S_d") for g in st[k]["ghosts"]["ghosts"]]
assert len(mirror) == 4 and all(-1.15 <= t <= -0.95 for t in mirror), mirror
print("ok: spike counts", known, "mirror ghosts t =", mirror)
