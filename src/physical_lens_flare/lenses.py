"""Lens variants a photographer can actually choose: the same patent lens with another coating era, a filter screwed on in
front, and a cleaner or dirtier front element. Each variant is a modified copy of the lens document; nothing is
art-directed: coatings are thin-film recipes run through the same TMM, the filter is a glass plate traced like every other
surface, dust is the PSF's MIL-STD-1246C level.

    spec = LensSpec(coating="single", front_filter="uncoated", dust_level=500)
    lens = spec.build(f_number=2.8)
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import optics_engine as oe

DEFAULT_LENS = Path(__file__).resolve().parent / "data" / "us3560079_ex1.json"

COATINGS = {
    "multi": "modern multicoat (as designed: 2-5 layers, ~0.2-0.3 % per surface)",
    "single": "single-layer MgF2, quarter wave at 550 nm (standard 1950s-70s coating, ~1.3 % per surface)",
    "none": "uncoated glass (pre-1940s, ~4-6 % per surface)",
}
FILTERS = {
    "none": "no filter",
    "coated": "2 mm N-BK7 protective filter, multicoated, 4 mm in front of the lens",
    "uncoated": "2 mm N-BK7 protective filter, uncoated (a cheap filter), 4 mm in front of the lens",
}
FILTER_T_MM, FILTER_GAP_MM, FILTER_SEMI_DIAM_MM = 2.0, 4.0, 24.0
MGF2_QW_NM = 550.0 / (4.0 * 1.3810)          # quarter wave at 550 nm, n(MgF2, 550 nm) = 1.371 + 0.003 / 0.55^2


@dataclass(frozen=True)
class LensSpec:
    json_path: str = str(DEFAULT_LENS)
    coating: str = "multi"
    front_filter: str = "none"
    dust_level: float | None = 300.0       # MIL-STD-1246C level of the front element (None = perfectly clean)
    roughness_nm: float = 1.5               # polished-surface roughness, nm rms (diffraction_engine)
    vgi_pct: float = 1.0                    # veiling glare index, % (ISO 9358; published 50 mm primes 0.3-3 %)
    sensor_reflectance: float | None = None # None = the lens document's value (0.05, an assumption)

    def __post_init__(self):
        if self.coating not in COATINGS:
            raise ValueError(f"coating must be one of {sorted(COATINGS)}")
        if self.front_filter not in FILTERS:
            raise ValueError(f"front_filter must be one of {sorted(FILTERS)}")

    @property
    def is_default_optics(self) -> bool:
        return self.coating == "multi" and self.front_filter == "none" and self.sensor_reflectance is None

    def doc(self) -> dict:
        return _doc(self.json_path, self.coating, self.front_filter, self.sensor_reflectance)

    def build(self, f_number=None) -> oe.LensSystem:
        if self.is_default_optics:
            return oe.build_lens_from_json(self.json_path, f_number=f_number)   # the verified path, byte for byte
        return oe.build_lens_from_doc(self.doc(), f_number)


def as_spec(lens) -> LensSpec:
    if isinstance(lens, LensSpec):
        return lens
    return LensSpec(json_path=str(lens))


@lru_cache(maxsize=16)
def _doc(json_path: str, coating: str, front_filter: str, sensor_reflectance: float | None = None) -> dict:
    doc = json.loads(Path(json_path).read_text(encoding="utf-8"))
    doc = copy.deepcopy(doc)
    doc["coatings"]["SINGLE_MGF2"] = {"layers": [["MgF2", round(MGF2_QW_NM, 3)]], "note": COATINGS["single"]}
    if coating != "multi":
        for s in doc["surfaces"]:
            if s.get("group", "lens") == "lens" and s.get("coating") not in (None, "none", ""):
                s["coating"] = "SINGLE_MGF2" if coating == "single" else "none"
    if front_filter != "none":
        coat = "AR_STACK_BK7" if front_filter == "coated" else "none"
        base = {"R_mm": None, "semi_diam_mm": FILTER_SEMI_DIAM_MM, "is_stop": False, "group": "lens", "coating": coat}
        doc["surfaces"] = [
            {**base, "t_mm": FILTER_T_MM, "glass_catalog_name": "N-BK7", "glass_engine_key": "N-BK7", "label": "FILTER_front"},
            {**base, "t_mm": FILTER_GAP_MM, "glass_catalog_name": "AIR", "glass_engine_key": "AIR", "label": "FILTER_rear"},
        ] + doc["surfaces"]
    if sensor_reflectance is not None:
        for s in doc["surfaces"]:
            if s.get("is_sensor"):
                s["reflectance"] = float(sensor_reflectance)
    doc["variant"] = {"coating": COATINGS[coating], "front_filter": FILTERS[front_filter]}
    return doc
