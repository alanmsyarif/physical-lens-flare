"""Named lens looks. Each is a real configuration of the same patent lens (coating era, filter, front-element dirt): no
look is art-directed. Which settings are exposed at all was chosen by measurement: research/controls/REPORT.md.

    spec = PRESETS["SEVENTIES"].spec()
    out, info = pipeline.render_flare(hdr, sources, camera, 5.6, lens_json=spec)
"""
from __future__ import annotations

from dataclasses import dataclass

from .lenses import LensSpec


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    description: str
    coating: str = "multi"
    front_filter: str = "none"
    dust: float = 300.0                     # MIL-STD-1246C level; 0 = spotless
    veiling_glare_pct: float = 1.0          # ISO 9358 veiling glare index; NOT derived from the coating (see REPORT)

    def spec(self) -> LensSpec:
        return LensSpec(coating=self.coating, front_filter=self.front_filter, dust_level=self.dust or None,
                        vgi_pct=self.veiling_glare_pct)

    def controls(self) -> dict:
        """The Advanced-panel values this look sets (the add-on's property names)."""
        return {"coating": self.coating, "front_filter": self.front_filter, "dust": self.dust,
                "veiling_glare": self.veiling_glare_pct}


PRESETS = {p.key: p for p in (
    Preset("MODERN", "Modern multicoat", "Today's prime as designed: faint ghosts, crisp sunstar"),
    Preset("SEVENTIES", "1970s single coat",
           "Single-layer MgF2: more and warmer ghosts, visible against a bright sky", coating="single"),
    Preset("VINTAGE", "Vintage uncoated", "Pre-war uncoated glass: strong ghosts and a milky veil", coating="none"),
    Preset("CHEAP_FILTER", "Cheap filter",
           "Modern lens with an uncoated protective filter: an extra ghost mirrored through the centre",
           front_filter="uncoated"),
    Preset("DIRTY", "Dirty front element", "Modern lens, dusty front glass: more glow around bright lights", dust=1000.0),
)}
