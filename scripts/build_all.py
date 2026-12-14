"""End-to-end offline asset pipeline: optics ray tracer -> Fraunhofer diffraction -> 128px sprites & CIE pyramid.

Run from repository root:
    python scripts/build_all.py

Then rebuild packed Blender 5.0 .blend files & run the --disable-autoexec occlusion sweep:
    blender --background --disable-autoexec --python scripts/build_showcase.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from physical_lens_flare import diffraction_engine, exr_io, fast_assets, optics_engine


def build_128_ghost_sprites() -> int:
    """Area-preserving 2x2 downsample of 256x256 ghost sprites -> 128x128 for lean GPU VRAM."""
    out_dir = REPO_ROOT / "assets" / "ghosts_128"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(REPO_ROOT / "assets" / "ghosts" / "ghost_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    count = 0
    for g in manifest["ghosts"][:15]:
        for reg in g["regimes"]:
            src_path = REPO_ROOT / reg["file"]
            arr = exr_io.read_exr(src_path)[..., :3]
            ds = 0.25 * (arr[0::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 0::2] + arr[1::2, 1::2])
            ds[0, :] = 0.0
            ds[-1, :] = 0.0
            ds[:, 0] = 0.0
            ds[:, -1] = 0.0
            exr_io.write_exr(out_dir / src_path.name, ds.astype(np.float32))
            count += 1
    print(f"Built {count} energy-preserving 128x128 ghost EXR sprites in {out_dir}")
    return count


def main() -> None:
    print("[1/4] Running 3D non-paraxial 2-bounce optical ray tracer...")
    optics_engine.run_pipeline(REPO_ROOT)

    print("[2/4] Running 100-wavelength Fraunhofer diffraction & CIE veiling glare synthesis...")
    diffraction_engine.main()

    print("[3/4] Downsampling 128x128 GPU-lean ghost sprites...")
    build_128_ghost_sprites()

    print("[4/4] Packing float32 ghost atlas & fitting 3-level CIE veiling pyramid...")
    fast_assets.build_packed_ghost_atlas(max_ghosts=15)
    fast_assets.fit_cie_veiling_pyramid()
    print("Offline build complete. Next: blender --background --disable-autoexec --python scripts/build_showcase.py")


if __name__ == "__main__":
    main()
