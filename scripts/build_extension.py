"""Build the Blender extension zips: one per platform, each with the scipy / numba / llvmlite wheels it needs.

    python scripts/build_extension.py [--blender-ext PATH] [--platforms linux-x64 ...]

Assembles build/extension/ = blender_extension/* + src/physical_lens_flare as ./engine + ./wheels/*.whl, writes the wheel
list into the manifest, then runs Blender's own extension tool (`blender_ext.py build --split-platforms`, which ships with
Blender and the bpy wheel; `blender --command extension build` is the same) and `validate`. Zips land in dist/.
Wheels come from PyPI for Blender 5's Python 3.13. numpy is not bundled: Blender ships it.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "extension"
DIST = ROOT / "dist"
PY = "3.13"
PACKAGES = ["scipy==1.18.1", "numba==0.68.1", "llvmlite==0.50.0"]
PLATFORM_TAGS = {                    # Blender platform -> pip --platform tags (pip picks the first one it can)
    "linux-x64": ["manylinux_2_28_x86_64"],
    "windows-x64": ["win_amd64"],
    "macos-arm64": ["macosx_14_0_arm64", "macosx_12_0_arm64", "macosx_11_0_arm64"],
}


def find_blender_ext():
    import importlib.util
    spec = importlib.util.find_spec("bpy")
    if spec and spec.submodule_search_locations:
        for p in Path(list(spec.submodule_search_locations)[0]).glob("*/scripts/addons_core/bl_pkg/cli/blender_ext.py"):
            return p
    return None


def download_wheels(platform, dest):
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--no-deps", "--python-version", PY,
           "-d", str(dest)]
    for t in PLATFORM_TAGS[platform]:
        cmd += ["--platform", t]
    subprocess.run(cmd + PACKAGES, check=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender-ext", type=Path, default=None, help="path to blender_ext.py (default: from the bpy module)")
    ap.add_argument("--platforms", nargs="+", default=list(PLATFORM_TAGS))
    a = ap.parse_args(argv)
    tool = a.blender_ext or find_blender_ext()
    if tool is None:
        sys.exit("blender_ext.py not found: pip install bpy, or pass --blender-ext <Blender>/5.x/scripts/addons_core/"
                 "bl_pkg/cli/blender_ext.py")
    shutil.rmtree(BUILD, ignore_errors=True)
    shutil.copytree(ROOT / "blender_extension", BUILD, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "src" / "physical_lens_flare", BUILD / "engine",
                    ignore=shutil.ignore_patterns("__pycache__", "blender_rig.py"))
    wheels = []
    for p in a.platforms:
        download_wheels(p, BUILD / "wheels")
    wheels = sorted(f"./wheels/{w.name}" for w in (BUILD / "wheels").glob("*.whl"))
    man = BUILD / "blender_manifest.toml"
    text = man.read_text()
    text = re.sub(r"^platforms = .*$", "platforms = [" + ", ".join(f'"{p}"' for p in a.platforms) + "]", text, flags=re.M)
    text = re.sub(r"^wheels = \[\]$", "wheels = [\n" + "".join(f'  "{w}",\n' for w in wheels) + "]", text, flags=re.M)
    man.write_text(text)
    DIST.mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(tool), "validate", str(BUILD)], check=True)
    subprocess.run([sys.executable, str(tool), "build", "--source-dir", str(BUILD), "--output-dir", str(DIST),
                    "--split-platforms"], check=True)
    for z in sorted(DIST.glob("physical_lens_flare-*.zip")):
        print(f"{z.relative_to(ROOT)}  {z.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
