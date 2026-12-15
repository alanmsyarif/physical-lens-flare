"""v3 camera chain: HDR plate -> lens (vignetting, PSF + veil convolution, lateral CA, ghosts) -> sensor -> AgX.

Contract: docs/V3_ARCHITECTURE.md. Images are (H, W, 3) linear Rec.709, row 0 = top. Kernels come from
`diffraction_engine` (pixel-scale PSF, veil); ghost layers are unit-source-energy transfer images from the optics side.
No fudge gains: every constant below is a sensor/lens quantity (REPORT.md in research/imaging_v3/).
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

from . import exr_io

BLENDER_EXE = os.environ.get("BLENDER_EXE", r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")


@dataclass(frozen=True)
class Sensor:
    """Full-frame BSI CMOS, Sony A7R III class (4.51 um photosites). One delivered pixel bins (pitch/photosite)^2 of them:
    capacity adds, read noise adds in quadrature, PRNU averages down. Read noise is two anchors (ISO 100, ISO 800) with
    log-ISO interpolation: approximate, see REPORT.md. Blooming is not modelled (per-photosite CMOS readout)."""
    photosite_um: float = 4.51
    fwc_e: float = 52000.0
    base_iso: float = 100.0
    read_e: tuple = (4.3, 1.9)
    prnu: float = 0.005
    prnu_seed: int = 0

    def read_noise(self, iso):
        return float(np.interp(math.log2(iso / self.base_iso), [0.0, 3.0], self.read_e))


# ------------------------------------------------------------------ convolution
def convolve_fft(img, kernel):
    """Exact linear 'same' convolution of img (H,W,3) with kernel (ky,kx,3), kernel centre at (ky//2, kx//2): float64
    FFT padded to >= H+cy, W+cx so nothing wraps (offsets beyond the frame cannot land in it and are cropped)."""
    H, W = img.shape[:2]
    cy, cx = min(kernel.shape[0] // 2, H - 1), min(kernel.shape[1] // 2, W - 1)
    y0, x0 = kernel.shape[0] // 2 - cy, kernel.shape[1] // 2 - cx
    kernel = kernel[y0:y0 + 2 * cy + 1, x0:x0 + 2 * cx + 1]
    ny, nx = sfft.next_fast_len(H + cy, real=True), sfft.next_fast_len(W + cx, real=True)
    out = np.empty((H, W, 3), np.float32)
    for c in range(3):
        kp = np.zeros((ny, nx))
        kp[:2 * cy + 1, :2 * cx + 1] = kernel[..., c]
        ip = np.zeros((ny, nx))
        ip[:H, :W] = img[..., c]
        res = sfft.irfft2(sfft.rfft2(ip, workers=-1) * sfft.rfft2(np.roll(kp, (-cy, -cx), (0, 1)), workers=-1),
                          s=(ny, nx), workers=-1)
        out[..., c] = res[:H, :W]
    return out


# ------------------------------------------------------------------ lens-side maps
def vignette_map(spec, width, height, f_number, efl_mm=50.0, sensor_width_mm=36.0):
    """Relative illumination (H,W), 1 on axis. spec: None -> ideal-lens cos^4 placeholder; ndarray (H,W); or
    callable(width, height, f_number) -> (H,W) (e.g. optics_engine.relative_illumination with the lens bound)."""
    if spec is None:
        pitch = sensor_width_mm / width
        y = (np.arange(height)[:, None] - (height - 1) / 2) * pitch
        x = (np.arange(width)[None, :] - (width - 1) / 2) * pitch
        return (1.0 / (1.0 + (x * x + y * y) / efl_mm ** 2) ** 2).astype(np.float32)  # cos^4 = (1 + tan^2)^-2
    return np.asarray(spec(width, height, f_number) if callable(spec) else spec, np.float32)


_LCA_COORDS: list = []           # [(lca, H, W, pitch, coords)]: the last frame's sample positions (they only depend on these)


def _lca_coords(lca, H, W, pitch):
    for e in _LCA_COORDS:
        if e[0] is lca and e[1:4] == (H, W, pitch):
            return e[4]
    dy, dx = np.mgrid[:H, :W].astype(np.float64)
    dy -= (H - 1) / 2
    dx -= (W - 1) / 2
    r = np.hypot(dx, dy) * pitch

    def scale(c, rr):
        return np.asarray(lca(rr))[c] if callable(lca) else np.interp(rr, lca["r_ref_mm"], lca["rgb_scale"][c])

    coords = []
    for c in range(3):
        s = scale(c, r / scale(c, r))  # out(r*s(r)) = in(r): invert with one fixed-point step
        coords.append(((H - 1) / 2 + dy / s, (W - 1) / 2 + dx / s))
    _LCA_COORDS[:] = [(lca, H, W, pitch, coords)]
    return coords


def lateral_ca(img, lca, pixel_pitch_mm):
    """Radial per-channel image-height scaling about the frame centre. lca: dict from optics_engine.lateral_color_map
    (r_ref_mm, rgb_scale (3, n_r)) or callable(r_mm) -> (3, ...) scales; scale s means reference radius r lands at r*s.
    Bilinear resampling (cubic would ring on HDR highlights)."""
    H, W = img.shape[:2]
    out = np.empty_like(img)
    for c, (yy, xx) in enumerate(_lca_coords(lca, H, W, float(pixel_pitch_mm))):
        out[..., c] = ndimage.map_coordinates(img[..., c], [yy, xx], order=1, mode="nearest")
    return out


# ------------------------------------------------------------------ sensor
def _demosaic_bilinear(mosaic):
    """RGGB mosaic (H,W) -> (H,W,3) by normalised bilinear interpolation."""
    H, W = mosaic.shape
    mask = np.zeros((H, W, 3))
    mask[0::2, 0::2, 0] = mask[0::2, 1::2, 1] = mask[1::2, 0::2, 1] = mask[1::2, 1::2, 2] = 1
    k = np.ones((3, 3))
    out = np.empty((H, W, 3), np.float32)
    for c in range(3):
        num = ndimage.convolve(mosaic * mask[..., c], k, mode="mirror")
        den = ndimage.convolve(mask[..., c], k, mode="mirror")
        out[..., c] = np.where(mask[..., c] > 0, mosaic, num / den)
    return out


def sensor_capture(linear, exposure, iso, pixel_pitch_mm, rng, sensor=Sensor(), bayer=False, noise=True):
    """Photo-electrons -> shot noise (Poisson) + PRNU + full-well clip + read noise -> back to scene units.
    Electrons = linear * exposure * e_sat with e_sat = binned FWC * base_iso / iso (gain moves the clip, not the electrons);
    output = electrons / (exposure * e_sat), so it clips at 1/exposure."""
    n_bin = (pixel_pitch_mm * 1e3 / sensor.photosite_um) ** 2
    e_sat = n_bin * sensor.fwc_e * sensor.base_iso / iso
    sig_read = math.sqrt(n_bin) * sensor.read_noise(iso)
    H, W = linear.shape[:2]
    prnu = np.random.default_rng(sensor.prnu_seed)
    chans = []
    if bayer:  # one sample per site, RGGB
        m = np.zeros((H, W))
        m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2] = linear[0::2, 0::2, 0], linear[0::2, 1::2, 1], linear[1::2, 0::2, 1], linear[1::2, 1::2, 2]
        chans = [m]
    else:
        chans = [linear[..., c].astype(np.float64) for c in range(3)]
    res = []
    for ch in chans:
        lam = np.maximum(ch, 0.0) * exposure * e_sat
        if noise:
            lam *= 1.0 + sensor.prnu / math.sqrt(n_bin) * prnu.standard_normal(lam.shape)
            full = lam > 1.2 * e_sat  # far above the well: clipped anyway, skip sampling
            e = np.where(full, e_sat, rng.poisson(np.where(full, 0.0, lam)).astype(np.float64))
            e = np.minimum(e, e_sat) + sig_read * rng.standard_normal(lam.shape)
        else:
            e = lam
        res.append(np.clip(e, 0.0, e_sat) / (exposure * e_sat))
    return _demosaic_bilinear(res[0]) if bayer else np.stack(res, -1).astype(np.float32)


# ------------------------------------------------------------------ the chain
_KERNEL: list = []               # [(psf, veil, glare_gain, kernel)]: the last combined kernel (100 MB arrays at 1080p)


def _glare_kernel(psf, veil, glare_gain):
    """(1 - g eps) psf + g veil, eps = the veil's energy per channel; kept for the next frame with the same inputs."""
    for e in _KERNEL:
        if e[0] is psf and e[1] is veil and e[2] == glare_gain:
            return e[3]
    eps = veil.sum((0, 1), dtype=np.float64).astype(np.float32)
    if glare_gain == 1.0:
        kernel = psf * (1.0 - eps) + veil
    else:
        if np.max(eps) * glare_gain >= 1.0:
            raise ValueError(f"glare_gain {glare_gain} puts all of the light into the veil; lower it")
        kernel = psf * (1.0 - eps * np.float32(glare_gain)) + veil * np.float32(glare_gain)
    _KERNEL[:] = [(psf, veil, glare_gain, kernel)]
    return kernel


def apply_camera_chain(hdr_rgb_linear, sources, psf, veil, f_number=5.6, iso=100.0, exposure=1.0 / 16.0, seed=0, *,
                       efl_mm=50.0, sensor_width_mm=36.0, vignette=None, lca=None, sensor=Sensor(), bayer=False,
                       noise=True, ghost_gain=1.0, glare_gain=1.0):
    """HDR plate (H,W,3, scene-linear) -> camera image (H,W,3 float32, scene-linear, clipped at 1/exposure).

    sources: list of dict(xy_px=(x, y), E_src_rgb=(r,g,b), ghost_layer=(H,W,3) unit-source-energy transfer image).
    psf, veil: diffraction_engine.spectral_psf / veiling_psf kernels (psf sums to 1, veil to its energy eps).
    Order: relative illumination on the plate (scales each source's total energy), convolve with (1-eps)*psf + veil,
    lateral CA, + sum E_src * RI(source) * ghost layer (ghosts come from the real-glass tracer: already carry their CA),
    then the sensor. exposure: scene value 1/exposure fills the well (the clip). iso: sets the well in electrons
    (noise), f_number/efl_mm/vignette/lca come from the optics side.
    ghost_gain, glare_gain: ARTISTIC multipliers (1 = physical). ghost_gain scales every ghost layer; glare_gain scales the
    veiling-glare kernel's energy eps, taken from / given back to the core PSF so total energy is conserved."""
    img = np.asarray(hdr_rgb_linear, np.float32)
    H, W = img.shape[:2]
    pitch = sensor_width_mm / W
    ri = vignette_map(vignette, W, H, f_number, efl_mm, sensor_width_mm)
    kernel = psf if veil is None else _glare_kernel(psf, veil, float(glare_gain))
    out = convolve_fft(img * ri[..., None], kernel)
    if lca is not None:
        out = lateral_ca(out, lca, pitch)
    for s in sources:
        if s.get("ghost_layer") is None:
            continue
        x, y = (int(np.clip(round(v), 0, n - 1)) for v, n in zip(s["xy_px"], (W, H)))
        out += (np.asarray(s["E_src_rgb"], np.float32) * (ri[y, x] * np.float32(ghost_gain))) * np.asarray(s["ghost_layer"], np.float32)
    return sensor_capture(out, exposure, iso, pitch, np.random.default_rng(seed), sensor, bayer, noise)


# ------------------------------------------------------------------ display transform
_AGX_SCRIPT = '''import sys, bpy
src, dst, ev = sys.argv[sys.argv.index("--") + 1:][:3]
sc = bpy.context.scene
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "None"
sc.view_settings.exposure = float(ev); sc.view_settings.gamma = 1.0
sc.display_settings.display_device = "sRGB"
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"; sc.render.image_settings.color_depth = "8"
img = bpy.data.images.load(src); img.colorspace_settings.name = "Linear Rec.709"
img.save_render(dst, scene=sc)
'''


def to_display_agx(linear, out_png, exposure_ev=0.0, blender=BLENDER_EXE):
    """Scene-linear Rec.709 (H,W,3) -> Blender's real AgX view transform (headless) -> 8-bit sRGB PNG. Returns the path."""
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        exr, script = Path(td) / "in.exr", Path(td) / "agx.py"
        exr_io.write_exr(exr, np.asarray(linear, np.float32))
        script.write_text(_AGX_SCRIPT)
        subprocess.run([blender, "-b", "--factory-startup", "--python", str(script), "--", str(exr), str(out_png), str(exposure_ev)],
                       check=True, capture_output=True, text=True, timeout=600)
    return out_png
