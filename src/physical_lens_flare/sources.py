"""Flare sources: from any camera + light description to the quantities the flare engine needs. No Blender import here.

The engine needs, per light: the direction the light travels in the camera frame (``d_cam``), the energy of its in-focus
image in plate units (``E_src``, the sum of its pixels in a scene-linear render), and the in-focus image itself whenever
the render does not already contain it (Blender sun lamps and, by default, point and spot lights are invisible to camera
rays; the starburst and veiling glare come from convolving the plate, so the source must be in it).

Light units (measured in Blender 5.3 Cycles, research/scene_lights/REPORT.md):

- sun lamp: irradiance normal to the light E = strength * 2^exposure * colour * temperature_colour (W/m^2, plate radiance
  units: a white Lambertian plane facing it renders E / pi);
- point and spot: radiant intensity I = power * 2^exposure * colour * temperature_colour / (4 pi) (W/sr), the spot's cone
  multiplies it (``spot_factor``); irradiance at the camera E = I / d^2;
- an in-focus image of irradiance E arriving at angle theta off axis holds E * f_px^2 / cos^3(theta) in plate units
  (pixel-sum), because a pixel subtends (1/f_px)^2 cos^3(theta) sr.

Coordinates follow docs/V3_ARCHITECTURE.md: camera frame +x right, +y up, +z from the scene toward the sensor (Blender's
camera-local axes); image positions are continuous, origin at the top-left CORNER of the top-left pixel, y down.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

SUN_LIMB_U = 0.6        # linear limb-darkening coefficient of the visible solar disc (research/scene_v3/REPORT.md)
POINT_SPLAT_PX = 0.75   # sources whose image radius is below this are splatted as a point (bilinear)
MAX_DISC_SAMPLES = 250_000   # cap on subsamples rasterised per disc (the hero sun, r ~ 12 px at 1080p, uses ~120k)

Visibility = Callable[[np.ndarray], np.ndarray]   # (N, 3) unit camera->light directions, camera frame -> (N,) in [0, 1]


@dataclass(frozen=True)
class CameraModel:
    """Ideal pinhole camera, principal point at the image centre, square pixels.

    ``sensor_width_mm`` is the HORIZONTAL extent of the image on the sensor (resolve Blender's sensor fit first,
    ``from_blender_fit``)."""
    width: int
    height: int
    focal_mm: float
    sensor_width_mm: float

    @classmethod
    def from_blender_fit(cls, width, height, focal_mm, sensor_width_mm, sensor_height_mm=None, sensor_fit="AUTO",
                         pixel_aspect=1.0):
        """Blender's camera: AUTO applies sensor_width to the larger image dimension, HORIZONTAL to x, VERTICAL applies
        sensor_height to y."""
        if abs(pixel_aspect - 1.0) > 1e-6:
            raise ValueError("non-square pixels are not supported")
        if sensor_fit == "VERTICAL":
            sw = float(sensor_height_mm) * width / height
        elif sensor_fit == "HORIZONTAL" or width >= height:
            sw = float(sensor_width_mm)
        else:
            sw = float(sensor_width_mm) * width / height
        return cls(int(width), int(height), float(focal_mm), sw)

    @property
    def sensor_height_mm(self) -> float:
        return self.sensor_width_mm * self.height / self.width

    @property
    def pitch_mm(self) -> float:
        return self.sensor_width_mm / self.width

    @property
    def f_px(self) -> float:
        return self.focal_mm / self.pitch_mm

    def project(self, d_cam) -> tuple[float, float] | None:
        """Image position of a distant light travelling along d_cam; None when the light is behind the camera."""
        c = -np.asarray(d_cam, np.float64)
        if c[2] >= 0:
            return None
        return (self.width / 2 + self.f_px * c[0] / -c[2], self.height / 2 - self.f_px * c[1] / -c[2])

    def ray_dirs(self, x, y) -> np.ndarray:
        """Unit camera->scene directions (camera frame) through continuous image points x, y (arrays)."""
        dx = (np.asarray(x, np.float64) - self.width / 2) / self.f_px
        dy = -(np.asarray(y, np.float64) - self.height / 2) / self.f_px
        v = np.stack([dx, dy, -np.ones_like(dx)], -1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def in_frame(self, xy) -> bool:
        return xy is not None and 0 <= xy[0] < self.width and 0 <= xy[1] < self.height


@dataclass
class FlareSource:
    """One light as the flare engine sees it.

    E_src_rgb: energy of its visible, in-frame in-focus image in plate units (pixel sum); ghosts scale with it.
    plate_add: (y0, x0, patch) radiance to ADD to the plate (the in-focus image the render lacks), or None when the
    render already contains the source. xy_px: continuous image position of the source centre."""
    name: str
    kind: str
    d_cam: np.ndarray
    xy_px: tuple[float, float] | None
    E_src_rgb: np.ndarray
    E_src_unoccluded_rgb: np.ndarray
    visible_fraction: float
    in_frame_fraction: float
    plate_add: Optional[tuple[int, int, np.ndarray]] = None
    warnings: list[str] = field(default_factory=list)

    @property
    def casts_flare(self) -> bool:
        return self.in_frame_fraction > 0 and float(np.max(self.E_src_rgb)) > 0

    def summary(self) -> dict:
        return {"name": self.name, "kind": self.kind, "xy_px": None if self.xy_px is None else [float(v) for v in self.xy_px],
                "E_src_rgb": [float(v) for v in self.E_src_rgb], "visible_fraction": round(self.visible_fraction, 4),
                "in_frame_fraction": round(self.in_frame_fraction, 4), "inserted_in_plate": self.plate_add is not None,
                "warnings": list(self.warnings)}


# ------------------------------------------------------------------ light units
def effective_color(energy, color=(1.0, 1.0, 1.0), exposure=0.0, temperature_color=None):
    """Blender light: energy * 2^exposure * colour (* blackbody temperature colour when use_temperature)."""
    c = np.asarray(color, np.float64)[:3] * float(energy) * 2.0 ** float(exposure)
    if temperature_color is not None:
        c = c * np.asarray(temperature_color, np.float64)[:3]
    return c


def point_intensity(power_rgb):
    """Point / spot light power (W, per channel) -> radiant intensity (W/sr). Measured: Cycles uses P / (4 pi)."""
    return np.asarray(power_rgb, np.float64) / (4.0 * math.pi)


def spot_factor(cos_angle, spot_size_rad, spot_blend):
    """Spot cone: 1 inside, 0 outside spot_size/2, smoothstep over the outer blend * (1 - cos(spot_size/2)) in cosine.
    Checked against a Cycles render (research/scene_lights)."""
    ch = math.cos(spot_size_rad / 2)
    t = cos_angle - ch
    if t <= 0:
        return 0.0
    w = (1.0 - ch) * spot_blend
    if w <= 0 or t >= w:
        return 1.0
    u = t / w
    return u * u * (3 - 2 * u)


def image_energy(E_perp_rgb, d_cam, camera: CameraModel):
    """Irradiance arriving along d_cam -> energy of its in-focus image in plate units (pixel sum, unoccluded, whole disc)."""
    cos_t = float(np.asarray(d_cam, np.float64)[2])
    if cos_t <= 0:
        return np.zeros(3)
    return np.asarray(E_perp_rgb, np.float64) * camera.f_px ** 2 / cos_t ** 3


# ------------------------------------------------------------------ in-focus image of a disc source
def _disc_frame(s):
    """Orthonormal (e1, e2) perpendicular to unit vector s."""
    a = np.array([0.0, 0.0, 1.0]) if abs(s[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(s, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(s, e1)


def _disc_samples(s, rho, n=4096):
    """Deterministic equal-area samples of a cone of half angle rho around s (unit vectors), and their normalised radius q."""
    i = np.arange(n) + 0.5
    ct = 1.0 - i / n * (1.0 - math.cos(rho))
    ph = i * math.pi * (3.0 - math.sqrt(5.0))
    st = np.sqrt(np.maximum(0.0, 1.0 - ct * ct))
    e1, e2 = _disc_frame(s)
    d = s[None] * ct[:, None] + (e1[None] * np.cos(ph)[:, None] + e2[None] * np.sin(ph)[:, None]) * st[:, None]
    return d, st / max(math.sin(rho), 1e-12)


def disc_source(camera: CameraModel, d_cam, E_perp_rgb, angular_radius_rad, *, limb_u=0.0,
                visibility: Visibility | None = None, subsamples=8, name="light", kind="disc", in_plate=False):
    """In-focus image of a uniform (limb_u = 0) or limb-darkened disc source of irradiance E_perp_rgb (normal to the light)
    seen along d_cam, through the pinhole, with partial occlusion from ``visibility``.

    The disc radiance is E_perp / Omega * limb(q), limb normalised to mean 1 over the disc, so the whole disc integrates to
    E_perp (the same construction as the hero plates' SunDisc pass). Returns a FlareSource whose E_src is the sum of the
    visible in-frame pixels; plate_add carries the image unless ``in_plate`` (the render already shows the source)."""
    d_cam = np.asarray(d_cam, np.float64)
    d_cam = d_cam / np.linalg.norm(d_cam)
    s = -d_cam                                          # camera -> light
    E_perp = np.asarray(E_perp_rgb, np.float64)
    rho = max(float(angular_radius_rad), 0.0)
    xy = camera.project(d_cam)
    E_total = image_energy(E_perp, d_cam, camera)
    W, H = camera.width, camera.height
    src = FlareSource(name, kind, d_cam, xy, np.zeros(3), E_total, 0.0, 0.0)
    if xy is None:
        return src
    # in-frame and visible fractions from angular samples of the disc (independent of the pixel grid)
    if rho > 0:
        dirs, q = _disc_samples(s, rho)
        limb = (1 - limb_u + limb_u * np.sqrt(np.clip(1 - q * q, 0, 1))) / (1 - limb_u / 3)
    else:
        dirs, limb = s[None], np.ones(1)
    front = dirs[:, 2] < 0
    px = camera.width / 2 + camera.f_px * dirs[:, 0] / np.where(front, -dirs[:, 2], 1)
    py = camera.height / 2 - camera.f_px * dirs[:, 1] / np.where(front, -dirs[:, 2], 1)
    inside = front & (px >= 0) & (px < W) & (py >= 0) & (py < H)
    src.in_frame_fraction = float((limb * inside).sum() / limb.sum())
    vis_all = np.ones(len(dirs)) if visibility is None else np.asarray(visibility(dirs), np.float64)
    src.visible_fraction = float((limb * vis_all).sum() / limb.sum())
    if src.in_frame_fraction <= 0:
        return src

    r_px = camera.f_px * math.tan(rho) / max(-s[2], 1e-9) if rho > 0 else 0.0
    if r_px < POINT_SPLAT_PX:
        # point-like: bilinear splat of the visible in-frame energy at the image position
        E = E_total * src.visible_fraction * src.in_frame_fraction
        fx, fy = xy[0] - 0.5, xy[1] - 0.5
        x0, y0 = int(math.floor(fx)), int(math.floor(fy))
        patch = np.zeros((2, 2, 3))
        tx, ty = fx - x0, fy - y0
        for j, wy in ((0, 1 - ty), (1, ty)):
            for i, wx in ((0, 1 - tx), (1, tx)):
                if 0 <= x0 + i < W and 0 <= y0 + j < H:
                    patch[j, i] = E * wx * wy
        src.E_src_rgb = patch.sum((0, 1))
        if not in_plate:
            src.plate_add = (y0, x0, patch.astype(np.float32))
        return src

    # extended: rasterise with k x k subsamples per pixel inside the disc's bounding box (clipped to the frame)
    pad = 2
    bx0, bx1 = max(0, int(math.floor(xy[0] - r_px * 1.5)) - pad), min(W, int(math.ceil(xy[0] + r_px * 1.5)) + pad)
    by0, by1 = max(0, int(math.floor(xy[1] - r_px * 1.5)) - pad), min(H, int(math.ceil(xy[1] + r_px * 1.5)) + pad)
    area = max(1, (bx1 - bx0) * (by1 - by0))
    k = int(max(2, min(subsamples, math.sqrt(MAX_DISC_SAMPLES / area))))   # visibility may cost one ray per sample
    o = (np.arange(k) + 0.5) / k
    X = (np.arange(bx0, bx1)[None, :, None, None] + o[None, None, None, :]) * np.ones((by1 - by0, 1, k, 1))
    Y = (np.arange(by0, by1)[:, None, None, None] + o[None, None, :, None]) * np.ones((1, bx1 - bx0, 1, k))
    dirs = camera.ray_dirs(X, Y)
    cosg = dirs @ s
    q = np.sqrt(np.maximum(0.0, 1 - cosg * cosg)) / max(math.sin(rho), 1e-12)
    ins = (q < 1) & (cosg > 0)
    a = np.zeros(ins.shape)
    a[ins] = (1 - limb_u + limb_u * np.sqrt(np.clip(1 - q[ins] ** 2, 0, 1))) / (1 - limb_u / 3)
    if visibility is not None and ins.any():
        a[ins] *= np.asarray(visibility(dirs[ins]), np.float64)
    omega = 2 * math.pi * (1 - math.cos(rho))
    patch = a.mean((2, 3))[..., None] * (E_perp / omega)[None, None, :]
    src.E_src_rgb = patch.sum((0, 1))
    if not in_plate:
        src.plate_add = (by0, bx0, patch.astype(np.float32))
    return src


def add_to_plate(hdr, sources):
    """Copy of the (H, W, 3) plate with every source's missing in-focus image added."""
    out = np.array(hdr[..., :3], np.float32, copy=True)
    H, W = out.shape[:2]
    for s in sources:
        if s.plate_add is None:
            continue
        y0, x0, p = s.plate_add
        ys, xs = slice(max(y0, 0), min(y0 + p.shape[0], H)), slice(max(x0, 0), min(x0 + p.shape[1], W))
        out[ys, xs] += p[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
    return out


# ------------------------------------------------------------------ light descriptions -> sources
def sun_source(camera: CameraModel, d_cam, irradiance_rgb, angular_diameter_rad, *, visibility=None, limb_u=SUN_LIMB_U,
               name="sun", in_plate=False):
    """Sun lamp (or any distant disc). Lamp angle is the disc diameter. Warns when the disc is far larger than the sun."""
    src = disc_source(camera, d_cam, irradiance_rgb, angular_diameter_rad / 2, limb_u=limb_u, visibility=visibility,
                      name=name, kind="sun", in_plate=in_plate)
    if math.degrees(angular_diameter_rad) > 2.0:
        src.warnings.append(f"{name}: angle {math.degrees(angular_diameter_rad):.1f} deg is much wider than the real sun "
                            "(0.53 deg); the ghosts are traced for a point source and stay sharp")
    return src


def local_source(camera: CameraModel, pos_cam_m, intensity_rgb, radius_m=0.0, *, visibility=None, name="light",
                 kind="point", in_plate=False):
    """Point / spot light at pos_cam_m (camera frame, metres) of radiant intensity toward the camera intensity_rgb (W/sr)."""
    p = np.asarray(pos_cam_m, np.float64)
    d = float(np.linalg.norm(p))
    if d <= max(radius_m, 1e-6):
        src = FlareSource(name, kind, np.array([0, 0, 1.0]), None, np.zeros(3), np.zeros(3), 0.0, 0.0)
        src.warnings.append(f"{name}: the camera is inside or touching the light")
        return src
    E = np.asarray(intensity_rgb, np.float64) / d ** 2
    rho = math.asin(min(1.0, radius_m / d)) if radius_m > 0 else 0.0
    return disc_source(camera, -p / d, E, rho, limb_u=0.0, visibility=visibility, name=name, kind=kind,
                       in_plate=in_plate)


def pass_source(camera: CameraModel, d_cam, pass_rgb, E_perp_rgb, angular_diameter_rad, *, limb_u=SUN_LIMB_U, name="sun",
                kind="sun"):
    """Sun whose in-focus image the renderer produced in a separate pass (an AOV of the disc radiance gated to camera rays,
    the hero scene's SunDisc construction). Occlusion, alpha-mapped leaves, depth of field and the pixel filter are then
    exactly the renderer's. E_src is the pass's energy; the pass is what gets added to the plate."""
    src = sun_source(camera, d_cam, E_perp_rgb, angular_diameter_rad, limb_u=limb_u, name=name, in_plate=True)
    src.kind = kind
    img = np.asarray(pass_rgb, np.float32)[..., :3]
    E = img.sum((0, 1), dtype=np.float64)
    full = src.E_src_unoccluded_rgb * src.in_frame_fraction
    c = int(np.argmax(full))
    src.E_src_rgb = E
    src.visible_fraction = float(E[c] / full[c]) if full[c] > 0 else 0.0
    src.plate_add = (0, 0, img) if E.max() > 0 else None
    return src
