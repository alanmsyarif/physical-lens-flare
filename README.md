# Physically Based Lens Flare for Blender 5 (real 50 mm f/1.4 Double-Gauss)

Lens flare computed from one real, published lens and a real camera image chain, applied to scene-linear Cycles plates.
Goal and method: [`docs/DEEPER_BRIEF.md`](docs/DEEPER_BRIEF.md). Module contract and APIs: [`docs/V3_ARCHITECTURE.md`](docs/V3_ARCHITECTURE.md).

![hero_A, preview quality](docs/images/v3_hero_A_preview.png)

## What it models

- **Lens:** US 3,560,079 Example 1 (Nikon, 1971), modified Gauss, 7 elements / 5 groups, F:1.4, scaled to 50 mm.
  Catalogue Schott glasses matched by nd/νd. Verified independently with `rayoptics`: EFL 49.9994 mm (−0.001 %), F/# 1.4000.
- **Ghosts:** every two-bounce path (120 lens pairs and 16 sensor-stack pairs) is traced per frame, with no baked angle regimes.
  - 31 wavelengths, Sellmeier dispersion, per-ray thin-film reflectance at the local incidence angle, realistic multicoat recipes.
  - A 9-blade curved iris whose roundness changes with f-number.
  - Fresnel edge ringing, validated against direct Fresnel propagation.
- **Sensor stack:** IR-cut filter, cover glass and sensor reflection ghosts come out of the same tracer.
- **Diffraction:** spectral PSF of the real iris at the true f-number and pixel pitch (18 spikes for 9 blades).
  Physical polishing roughness and a MIL-STD-1246C dust model.
- **Veiling glare:** wide scatter PSF set to an ISO 9358 veiling glare index of 1.0 %, which lifts blacks frame-wide.
- **Camera chain:** HDR convolution of the whole plate, lateral colour and relative illumination from real rays, shot and read
  noise and PRNU, then Blender's own AgX view transform.
- **Radiometry:** the sun's energy is the sum of the plate's `SunDisc` pass, so occlusion is included automatically.
  Ghosts = E_src × RI(source) × layer, and there are no other gains.
- **Scene:** Poly Haven `rogland_sunset` (unclipped, sun removed and replaced by a calibrated sun lamp plus a visible disc)
  with CC0 photoscanned Namaqualand assets.

## Install in Blender (5 minutes)

1. Get the zip for your system: `physical_lens_flare-3.1.0-windows_x64.zip`, `-macos_arm64.zip` or `-linux_x64.zip`. No
   release is published yet: build them with `python scripts/build_extension.py` (needs `pip install bpy==5.3.1`; zips in `dist/`).
2. Drag the zip onto the Blender window (or Edit > Preferences > Get Extensions > Install from Disk).
3. Set the render engine to Cycles, select your camera, open the **Camera** tab (green camera icon) in the Properties editor.
4. Press **Add Physical Lens Flare**, pick a **Lens look**, press **Render Flare**. The result opens in an Image Editor as
   "Physical Lens Flare" (it uses your scene's colour management).

| You want to... | Do this |
|---|---|
| make a sunset shot look like it went through a real lens | Lens look *Modern multicoat*, Render Flare |
| give it a 70s or vintage character | Lens look *1970s single coat* or *Vintage uncoated* |
| fade the flare in or out over a shot | keyframe **Flare intensity** (hover, press I), then **Animation** |

**Flare intensity** is the one artistic control: 1 is what the real lens makes; it scales the ghosts and the glare haze.
Everything under **Advanced** is physical: f-stop (from the camera's depth of field), coating, filter, dust, veiling glare,
lens vignetting and sensor noise. These were chosen because they visibly change the picture; settings that measurably do
not (surface roughness, light dust) are left out. How that was measured: `research/controls/REPORT.md`.

**Live update.** After Render Flare, change any setting and the flare updates on its own, without rendering the scene
again. It shows a draft at most 960 px wide; press Render Flare for the full-size image at the chosen quality. Times on 4
CPU cores, sunset scene, 1080p render (`research/speed/REPORT.md`):

| you change | it takes |
|---|---|
| Flare intensity, Veiling glare, Lens vignetting, Sensor noise / ISO | 0.2-0.4 s |
| Dust | under 1 s |
| Lens look or f-stop you used before | under 0.5 s |
| Lens look for the first time | 3-4 s (Blender waits) |
| f-stop for the first time | about 6.5 s (Blender waits) |
| First flare after a render | about 5.5 s |

The extension bundles scipy and numba (Blender ships numpy). The first render after installing also compiles the ghost
tracer once, which adds time.

## Flare your own Blender scene from the command line

No special passes or scene setup. Sun lamps, point lights and spot lights flare. The flare uses the camera's focal length,
sensor and f-stop (f/5.6 when depth of field is off).

```bash
blender -b my_scene.blend --python scripts/flare_blend.py -- --out renders/my_shot
```

or, with the `bpy` module (`pip install bpy==5.3.1`):

```bash
python scripts/flare_blend.py my_scene.blend --out renders/my_shot --quality preview
```

The command writes `my_shot.exr` (scene-linear, flare included), `my_shot.png` (Blender's AgX view) and `my_shot.json` (sources, timings
and plain-language warnings, such as "the sun is outside the frame" or "area lights are not supported yet").

Below about 40 mm focal length the frame reaches past this 50 mm lens's field, so the corners darken strongly. The engine warns
you. `--no-vignetting` (artistic, not physical) leaves out the lens's darkening toward the frame edge.

In Cycles, the sun's visibility comes from the renderer itself, so leaves with transparent textures, glass and depth of field are all
accounted for. A temporary AOV is added, and removed after the render. How this was checked: `research/scene_lights/`.

Python API: `sources.py` (lights to flare sources, no Blender needed), `pipeline.render_flare` (render plus sources to the flared image),
`blender_scene.py` (reads a Blender scene).

## Run (the hero scene)

Requires Python 3.10+ (`pip install -r requirements.txt`, including numba) and Blender 5.3.

```bash
python scripts/build_scene_v3.py --hero-only          # downloads CC0 assets, builds the .blend, renders hero plates (~8 min first run)
python scripts/render_cinematic.py                    # flare + camera chain on every plate -> renders/v3/final/*.exr, *.png
python scripts/render_cinematic.py --only hero_A --quality preview --f-number 11
python scripts/build_scene_v3.py --stage render --frames 0:48   # optional 48-frame light sweep plates
python -m pytest tests                                # about 3 min; tests/test_blender_scene.py runs when bpy is installed
python scripts/cycles_glass_ground_truth.py --angles 0 5 10 15 20   # independent glass-in-Cycles check (~23 min)
```

Timings on an RTX 5050 / 24 threads at 1920×1080:
- Lens products (PSF, veil, maps), once per f-number: about 20 s.
- Ghost layer: about 23 s (hero) or 5–8 s (preview).
- Chain plus AgX: about 6 s.

## Verification (independent of this code)

| check | result | source |
| --- | --- | --- |
| Lens first-order vs `rayoptics` | EFL 49.9994 mm, BFL 37.4452 mm, F/# 1.4000 | `research/lens/REPORT.md` |
| Cycles glass render (no shared code), 10° | primary within 0.8 µm of the exact chief ray; 6/6 compact ghosts on predicted 2-bounce landings | `research/cycles_gt/REPORT.md` |
| Fresnel ringing vs direct propagation | edge-zone RMS 0.017 (hard edge 0.143) | `research/optics_v3/REPORT.md` |
| Diffraction laws | Airy null 1.22 λN, 18 spikes for 9 blades, kernel energy 1 | `tests/test_imaging_v3.py` |
| Veiling glare index | 0.999 % (published 0.3–3 % for primes) | `research/imaging_v3/REPORT.md` |
| Sun calibration | visible disc energy / lamp = 1.00025 | `research/scene_v3/REPORT.md` |
| Real-photo targets | 14 freely licensed flare photos measured | `research/reference_photos/REALISM_TARGETS.md` |

## Known approximations

The individual reports list every assumption. The main ones:
- Sensor reflectance (0.05) and the IR-cut filter design are not vendor data.
- Spectrum is 400–700 nm only.
- One field-independent PSF per frame.
- The plate is an ideal pinhole without distortion (the sun differs from the real lens by ≤ 2 px).
- The HDRI still carries traces of its capture lens's own glare.
- The comparison of our tracer against the Cycles ground truth, the visual review against real photos and the 48-frame sweep render have not been run yet.

## Legacy v2 real-time compositor rig

`blend/*.blend`, `src/physical_lens_flare/blender_rig.py`, `scripts/build_showcase.py` and `scripts/verify_and_benchmark.py` are the
earlier real-time GPU-compositor rig. It was built on an invented prescription and art-directed coatings; `research/AUDIT.md` lists its defects.
Its packed `.blend` files still open. Its sprite assets can no longer be rebuilt, because the generator that made them was replaced by the v3 tracer.

## References

- Wakimoto, Z. & Simizu, S. (1971). US Patent 3,560,079, *Photographic lens of large aperture ratio*.
- Hullin, M. B., Eisemann, E., Seidel, H.-P., & Lee, S. (2011). *Physically-Based Real-Time Lens Flare Rendering*. ACM SIGGRAPH.
- Wyman, C., Sloan, P.-P., & Shirley, P. (2013). *Simple Analytic Approximations to the CIE XYZ Color Matching Functions*. JCGT.
- Stover, J. C. *Optical Scattering*, 3rd ed. Born, M. & Wolf, E. *Principles of Optics*, ch. 8.

## License

[MIT](LICENSE). Reference photos in `research/reference_photos/` keep their own CC licences (see `sources.json`).
