# v3 "photographic" pipeline: shared contract

Goal and rationale: `docs/DEEPER_BRIEF.md`. Defects being fixed: `research/AUDIT.md`.
Lens: `research/lens/` (US 3,560,079 Ex. 1, verified with rayoptics).

## Conventions (all modules)

- Camera: full-frame sensor, 16:9 hero crop **36.0 × 20.25 mm**, hero render **1920 × 1080**
  (pixel pitch 18.75 µm). Every function takes `(width, height)` and must also work at 3840 × 2160.
- Camera frame: optical axis **+z** from object towards the sensor. Image **+x = right**, **+y = up** as
  seen in the final picture. Array row 0 is the top of the picture.
- Light direction: unit vector `d_cam` that the light *travels along* in the camera frame (an on-axis
  source is `(0, 0, 1)`). Helper: `source_dir_from_image_xy(lens, x_mm, y_mm)` gives the chief-ray direction
  that images to a sensor point.
- Spectral: 31 samples 400–700 nm (10 nm), or more where noted. Spectral to linear Rec.709 (scene-linear,
  same as Blender's working space) through CIE 1931 2° and a D65 white. A spectrally flat transfer gives
  exactly (1, 1, 1). Layers are **transfer images**: multiply per channel by the source's linear RGB.
- Radiometry: every flare layer is normalised to the **total energy of the in-focus image of the source
  = 1**. The image chain multiplies by the source's measured integrated energy `E_src` (sum of the sun's
  pixels in the clean HDR render, per channel). **No fudge gains anywhere.** Any constant must be a
  physical quantity with a cited source.
- Aperture: 9 curved blades, rounded convex nonagon, same function for the ray tracer and the diffraction
  engine. Hero f-number **f/5.6**; every module takes `f_number` (sweep f/1.4–f/16).
- Coatings: realistic, not art-directed. Modern multicoat on air-glass surfaces (0.2–0.5 % photopic),
  cemented interfaces uncoated. The sensor stack (IR-cut filter + cover glass + sensor) is modelled as
  extra surfaces, so sensor ghosts come out of the same tracer.

## Modules (one owner each)

| file | owner | role |
| --- | --- | --- |
| `src/physical_lens_flare/data/us3560079_ex1.json` | optics | prescription (copied from research) + sensor stack |
| `src/physical_lens_flare/optics_engine.py` | optics | lens builder from JSON, tracer (verified correct; extend only) |
| `src/physical_lens_flare/ghost_renderer.py` | optics | per-frame direct trace of all 2-bounce paths, full res, Fresnel edge ringing, no baked regimes |
| `src/physical_lens_flare/diffraction_engine.py` | imaging | real-iris spectral PSF at true f-number and pixel pitch, physical roughness, dust |
| `src/physical_lens_flare/camera_chain.py` | imaging | HDR convolution (PSF + veiling), ghosts × E_src, lateral CA, vignetting, bloom, noise |
| `scripts/cycles_glass_ground_truth.py` | validation | lens as real glass in Cycles; independent ghost positions and shapes |
| `scripts/render_cinematic.py` | integration | Cycles plate, then flare layers, then chain, then Blender AgX output |

## Optics API (owner: optics)

All in `src/physical_lens_flare/optics_engine.py` unless noted. Lens data: `src/physical_lens_flare/data/us3560079_ex1.json` (patent prescription
x50, catalogue glasses, designed coatings, sensor stack: IR-cut 1.2 mm + 0.5 mm air + cover 0.8 mm + 0.4 mm air, sensor
reflectance 0.05 (an assumption, no measured value found; sources and assumptions are in the JSON `sensor_stack`), refocused so
the sensor sits at the paraxial focus).

```
build_lens_from_json(path, f_number=None) -> LensSystem     # lens.efl_mm, .bfl_mm, .f_number, .r_stop, .iris_curvature,
                                                            # .stop_radius_for(f), .set_f_number(f), .copy(), .sensor_*_mm
iris_sdf(x, y, r_stop, blades=9, curvature=0.0, rotation=pi/2) -> signed distance in mm, < 0 inside the opening
primary_image_xy(lens, d_cam, lam_nm=550.0) -> (x_mm, y_mm)           # real chief ray, PICTURE mm: centre 0, +x right, +y up
source_dir_from_image_xy(lens, x_mm, y_mm, lam_nm=550.0) -> (..., 3)  # inverse; d_cam of a source that images to (x, y)
relative_illumination(lens, width, height, f_number=None, n_nodes=(33, 19), rays_per_node=4096) -> (H, W) float32, 1 on axis
lateral_color_map(lens, wavelengths_nm=None, n_r=64, lam_ref_nm=550.0, r_max_mm=None) -> dict
        # r_ref_mm (n_r,), scale (n_lam, n_r) = h_lambda / h_ref, rgb_scale (3, n_r) = spectral_rgb_weights-weighted
        # (R, G, B); a pixel at reference radius r samples channel c at radius r * np.interp(r, r_ref_mm, rgb_scale[c])
ghost_renderer.render_ghost_layer(lens, d_cam, width, height, f_number, n_wavelengths=31, rays_per_pair=None, seed=0, *,
        quality="hero" | "preview", ringing=True, skip_threshold=1e-9, splat="tent", return_info=False) -> (H, W, 3) float32
ghost_renderer.render_primary_layer(...)  # the in-focus image through the same chain; sums to (1, 1, 1)
```

**Shared iris** (`iris_sdf`; the numba twin `ghost_renderer._iris_sdf_nb` is the same formula, tested against it). The opening
is the intersection of 9 blade discs of radius `R_b = r_stop / kappa`; each disc passes through the apothem point at distance
`r_stop` from the centre along its blade normal (normal angles `rotation + 2*pi*k/9`; `rotation = pi/2` puts a flat blade on
top, +y). So `r_stop` is the *apothem*. `kappa = min(1, r_stop / 12.29 mm)`: the blade radius is a fixed physical quantity
(12.29 mm = wide-open stop radius), so the opening is a circle at f/1.4 (kappa 1), kappa 0.5 at f/2.8, 0.25 at f/5.6,
0.0875 at f/16: rounded nonagon that straightens as it closes. The set is convex by construction; the SDF sign is exact, its magnitude is the
distance to the nearest blade circle (exact except within a few percent of a vertex, where it underestimates). `f -> r_stop`: `lens.stop_radius_for(f)` =
EFL / (2 f) / 1.4529 (entrance-pupil magnification), clipped at 12.29 mm. Use `lens.iris_sdf(x, y)` or call `iris_sdf`
with `lens.r_stop`, `lens.iris_curvature`, `lens.iris_rotation_rad` in the stop plane; do not hand-orient ghost shapes (the
tracer decides how each path images the opening).

**Normalisation.** `layer_c(pixel)` = energy that the ghost paths put into the pixel per unit energy of the in-focus (primary)
image of the same source (`render_primary_layer` sums to (1, 1, 1)); spectrally `sum_l W_c(l) G(l) / sum_l W_c(l) P(l)`
with the `spectral_rgb_weights` of the sampled wavelengths. The chain must apply the source's measured energy **and** the
relative illumination at the source's image position:

    ghost_c(x, y) = E_src_c * RI(x_src, y_src) * layer_c(x, y)       # RI via relative_illumination(...), sampled at primary_image_xy

(drop RI if the plate already contains the lens vignetting; do not apply it twice). No other gain exists. The layer can hold
tiny negative values (spectral -> linear Rec.709 of narrow-band light is out of gamut; the clipped-away sum is in
`info["out_of_gamut_negative_sum"]`); keep them linear, clamp after compositing. Paths whose peak irradiance is below
`skip_threshold` (fraction of the source energy per pixel) or that miss the frame are not traced; `info` lists every path
(`status` kept / skipped / dead, `energy_rel`, `peak_irradiance`, `area_px`, `ringing`, `rays_launched`) and
`info["skipped_energy_rel"]`. Fresnel ringing is applied at the iris edge only (per blade, from the local quadratic phase of
each path; scale `s = sqrt(2 / (lambda |n^T H^-1 n|))`, `H = W + B^-1 A`); barrel edges stay hard.
