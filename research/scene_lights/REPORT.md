# Blender light units for scene-light flare sources

Why this matters: to flare a hobbyist's own scene, the engine has to work out each light's in-focus image energy `E_src` from the
light's settings. The hero plates measured it from a special SunDisc render pass instead. This report covers only what Blender
does with the settings. `src/physical_lens_flare/sources.py` implements the result.

Method: `measure_light_units.py`, run with the `bpy` 5.3.1 module (real Cycles, CPU). A white Lambertian plane (Diffuse BSDF,
colour 1, roughness 0) is viewed by an orthographic camera with a black world and direct light only. The plane's radiance is
L = E / π, which gives the irradiance E each light delivers. Raw numbers are in `measure_light_units.json`.

| case | result | used as |
| --- | --- | --- |
| A. sanity: world of radiance 0.05 (Blender's default world colour) | plane 0.0500019 | method is exact to 4e-5 |
| B. sun, strength 1, at 0° and 60° incidence | E / cos θ = 1.000013, 1.000015 | sun irradiance = strength (W/m²) |
| C. sun lamp seen directly by the camera | max pixel 0 | sun lamps are **invisible**: the engine must insert the disc |
| D. point light 1000 W, radius 0 / 0.05 m, soft falloff on / off, at 2 m | I / P = 0.079565–0.079566 (soft falloff r=0.05: 0.079515) | I = P / 4π (4π = 0.0795775 per W) |
| E. spot 1000 W, on axis | I / P = 0.079565 | same as point inside the cone |
| F. point light r = 0.1 m in view: `visible_camera` default and on | default **False** (0 in the image). With it on: image energy / (I/d² · f_px²) = 0.9999 (5 m, 256 px) | visible lights are already in the render: do not insert them |
| G. Film > Exposure 2 | plane × 2.000 | Cycles film exposure is a **linear** factor on the render |
| H. sun, light exposure 1, 3000 K temperature | E = 2 × `temperature_color` (rel. 4e-5) | colour = energy · 2^exposure · colour · temperature_colour |
| J. spot 60°, blend 0.5, intensity across the cone | flat to 19°, smooth fall-off to 0 at 30° | `spot_factor`: smoothstep over blend·(1 − cos(size/2)) in cosine, within 3 % of I₀ per pixel |

The image energy of a light follows from these values. A pixel at angle θ off axis subtends (1/f_px)² cos³θ sr, so a source of
irradiance E (normal to its direction) puts E · f_px² / cos³θ into the render's pixel sum. For the visible sphere in case F, Cycles
agrees with this to 0.04–0.4 % wherever the sphere covers more than a pixel.

## Checks of the engine against this

- `tests/test_sources.py` reads `measure_light_units.json` and checks the model's constants against it.
- `tests/test_golden_regression.py::test_lamp_path_matches_sundisc_golden` gives the same synthetic frames as a sun lamp (direction,
  irradiance, 0.53°, occlusion callback) on plates without the disc. The engine inserts the disc and reproduces the SunDisc-pass golden
  bit for bit (moment differences 0). As a negative control, changing only the limb darkening moves the sums by 7e-5 and pixels by 3 %.
- The comparison against real Cycles plates of a lamp-only scene versus the hero scene's own SunDisc construction is in
  `cycles_validation.md`. Lamp energy matches exactly. Occlusion behind alpha-textured leaves needs the renderer, so for Cycles the
  sun's image comes from an automatic AOV.

## Not covered (the engine says so when it meets them)

- Area lights: an extended source. Ghosts are traced for a point source, so area lights are skipped with a warning.
- Light node trees changed from Blender's default (Emission, white, strength 1): the emission may be textured. The engine uses the light's settings and warns.
- Sun lamps wider than 2°: often used for soft shadows. The disc is inserted at that size, but the ghosts stay those of a point source (warning).
- Point light soft falloff changes near-field irradiance by up to 0.06 % here. This is ignored.
- Eevee was not measured here (no GPU in this container). Its lights are designed to match Cycles, but this has not been verified.
