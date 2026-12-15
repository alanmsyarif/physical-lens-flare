# Scene-light flare vs the hero SunDisc method, in Cycles

`cycles_validation.py` (bpy 5.3.1, Cycles CPU, 480×270, 128 spp, no denoiser, f/5.6, preview ghosts, noise off). Numbers are in
`cycles_validation.json`; `validation_sheet.png` shows the images.

**Question.** Can a hobbyist's scene give the same flare as the hero pipeline when it contains only an ordinary sun lamp, with no
hand-built sun disc and no SunDisc/SunMask passes?

**Method.** Each camera renders twice. **REF** is the hero method: the validation script's own world shader draws the sun disc for
camera rays from the irradiance it is given, and E_src is the SunDisc pass sum, flared exactly as `render_cinematic.py` does.
The other render uses the scene as a hobbyist has it, a plain world and a sun lamp. It is flared in two ways:
- **AOV**, the default for Cycles: `blender_scene.render_with_sun_passes` temporarily adds one disc-radiance AOV per sun lamp, built from that
  lamp's settings. Combined is unchanged, and the AOV is removed after rendering.
- **RAYCAST**, the fallback for Eevee and for point and spot lights: occlusion comes from `scene.ray_cast`.

| case | E_src AOV / REF | E_src RAYCAST / REF | visible: Cycles / AOV / ray cast | image AOV vs REF (Σ\|Δ\|/Σ, FLIP) | image RAYCAST vs REF |
| --- | --- | --- | --- | --- | --- |
| open sky | 1.00000 | 0.99899 | 1.000 / 1.000 / 1.000 | 0.008 %, 0.0005 | 0.06 %, 0.0020 |
| half behind an opaque pole | 1.00000 | 0.99464 | 0.502 / 0.502 / 0.500 | 0.008 %, 0.0004 | 0.15 %, 0.0045 |
| **behind an alpha-clipped leaf card** | **1.00000** | **0** | **0.330 / 0.330 / 0** | **0.009 %, 0.0005** | **17.4 %, 0.154 (sun lost)** |
| sun out of frame | – | – | – | 0.005 % | 0.005 % |
| 35 mm camera | 1.00000 | 0.99928 | 1.001 / 1.001 / 1.000 | 0.015 %, 0.0008 | 0.08 %, 0.0017 |
| 85 mm camera | 1.00000 | 1.00031 | 1.000 / 1.000 / 1.000 | 0.000 %, 0.0002 | 0.03 %, 0.0012 |

Point light case: 2000 W, r = 5 cm, 8 m away. REF has the light visible to camera rays, so Cycles renders it into the plate. The
model has it invisible (Blender's default) and the engine inserts it from the light's settings. Model E_src / Cycles image energy is
0.99999. The images differ by 0.05 % (FLIP 0.0003).

Sun position: the model's projection agrees with the SunDisc centroid to 0.01 px where the disc is whole. In the pole case it is 1.2 px
off, because the visible half-disc's centroid moves by 4r/3π.

## What this shows

- **Lamp settings to flare energy** (direction, strength, colour, angle, Film Exposure) reproduce the hero method's SunDisc energy
  exactly at every focal length. The light-unit measurements (`REPORT.md`) give the independent anchor: sun strength S delivers
  irradiance S, to 1e-5, in Cycles.
- **Occlusion has to come from the renderer.** Ray casts are fine for opaque geometry (within 0.5 %). Behind foliage built from alpha
  textures, which is the normal way to make trees, they lose the sun completely and wrongly say "no light can flare". The AOV path
  sees what Cycles sees, including partial transparency, and is the default for Cycles. Ray casts stay as the fallback for Eevee and
  for point and spot lights (whose visibility cannot be taken from the world shader). The engine warns when a ray cast decided the
  occlusion.
- **The 35 mm case renders** but shows the open issue below.

## Found and fixed during this validation

- **Crash at 35 mm.** The lens model's chief rays reach 28° (image height 25.83 mm). Relative illumination now uses the lens's radial
  profile: the traced value inside 28°, held at the 28° value beyond. Inside coverage this agrees with the full 2-D map to 0.48 %.
- **Small or wide-open frames were rejected** by the PSF: f/1.4 failed even at 640 px wide, f/2.8 below 640 px. `render_flare` now runs
  such frames on a k× finer grid and bins back (pixel integration). Against the direct result at k = 1 it changes the added flare energy
  by ≤ 1.7 % and the image by 0.13 % (FLIP 0.0065).
- **Multilayer output settings.** Blender 5's `media_type` broke the plain EXR render on scenes saved with multilayer output. The render
  helpers now set and restore it.
- **Film Exposure.** Cycles scales Combined by it but not AOVs. The sun AOV now carries the gain itself.

## Open (for the user to decide; not hidden)

- **Wide cameras get a strong dark ring (now has a switch).** The lens is a 50 mm design, so a 35 mm framing reaches past its field.
  At the edge of coverage its real relative illumination is 0.16, and the corners keep that value (validation_sheet.png, row 4,
  first two columns). Physical behaviour stays the default. `lens_vignetting=False` (`--no-vignetting`) is a labelled, **non-physical**
  switch that leaves out the lens's relative illumination, for the plate and the ghosts' source scaling alike. Row 4, third column
  shows the result: the ring is gone, and the flare, ghosts and starburst are unchanged. When the switch is on, the coverage warning
  points to it. The ghosts keep their own barrel clipping, which is part of their shape.
- Eevee is not verified (no GPU here). It runs, with ray-cast occlusion and a warning.
- Area lights are skipped with a warning. Lens shift is not modelled (warning). The disc inserted for a sun wider than 2° is wide, but
  its ghosts are those of a point source (warning).
