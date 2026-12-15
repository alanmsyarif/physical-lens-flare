# v3 photographic plate scene: build report

Scene-linear HDR plates of a low sun (12.8°) over Namaqualand, shot as a 50 mm f/5.6 photograph, before any lens flare.
`python scripts/build_scene_v3.py` rebuilds everything: downloads, sun-free HDRI, .blend, plates, frames.json and AgX previews.
Delivered: assets, HDRI processing, `blend/v3_rogland_scene.blend`, and the hero_A and hero_B plates. The 48-frame sweep is implemented
(`--frames a:b`, camera 'sweep') but was not rendered.

## Files

- `scripts/build_scene_v3.py`: the whole pipeline, in stages assets | hdri | build | render | previews.
- `blend/v3_rogland_scene.blend` (63 MB, gitignored): world, sun lamp, ground, 4139 instances, cameras hero_A, hero_B and sweep.
- `renders/v3/plates/hero_A.exr`, `hero_B.exr`: multilayer float32 ZIP. Combined (RGBA), Depth.Z, SunDisc (RGB), SunMask.X.
- `renders/v3/plates/hero_*_rgba.exr`: Combined only, uncompressed, readable by `exr_io.read_exr`.
- `renders/v3/plates/frames.json`: d_cam, sun_px, visible_fraction, sun pass energy, camera and timing per frame.
- `research/scene_v3/previews/hero_*_agx.jpg`: AgX previews (plates are never tone mapped).
- `research/scene_v3/assets/` (1.1 GB, gitignored): downloads, sunless HDRI, sun_calibration.json, manifest.json.

Rebuild: `python scripts/build_scene_v3.py --hero-only` (about 8 min first run). Single stages:
`--stage hdri --rebuild-hdri`, `--stage build`, `--stage render --hero-only [--only hero_A] [--samples N] [--denoise on|off] [--res-scale 0.5]`,
`--stage render --frames 10:12`, `--stage previews`. Running with no flag also renders the 48-frame sweep.

## Sun

HDRI: Poly Haven rogland_sunset 8k, unclipped (sun peak luminance 1.88e5). Processing:
1. Sun direction = luminance centroid of the disc: azimuth −36.193°, elevation 12.811°, (0.78694, −0.57581, 0.22173).
2. The capture lens's 10-ray starburst and its dark wedges are removed in a polar map around the sun.
   Inside 2.2° the aureole is replaced by its angular mean (energy preserving), fading out by 3.0°.
3. The disc (r < 0.40°, 268 px) is refilled from a 24-sector circular-median ring. Output: `rogland_sunset_8k_sunless.exr`.
4. Sun energy = Σ over disc pixels of (L_hdri − L_fill) × pixel solid angle, per channel.

| quantity | value |
|---|---|
| E_sun (W/m²), SUN_SCALE 1.0 (default, HDRI-measured) | 11.246, 9.743, 7.465 |
| E_sun, SUN_SCALE 0.5 (alternative: the map's sun may be ~2× too strong) | 5.623, 4.872, 3.733 |
| sun share of horizontal irradiance: 1.0 / 0.5 / clear-sky model | 0.725 / 0.569 / ~0.62 |
| closure E(original) vs E(sunless) + E(sun) | 0.9995 |
| sun lamp | angle 0.53°, strength = max(E) × SUN_SCALE × 2^EV, colour = E / max |
| visible disc | world-shader emission gated by Is Camera Ray, linear limb darkening u = 0.6 |

Verified on renders:
- Lamp on a white plane: 0.99999.
- Visible disc energy (SunDisc pass) vs the lamp, hero_A: 1.00025 / 1.00026 / 1.00026.
- Disc area vs analytic: 500.669 vs 500.601 px. Centroid error 0.007 px.
- Plate peak 75 022, not clipped.
- OIDN on vs off: energy within 80 px of the sun agrees to 0.15 %.

## Camera, exposure

- 50 mm, 36 × 20.25 mm, 1920×1080, f/5.6, Cycles DOF with 9 blades at rotation 90°, camera 0.75 m above the ground. Focus: hero_A 8.2 m, hero_B 5.96 m.
- Exposure EV −1.5 applied to the HDRI, sun lamp and disc alike: about f/5.6, ISO 100, 1/1250 s. This assumes map value 1.0 ≈ 1e4 cd/m², since Poly Haven values are relative. Sky median about 0.43 / 0.54 / 0.67.
- Cycles: OptiX, adaptive sampling 0.01, 768 spp cap, OIDN on, no clamping, Blackman-Harris 1.5 px. No compositor glare.

## Plates

| | hero_A | hero_B |
|---|---|---|
| intent | sun in open sky, upper-right third | sun partly behind a quiver tree |
| d_cam | −0.12728, −0.11946, 0.98465 | −0.05953, −0.10493, 0.99270 |
| sun_px | 1304.70, 216.46 | 1119.91, 258.12 |
| angle from axis | 10.05° | 6.93° |
| visible_fraction | 1.0000 | 0.5488 (occluded) |
| render time | 75.1 s (41.6 s on an idle GPU) | 95.9 s (68.6 s idle) |

Sweep (not rendered): sun_px runs (444, 267) at frame 0, through (1134, 258) at frame 24 (= hero_B), to (1818, 210) at frame 47, 6–19° off axis. Estimated 30–40 s per frame at 192 spp.

## Foreground assets (Poly Haven, CC0, downloaded by the script)

rogland_sunset (Greg Zaal), quiver_tree_01/02, wild_rooibos_bush, searsia_lucida, namaqualand_boulder_03/04/05/06,
namaqualand_boulders_01, namaqualand_stones_01, namaqualand_rocks_01, cheiridopsis_succulent, crystalline_iceplant,
dead_quiver_branch_01, bark_debris_01, gravelly_sand and sandy_gravel_02 textures. The script writes exact URLs and authors to
`research/scene_v3/assets/manifest.json`.

## Remaining CG tells

1. **Capture-lens residue in the HDRI.**
   - Soft shafts and 10–15 % wedge structure remain within ~3° under the sun.
   - Terrain 2–8° from the sun is smoothed.
   - The capture lens's own colour ghosts (reddish/green, ~100 px, lower left of the sun) were not removed. They will double our ghosts.
2. Distant hills are a 2× upsampled photo with no parallax.
3. A seam between the CG ground and the HDRI terrain (hero_B, y ~870).
4. No atmosphere or dust in the CG foreground.
5. Repetition: 15 models, ~4100 instances. Leaf glints read as glitter.
6. The ground is two blended texture tiles, with no tracks or litter.
7. Cycles bokeh uses straight blades, not the lens JSON's curved ones (invisible at a 3 px circle of confusion).
8. The quiver tree rosettes are stiff, and the hero_B occluder is a single tree.
9. OIDN slightly smooths foliage. `--denoise off --samples 2048` is the raw alternative.
10. The sun is a uniform limb-darkened disc, and distant terrain does not occlude the sky light.
