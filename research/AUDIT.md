# Optical audit: what still makes the flare read as CG

Date 2026-12-15. Read-only audit of `src/physical_lens_flare/`, `scripts/`, `validation/*.json`, `assets/*/*.json`,
`docs/images/*.png`. Goal reference: `docs/DEEPER_BRIEF.md` (photographic indistinguishability).

Evidence tags: **[R]** read from code/JSON (file:line). **[M]** measured by me this session with throw-away scripts
(not in the repo; method given so it can be ported to `scripts/audit_*.py`). Blender itself was NOT run, so node-graph
behaviour (Fast Gaussian size->sigma, MapUV filtering, GPU timing) is read, not executed.

Ranking = what most makes a frame look fake first (hero still and light sweep), not engineering effort.

---------------------------------------------------------------------------------------------------------------------

## 0. The lead: "concave 8/9-pointed stars vs convex curved iris"  -> REFINED, root cause is NOT the iris

- Both iris models are convex nonagons. Tracer mask (`optics_engine.py:333-354`) rasterised at f/2.0: solidity 1.0008,
  vertices at 1.043 x r_stop (r_stop is the apothem). Diffraction iris (`diffraction_engine.py:194-268`): convex,
  vertices at 1.058 x inradius. [M]
- Pupil-plane survivor footprints of every ghost I traced are convex (solidity 1.000, 9 lobes). The concavity appears
  only after the pupil->sensor map: sensor_r = a*r + b*r^3 with the cubic share 51-94 % of the displacement at the pupil
  edge. Vertices (larger r) are pushed out more than mid-edges, so a convex polygon becomes a concave star.
  Sensor footprint solidity: (12,8)@2deg 0.945, (8,0) 0.935, (2,0) 0.888, (12,0) 0.832, (6,0) 0.775; the one nearly linear
  pair (4,2) is 0.994 (cubic share 4 %). [M]
- Shipped sprites agree: 8 of 15 regime-0 (2 deg) 128-px sprites have a 9-lobed outline with solidity 0.93-0.98; at
  20 deg the outlines are cat's-eye/boomerang shapes with 2-6 boundary lobes for 14 of 15 ghosts (iris signature lost) and
  #10 and #14 fall to solidity 0.68-0.69. [M, `assets/ghosts_128`, crude boundary-radius peak count]
- The author already hit this and treated the symptom: the `iris_contains` docstring (`optics_engine.py:336-338`) says
  the rounding exists "to prevent sharp vertex cusps from amplifying under high-order spherical aberration into spiky
  stars". Rounding the iris cannot fix an aberration map; it only makes the iris a poor match for the diffraction one.
- The tracer itself is right: an independent scalar re-implementation (written fresh, same physics) reproduces the
  vectorised `trace_ghost_pair_compact` to 2e-13 mm with identical survivor sets for (12,8)@2, (8,0)@11, (6,0)@20 deg.
  So the stars are what the *prescription* produces. [M]

---------------------------------------------------------------------------------------------------------------------

## 1. Ranked findings (most visible first)

### F01  Ghost outlines are aberration-folded stars/boomerangs from an invented prescription
- Evidence: `optics_engine.py:443-495` (hand-built Double-Gauss, radii/thicknesses not from any patent; clear apertures
  5.2-20.0 mm hand-set at 467-484; DEEPER_BRIEF.md:9-11 says so too). Sprite outlines per Section 0. Zoomed sprites show
  9-point stars at 2 deg, a two-component boomerang+star at 20 deg (#14), noisy fans (#6).
- Why it reads CG: no photographed ghost is a concave star; cat's-eye clipping and defocused-iris polygons are convex.
- Fix: (1) replace the prescription with a published 50 mm f/1.4 patent example (cite number), keep catalogue glasses
  (glass data is correct, see Sec. 4) and verify EFL/BFL/f-number against `rayoptics`. (2) Add a per-ghost shape metric
  to the optics validation: pupil->sensor cubic share and sensor-footprint solidity; flag any ghost above 1e-5 energy with
  solidity < 0.97. (3) Delete the 0.55/0.45 smooth-corner blend in `iris_contains` and share one iris definition with
  the diffraction engine (F09). (4) Set clear apertures from the patent, not by hand.

### F02  Starburst "hair": the 0.21 rad phase screen destroys spike contrast and makes a halo
- Evidence: `diffraction_engine.py:1374` (phase_rms 0.21, psd_beta 1.75 at 1375, dust 24 motes + 3 sleeks at 1376-1377);
  screen band 6.5-115 cycles/D at 304-305; README.md:13 calls it "sub-micron polishing roughness".
- Ablation (same code path and shipped parameters, only phase_rms changed; regenerated with ss=4, 2 sub-samples per band and
  no sub-pixel AA for speed, and the 0.21 row reproduces the shipped kernel's contrast; spike peak/valley contrast per
  annulus 20-40 / 40-80 / 80-140 / 140-220 px; energy outside r = 30 px of the kernel) [M]:
  0.00 rad: 9.7x / 16.0x / 21.3x / 23.9x, 2.8 %
  0.02 rad: 9.1x / 14.2x / 19.2x / 23.1x, 2.8 %
  0.05 rad: 7.0x /  9.2x / 12.3x / 20.0x, 3.3 %
  0.21 rad: 2.2x /  2.0x /  2.3x /  5.4x, 10.2 %   (this is what ships)
- Shipped `assets/kernels/psf_starburst_corona_512.exr` independently confirms it: angular variance in multiples of 18
  harmonics is only 74 / 78 / 87 / 94 % in those annuli, i.e. 6-26 % of the angular structure is non-polygon speckle
  ("hair"); max/median angular contrast 1.8 / 2.0 / 2.3 / 5.9. [M]
- Plausibility: 0.21 rad = 18.4 nm OPD (lambda/30) in the mid-spatial band. With refractive surfaces
  phi = 2*pi*(n-1)*sigma/lambda, 0.21 rad needs about 7.6 nm RMS on each of 12 surfaces (quadrature sum). Polished lens
  surfaces are typically ~1-5 nm RMS in this band, i.e. 0.04-0.13 rad total; 1-2 nm microroughness gives ~0.04.
- Spike count 2N = 18 for N = 9 is correct (`validation/diffraction_validation.json` nblade N_9: 18; shipped kernel: 18
  peaks at r = 140-220 px). Fresnel/Airy/dispersion checks are legitimate. The defect is amplitude of the screen, not the
  aperture.
- Fix: phase_rms <= 0.04 rad derived from a stated nm RMS per surface (phi_total = 2*pi*(n-1)*sigma*sqrt(Nsurf)/lambda),
  f_low 2-3 cycles/D, dust amplitude down ~10x, re-bake `psf_starburst_corona_512/256`. Acceptance: spike/valley >= 10x at
  40-140 px and energy beyond 30 px < 4 %. Put the halo energy in the veil (F03), not in a frozen speckle screen.

### F03  No photographic image chain: no contrast loss, no sensor/cover-glass ghosts, no CA, no vignette, noise, bloom
- Veil is local and tiny: 3 Gaussians sigma 10.1 / 30.5 / 114.6 px (`validation/pyramid_fit.json`), scale 0.015 default
  (`blender_rig.py:390`) / 0.010 in the showcase (`build_showcase.py:175`) = about 1 % of the local blurred scene. Kernel is
  the human-eye CIE / Vos-van den Berg GSF (`diffraction_engine.py:853-893,1422-1424`), not a lens model. `hero_deg14.png` has no
  frame-wide black lift, which the brief calls most of the "weight" of real flare. No ISO 9358 VGI is computed anywhere.
- Strongest real ghosts are missing. `all_ghost_pairs` (`optics_engine.py:1065-1067`) is lens-surface pairs only. A
  sensor/cover-glass path (sensor -> surface k -> sensor) with R_sensor = 5 % and the repo's own coating table
  (0.09-0.79 % at 550 nm, `validation/optics_validation.json` coatings_on_N_LaK8) gives 5e-5 to 4e-4 per surface, equal to or
  above the best lens-only ghost (5.5e-5).
- No lateral CA on the image: ghost sprites carry their own dispersion fringes, but the rig has no per-channel radial scale
  for the scene/source; no cos^4/mechanical vignette on the image (`poly_vignette` is ghost energy only), no noise/bloom/Bayer.
- Only ONE light is flared (`blender_rig.py:348-822` single "Light Position Norm"); other bright pixels get only the veil.
- DOF in the showcase is a round bokeh (`build_showcase.py:61-63`, `aperture_blades` not set) while the flare is a 9-gon.
- Fix: add sensor and IR-cut/cover-glass reflections as extra pair types in the tracer; add a global veil whose kernel is
  fitted to a lens VGI (target 1-3 % for a 50 mm prime); apply per-channel radial scale (CA) and a cos^4 x mechanical
  vignette in the rig; set `cam_data.dof.aperture_blades = 9` and the iris rotation; add noise/bloom in a post group.
  For multiple highlights use a threshold + downsampled spatially varying convolution rather than one stamped kernel.

### F04  At physical amplitude the ghosts are invisible, and the selection keeps the wrong ones
- Ghost energy relative to primary is plausible: top-16 peak 8.9e-6 .. 5.5e-5 each, total over 66 pairs 3.56e-4
  (`validation/optics_validation.json` top_16_summary; gt_sweep 3.9e-4 at 14 deg). Not the problem.
- But the strongest ghost spreads over a big footprint. Brightest mean irradiance (8,4) at 11 deg: E/A = 2.0e-6 per mm2
  (3-wavelength re-trace, bbox area 16.8 mm2) = 7e-10 of source flux per 1080p pixel; times the showcase flux 1.5e6 =
  about 1e-3 of white (-10 stops). That is why `hero_deg14.png` shows only a faint ring and one blue streak. [M]
- Ranking is by integrated on-sensor energy (`optics_engine.py:1118`, `rank_all_ghost_pairs` 1070-1125) not by peak
  irradiance or visibility. Pair (11,9) is 3rd (2 deg) / 4th (11 deg) highest in E/A (21.5e-8 and 35.7e-8 per mm2, bbox
  16-19 mm2) and is dropped; only 6 of the 10 highest-E/A ghosts at 11 deg (5 at 2 deg) are in the shipped top 10, and the
  8-ghost "fast" group (`build_showcase.py:195-198`) is the same list truncated. Large diffuse ghosts (bbox up to 8460 mm2,
  e.g. (10,6)) dominate the energy rank but cannot be seen. [M]
- Source: orb emission 95000 (`build_showcase.py:124`), about 7 px diameter at 55 m before DOF blur, sampled flux 1.4-2.0 M.
  DEEPER_BRIEF wants the real sun (1.6e9 cd/m2) from an unclipped HDR.
- Fix: rank by a visibility score (peak irradiance x area above a display threshold for a reference sun), keep >= 20
  ghosts but evaluate cheap ones at low res; drive flux from calibrated radiance (F08); use a CC0 HDR with unclipped sun.

### F05  Temporal: dissolve between 3 baked regimes, rotating sprites, flux flicker, edge switch
- Only 3 regimes at 2 / 11 / 20 deg (`optics_engine.py:1554-1560`, all ghosts identical in the shipped manifest,
  r_L 0.097 / 0.540 / 1.011), blended by two linear `MapRange` mixes (`blender_rig.py:173-199`). A cross-dissolve of two
  different bbox-normalised sprites shows two shapes at 50 % each. Re-baking the true sprite at the midpoints (6.5 and
  15.5 deg) and comparing with the blend (total-variation distance, 0 = same, 1 = disjoint) [M]: median 0.105 over 10
  ghosts x 2 midpoints; worst: #6 (8,4) 0.48 at 6.5 deg, #4 (8,2) 0.40, #9 (12,6) 0.36 and #6 0.30 at 15.5 deg. #6/#3
  are the two highest-irradiance ghosts in F04.
- Sprites are baked at phi = 0 (`optics_engine.py:1330`) and the rig rotates them with the light azimuth (rows built at
  `blender_rig.py:253-287`). The iris is fixed in the lens frame, so its notches must not rotate. IoU of the rotated
  sprite footprint vs a true trace at phi = 10/20/30 deg is 0.83-0.93 (0.99 only at the 40 deg 9-fold period). Polygon
  orientation visibly rolls when the light circles the centre. `dir = l / max(r, 1e-6)` (`blender_rig.py:443-446`) also
  flips every sprite 180 deg through the frame centre (a 20 deg twist for a 9-gon) and is degenerate at r < 1e-6. [M]
- Flux flicker: unoccluded sampled flux for a constant emitter ranges 1.436 M - 2.021 M over frames 2,3,4,6,7,8,9 (1.41x,
  `validation/occlusion_tracking_test.json`). README quotes only frame 7. Estimator = k x 6-px blur at 1/4 res of
  (HDR - threshold) at the light UV (`blender_rig.py:451-479,532-543`), so it depends on sub-pixel phase and DOF blur.
- Binary in-frame switch (`blender_rig.py:494-503,559-571`): when the light leaves 0.01-0.99 UV the flux jumps to the
  manual constant 1.8e6 (`blender_rig.py:381`, `build_showcase.py:172`), up to +-25 % step and unrelated to the light's
  energy. `z_gate` (448-449) is a hard step too.
- Fit quality limits smoothness: cubic fits R2 0.758 (#6 sx), 0.783 (#3 sy), 0.794 (#8 sy), 0.824 (#9 vignette)
  (`assets/ghosts/ghost_manifest.json`).
- Fix: bake a dense grid, e.g. theta every 1 deg (0-26) x phi 0-40 deg every 5 deg (iris period), and interpolate in a
  shape-aware way (footprint-mesh warp as in Lee & Eisemann 2013, or per-angle GPU trace) instead of cross-fading images;
  take flux from the light object's energy x visible fraction; replace gates by smooth 0-1 ramps; clamp polynomials to the
  fitted angular domain or switch to piecewise splines.

### F06  Sprite quality: soft, noisy, banded
- 128-px sprites (`scripts/build_all.py:26-45`, 2x2 mean of 256) cover 2*sx half-widths: magnification at 1080p is
  9.3x (#1), 12.2x (#2), 21.4x (#5), 16.6x (#7), 14.9x (#9) ... median about 10x at 2 deg (2-21x range), sampled on a 0.35x canvas
  (`blender_rig.py:350,594-603`) and bilinearly up-scaled (643-651). Rims soften over >= one sprite texel = ~10 px, plus a
  0.55 px blur at bake (`optics_engine.py:1337-1339`). Real rims are 1-3 px. [M]
- Baked Monte-Carlo noise: 224^2 stratified rays per wavelength (`optics_engine.py:1565-1567`, `sample_pupil_box` 804-821)
  into 256^2 texels = under 1 splat/texel/wavelength, ~11 summed over the 15 wavelengths; measured interior speckle CV
  (residual vs sigma-3 smoothing, eroded interior) median 0.079 at 128 px, 0.2-0.4 for caustic-rich sprites (includes real
  structure); magnified 10x it is blotchy mottling. Zoomed sheet shows grain on #1/#2 interiors and noisy #6. [M]
- Spectral banding: 15 wavelengths at 20 nm (`optics_engine.py:1526`, table 215-218, 400-680 nm only). Dispersive rims
  split into discrete colour steps (yellow/orange/red bands in #4 and #14 regime 2 of the sheet).
- Border zeroing (`build_all.py:38-41`) and bbox clamp to 46 mm (`optics_engine.py:1217-1218`; #16 clamped, noisy).
- Fix: 512-1024 px sprites or analytic footprint rendering (area-ratio Jacobian per triangle instead of point splats);
  >= 1e8 rays or stratified random wavelength per ray over 380-780 nm; remove 0.35x canvas for the top ghosts; keep sprites in
  a texture atlas to stay within VRAM.

### F07  Colour is art-directed and white balance differs between engines
- Coatings are chosen for hue: names and comments at `optics_engine.py:447-463` ("emerald, teal, amber, violet",
  "iconic magenta/violet Double-Gauss hero ghosts"; `c_bb_em/am/cy/dp1/dp2`, `c_mgf2_m/a`), centre wavelengths 495-560 nm
  staggered per surface. Resulting normalised ghost tints reach (1.71, 0.018, 8.64) for #4 and (3.46, 0.27, 1.04) for #14
  (`assets/ghosts/ghost_manifest.json mean_tint_rgb`): near-monochrome magenta. R at 550 nm 0.09-0.79 %, 1.7-2.7 % at 420 nm
  (`optics_validation.json`), vs modern multicoat 0.2-0.5 % broadband in the brief.
- TMM itself is correct: evaluated per ray at local incidence (`optics_engine.py:581`, `cos_i` array), coating reversed for
  glass->air (`664, 731`), reflection at the back side of surface j handled (`755`). Reciprocity 1.1e-17 (JSON).
- Wavelength -> RGB: CIE 1931 2-deg x/y/z (table correct, `optics_engine.py:215-233`) -> Rec.709 matrix, then each RGB
  channel normalised to sum 1 (`optics_engine.py:259`) = equal-energy white. Starburst uses D65-weighted Wyman bars with
  D65 neutral (`diffraction_engine.py:53-115`). Ghosts (E-white) and starburst (D65) are not white-balanced to each other;
  the light colour (1.0, 0.94, 0.84) multiplies both afterwards (`blender_rig.py:371-372`).
- Fix: published AR recipes with measured R(lambda, theta) per vendor lens, one illuminant (D65 or camera WB) and camera
  spectral sensitivities for both paths, >= 31 wavelengths.

### F08  Gains that break absolute energy and force per-scene hand tuning
- k = 0.473414 (`blender_rig.py:351`, `build_showcase.py:155`): fitted until the single verification disc (3x3 px, flux 1e6,
  `verify_and_benchmark.py:60-98`) reads exactly 1.0, so "flux recovery 1.0000" is circular. Estimator = k x 6-px-blur(HDR -
  threshold); depends on source size and threshold (2.0 in the test, 2.5 in the showcase, `blender_rig.py:378`,
  `build_showcase.py:171`) rather than integrating the source.
- Unit juggling 1e8 / 1e-5 / 1e-3 / 1000 (`blender_rig.py:423-425,545,655-656,727-729`) is float16 plumbing; the result is
  right only for the calibration source.
- Diffraction Scale 0.032 (`blender_rig.py:387`): kernel is unit-sum after removing the delta core (`diffraction_engine.py:
  804-850`; `assets/kernels/kernel_manifest.json` core_decomposition scattered 0.326 / removed 0.674), then scaled by a hand
  number inside a declared "physical_total_glare_fraction_range [0.03, 0.075]" (same manifest), not by Strehl
  (1 - 0.954 = 4.6 %). Flare is added without subtracting from the source (no energy conservation).
- Others: veil 0.015/0.010, off-screen flux 1.8e6, Gaussian dome 5x ring (`diffraction_engine.py:804-850`), 2.5 %
  apodisation (251), 0.82/0.18 kernel blend (1428-1429; that combined kernel is not what the rig loads), tint
  (1.032, 1.0, 0.96) (857/1423).
- Primary reference flux is on-axis only (`optics_engine.py:904-914`), so off-axis ghost/primary ratios ignore vignetting
  of the primary.
- Fix: derive flux from the light (energy -> radiance x solid angle) with an integral over the connected bright region,
  one documented constant for float16 range, scattered fraction = (1 - Strehl) + dust obscuration, subtract the scattered
  energy from the core.

### F09  Iris, f-number and scale differ between the tracer and the starburst
- Tracer: f/2.0 (stop r = 8.88 of 12.70 mm wide open), rotation 12.0 deg, "curvature" 0.58 is a blend weight
  (`optics_engine.py:288-290,491-493,320-326,341-354`). Starburst: declared f/4.0-f/5.6 (`diffraction_engine.py:1346,1362`),
  rotation 7.5 deg (1363), curvature = blade radius / inradius 10.2 (1362) plus jitter 0.35 deg, radius jitter 0.4 %, fillet
  1.1 % (1364-1366). Orientation differs by 4.5 deg, vertex radius 1.043 vs 1.058, and the two "curvature" numbers are
  different quantities. At the advertised f/1.4 the tracer shortcuts to a circle (`optics_engine.py:341`), so no 9-gon ghosts.
- Starburst pixel scale: kernel is baked at 1 lambda_ref/D = 3.5556/2.95 = 1.205 px (`diffraction_engine.py:1352`). On
  36 mm / 1920 px that is f/41; physical lambda/D at 550 nm is 0.117 px at f/4 and 0.164 px at f/5.6. The rig places the
  kernel 1:1 in pixels at any resolution (`blender_rig.py:684-686`), so it does not follow f-number, focal length or
  resolution (at 4K it halves relative to the frame). The veil sizes are also fixed pixel counts at 1080p
  (`pyramid_fit.json`, `blender_rig.py:767-769`). [R, M]
- Fix: one `IrisSpec` (n, rotation, blade-edge radius, f-number) consumed by both engines; compute the kernel's px per
  lambda/D from f-number x pixel pitch at render time (or bake per f-number and resolution); bake ghosts at the same
  f-number the starburst uses.

### F10  No wave optics inside ghosts
- No Fresnel propagation exists anywhere in the package (searched for fresnel/angular spectrum/propagat): ghost rims are
  geometric splats with a Gaussian, so no Fresnel edge ringing, no barrel-edge diffraction. Per-ray TMM does give
  angle-dependent iridescence across a ghost, which is good.
- Fix: propagate the iris-clipped wavefront to each ghost's defocus plane with an angular-spectrum step at 1-2 field angles
  and fit a radial rim profile (Hullin 2011), or at least add the analytic Fresnel-edge profile to sprite rims.

### F11  Scene context reads as CG regardless of physics
- Abstract grey blocks and black pillars under a constant world 0.35 (`build_showcase.py:52`), AgX "Medium High Contrast"
  look (35-37), 55 m orb. Brief: a real unclipped HDR plate with the sun in frame. Fix: CC0 HDR + calibrated exposure; keep
  the pillar occlusion test as a separate scene.

---------------------------------------------------------------------------------------------------------------------

## 2. Claims in README.md not backed (or contradicted) by the JSON

| README | Claim | Evidence |
| --- | --- | --- |
| :52 | 4.92 ms (8G), 6.52 ms (10G), 44-59x faster than v1 (289 ms) | NOT in any JSON. `rt_v2_calibration_bench.json`: 10G slope 64.421 ms/frame (K=1..8, per-K median 93.2 / 166.7 / 286.3 / 547.9 ms at K=1/2/4/8), 8G slope 90.674 ms (93.2 / 201.6 / 389.8 / 733.8). 8G is slower than 10G. K=0 baseline 20.5/21.2 ms. Timing is wall clock of `bpy.ops.render.render` (`verify_and_benchmark.py:220-222`), "RTX 5050" appears only in a docstring (166), no device record. v1 289 ms, 220 ms Convolve and 55 ms Glare (README:15) have no data. |
| :51 | 15-ghost compositor vs 66-pair GT: 39.57 dB, 0.8214, target "~0.90 in-frame", Pass | The test builds 15 ghosts at 0.5x (`verify_and_benchmark.py:49`), not the shipped 10G/8G at 0.35x. Target 0.90 appears in no JSON and 0.8214 < 0.90 is marked Pass. The brightest ring centroid error 5.029 px (`fidelity.top_right_ring_centroid_error_px`) is not mentioned. GT is `gt_sweep_deg14.exr` from the same tracer, so it is not independent. |
| :48 | Flux recovery 1000000.7 / 1000000.0 = 1.0000 | JSON stores only the rounded ratio 1.0 (`sampled_flux_ratio`). k was fitted on that case (circular, F08). |
| :47 | Pillar occlusion 0.0 flux, 1.51M unoccluded | Frames 1 and 5 are 0.0; unoccluded frames are 1.44-2.02 M (frame 7 = 1.509 M). The 41 % spread is not disclosed. |
| :46 | Driver tracking 0.0001 px | True in JSON, but it checks the driver expression against the same pinhole formula (self-consistency). |
| :49 | Starburst 60.31 dB "vs exact FFT" | Compares the node graph's placement of the shipped EXR with the same EXR (`verify_and_benchmark.py:143-150`); not an optical validation, and the EXR carries the 0.21 rad screen (F02). |
| :50, :18 | Pyramid 55.86 dB vs CIE GSF | numpy fit vs target (`pyramid_fit.json` psnr_db 55.861, radial_r2_linear 0.998962), no Blender-rendered pyramid measured. Size->sigma assumption contradicts itself (`fast_assets.py:155` says R/2.5, `:218` and the code use 2 sigma). |
| :42 | EFL = 50.000 mm, RMS spot 0.0108 mm, Pass 50 +- 1 | True (my independent paraxial trace gives 50.0000 / BFL 37.9892, sensor 9 um from paraxial focus), but it is the design target of an invented prescription, not fidelity to a real lens. |
| :10, :3 | "50mm f/1.4"; real-physics lens | Ghosts and tests are f/2.0 (`optics_engine.py:443`); at f/1.4 the iris is a circle (:341). Prescription is hand-built. |
| :11 | "Zeiss T*-style" coatings | Names/centres art-directed for colour (`optics_engine.py:447-463`); no T* data. |
| :13 | 100-wavelength diffraction, "sub-micron polishing roughness 0.21 rad" | 100 wl is true for the starburst (`diffraction_engine.py:1393-1402`; its docstring line 13 says 125). Ghost bank is 15 wl (`optics_engine.py:1526`, not stated). 0.21 rad is 18 nm OPD, see F02. |
| :12 | "authentic caustic rims, astroid/swallowtail folds" | Folds are produced, but by an unverified prescription; no comparison with a real lens or photo exists. |
| :27 | "31 files packed in .blend" | Not checkable from JSON; `.gitignore` excludes `*.exr`, so a fresh clone cannot run `build_rt_double_gauss_flare` (loads EXRs at `blender_rig.py:162-167,677`) until `build_all.py` is rerun (1421 s, `optics_validation.json total_pipeline_sec`). |
| :41 | Cooke triplet 0.2127 % / 0.5801 % | Matches JSON (checks the 3D tracer against paraxial ABCD of the same lens; independent of coatings). |
| :40,:43-45 | TMM reciprocity, Airy null, 2N spikes, dispersion ratio | Match JSON and are legitimate physics-law checks. |

---------------------------------------------------------------------------------------------------------------------

## 3. Outright bugs and latent defects

1. `blender_rig.py:609` takes `regimes_rL` from ghost[0] for every ghost. `optics_engine.py:1554-1560` can emit different
   regime angles per ghost (when `max_alive` is small); today all manifests are identical so it is latent. Fix: pass each
   ghost's own `r_L` list.
2. `fast_assets.py:155` (Size ~ R/2.5) vs `:218` (Size = 2 sigma) disagree; one is wrong and nothing measured it in Blender.
3. `blender_rig.py:203-204` floors sx, sy at 0.015 half-widths while irradiance divides by 4 sx sy (`:222-240`): an
   extrapolated/negative cubic (R2 as low as 0.758) yields a very hot sprite. Clamp polys to their fitted domain.
4. `blender_rig.py:494-503,381` out-of-frame flux step (F05); `:443-446` 180 deg direction flip and degenerate dir at r < 1e-6.
5. `blender_rig.py:684-686,767-769`: pixel-fixed starburst/veil sizes (F09).
6. `optics_engine.py:1217-1218` clamps sx/sy to 46 mm; ghost #16 is clamped and noisy (manifest) and energy then no longer
   equals the sprite's mean x area.
7. `optics_engine.py:341` circle shortcut at wide open (f/1.4 => no polygon); the shipped bake is at f/2.0.
8. `diffraction_engine.py:13` docstring says 125 wavelengths, code uses 100.
9. `scripts/build_all.py:33` builds 128-px sprites for 15 ghosts only; `.gitignore` drops all EXRs (see claims table).
10. Showcase uses round bokeh (`build_showcase.py:61-63`) for a 9-blade flare.

---------------------------------------------------------------------------------------------------------------------

## 4. Verified correct (do not spend time here)

- Ghost enumeration: 66 pairs = C(12,2), reflect at i, then j < i, then forward; pairs straddling the stop are included and the
  iris is applied on every pass (`optics_engine.py:1065-1067,717,741-761`). Independent re-trace matches (Sec. 0).
- Paraxial: independent trace gives EFL 50.0000 mm, BFL 37.9892 mm, matching the repo; last air gap 37.980 (sensor 9 um
  from paraxial focus).
- Glass data: Sellmeier nd/vd of N-BK7, N-BaK4, N-SK16, F2, N-LaK8, N-LaK9, N-LaF2, N-LaSF9, N-SF5, N-SF6, N-SF11, SF1 match
  the Schott catalogue (max vd error 0.07, nd within 1e-5).
- CIE 1931 table values, XYZ->Rec.709 matrix, TMM per ray with reversed stack, TMM reciprocity.
- Ghost energy scale (1e-5..5e-5 each, 3.6e-4 total) is in the expected range for multicoated lenses.
- Occlusion tracking math (0.0001 px) and the zero-flux behind the pillar are real.
- Airy first null, 2N spike law, dispersion ratio: pass for the stated reasons.

---------------------------------------------------------------------------------------------------------------------

## 5. Suggested order of work

1. F01 + F09: real patent, one iris spec, f-number consistency (without this everything else is tuned on the wrong lens).
2. F02: phase screen to <= 0.04 rad, re-bake kernels, re-check spike/valley contrast.
3. F08 + F04: physical flux from the light, rank ghosts by visibility, HDR sun scene.
4. F05 + F06: dense angle bake, noise-free sprites, random-wavelength spectrum.
5. F03 + F07 + F10 + F11: image chain, sensor ghosts, colour pipeline, wave-optics rims, photographic scene.

Not done: Blender execution, `rayoptics` / Cycles cross-checks (DEEPER_BRIEF section 4), comparison with real flare photographs.
