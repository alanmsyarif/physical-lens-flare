# Realism targets for lens flare (50 mm f/1.4, 9-blade iris, multicoated, full frame, sun in frame)

Everything below is either (a) measured on the 14 freely licensed Wikimedia Commons photographs in this folder or
(b) taken from the cited literature. Each number says which. Nothing here was tuned to make a render pass.

Files: `sources.json` (title, URL, author, license, EXIF), `stats.json` (all measurements), `contact_sheet_01/02.png`
(annotated: green + = source, cyan line = source-through-centre axis, red/yellow circles = ghosts with t),
`../reference_photos_review/*_review.png` (1000 px, gridded, ghost ids). Rebuild:
`python -I research/tools/measure_flare_stats.py --photos research/reference_photos --sources research/reference_photos/sources.json --out research/reference_photos --review research/reference_photos_review`

Conventions. Photos are treated as sRGB and linearised (display-referred: the camera/raw tone curve is NOT undone).
Frame diagonal = 1.0. `t` = position along the source-through-frame-centre axis: t=1 at the source, 0 at the frame centre,
-1 at the mirror point of the source through the centre. 50 mm full frame: diagonal FOV 46.8 deg, so 0.01 diag = 0.47 deg.

## 1. Acceptance checklist (numbers a render should land in)

| # | Quantity | Target | Evidence | Confidence |
|---|----------|--------|----------|------------|
| 1 | Spike count, 9 blades | exactly 18, equally spaced 20.0 deg, opposite spikes collinear | measured: 9-blade Nikkor Z 50/1.4 -> 18 (spacing 20.0 deg); 9-blade Nikon 28-300 -> 18; 11-blade Sigma -> 22; 10-blade Loxia -> 10 (35.9 deg, sd 0.6); 7-blade Tamron -> 14 (visible, FFT SNR 3.5 below gate). Rule: odd N -> 2N, even N -> N. 5/5 consistent | high |
| 2 | Spikes vs aperture | none at f/1.4-f/4.5; faint short star at ~f/5.6; full starburst f/11-f/27 | 5 photos f/1.2-f/4.5: none by eye or FFT (SNR 1.8-2.6); Heide f/5.6: faint star by eye, FFT SNR 1.9; 7 photos f/11-f/27: all show a star by eye (4 pass the FFT gate SNR>=5: 7-19). f/6-f/10 untested | medium |
| 3 | Spike length (visible, display-referred) | 0.03-0.17 of frame diagonal median per photo (1.7-6.7 deg field angle); longest single spike up to 0.38 diag; tapered needle, width falls with radius, tip fades into the sky colour | n=4: Midnight f/27 0.027, Beilstein f/11 0.072, Sunstar tree f/16 0.091, Threading f/16 0.167. Depends on background brightness and exposure, so use as an envelope not a spec | medium-low |
| 4 | Clipped white core radius | 0.03-2.0 deg, median 0.95 deg (true solar radius is 0.27 deg, so the core is ~3.5x too big: glare + exposure) | n=14 (`source.core_radius_frac_diag` x each photo's diagonal FOV) | medium |
| 5 | Dominant ghost position | t = -1.0 +/- 0.12 (mirror image of the source through the frame centre) | n=4 independent native-aspect frames: t = -0.99, -1.01, -1.05, -1.12 | medium (n=4, all low sun near centre, field angle 2.5-4.3 deg) |
| 6 | All discrete ghosts lie on the axis | perpendicular offset <= 0.031 diag | n=11 curated ghosts (max 0.031). Partly by construction: I excluded off-axis pastel discs in photos 11 and 14 (cropped or shifted optical centre, or not lens ghosts) | medium |
| 7 | Other ghost positions | chain between source and centre, t = 0.2-0.65 (radius 0.008-0.010 diag, pastel dots); one prismatic (rainbow-edged) ghost beyond the source at t = +1.46; one thin tangential streak at t ~ +1.7 | Zealand 2018 (41 mm f/16, 7 blades); t has +/-0.2 slack (6 % vertical crop) | low-medium (single photo) |
| 8 | Visible discrete ghosts per frame | 1-4 clearly separable (median 1); the rest of the ~N(N-1)/2 two-bounce paths merge into veil | curated counts 1,1,3,1,1,4 over 6 photos (see section 5 for how they were picked) | medium-low |
| 9 | Ghost radius | 0.007-0.056 diag = 0.29-1.64 deg, median 0.012 diag = 0.56 deg; the t=-1 ghosts span 0.012-0.056 | n=11 | medium |
| 10 | Ghost brightness over local background (display-referred) | 1.85x-7.4x (0.9-2.9 stops), median 2.7x (1.4 stops); t=-1 ghosts on dark ground 3.9-7.4x (2.0-2.9 stops); chain dots on sky/bright ground 1.85-2.9x | n=11. Lower bound where the ghost clips | medium |
| 11 | Ghost colour | additive colour saturation 0.50-1.00, median 0.94 (strongly coloured, not grey). Hue of the added light: green (6 of 11: 78-114 deg), yellow (2), red/magenta (2: 8 and 346 deg), orange (1). Sunset suns (photos 1, 3, 6, 7) -> warm or magenta t=-1 ghost; blue-sky sun (photo 10) and Sigma 35 Art with a low sun (photo 5) -> green/mint/teal dots (photo 10 adds lavender and one rainbow ghost) | n=11 | medium-low |
| 12 | Ghost softness | f/1.2-f/4.5: soft-edged filled discs with a faint darker/brighter halo; f/16: round-to-polygonal discs with a thin brighter rim and flat low-contrast interior; the brightest ghosts are small and nearly saturated | visual, To the Sun, Mauna Kea, Allier vs Zealand | qualitative |
| 13 | Halo / glow around the sun | radial excess luminance (median over angle) falls to 50 % / 10 % / 1 % of its inner value at r = 0.14 / 0.27 / 0.44 diag (ranges 0.03-0.21 / 0.16-0.45 / 0.24-0.55) | n=10 photos with a measurable profile (not scene independent) | low |
| 14 | Halo colour | follows source and sky: orange-yellow for low sun (hue 14-42 deg, sat 0.47-0.91), cream-white (sat ~0.1) within 1-3 core radii for a clear-sky sun, then blue (hue 203-221 deg, sat 0.16-0.54) in the mid halo | halo_inner / halo_mid per photo | medium |
| 15 | Darkest percentile of the whole frame | 1st percentile linear 1.5e-4 - 1.2e-2 (median 2.7e-3 = about 9/255 sRGB); only 2 of 14 frames have > 1 % of pixels <= 2/255 (Mauna Kea 2.2 %, Heide 2.2 %) | n=14, but edited (12 of 14 have Lightroom/Photoshop/darktable tags) | low (edit-limited) |
| 16 | Sun-to-sky ratio of the lighting source (HDR) | physically about 1.5e4-2e5 between the sun disc and the 10-30 deg sky ring at 8-13 deg elevation (my estimate, section 4); HDRI chosen has 3.1e5 | literature + calculation | medium |

Source placement in the reference set: the source sits 0.05-0.41 diag from the frame centre (field angle 2.5-25 deg, median 6 deg).
For a visible ghost chain keep the sun 0.08-0.30 diag off-centre (never exactly at the centre: the axis is undefined and all ghosts stack on the source).

## 2. The 14 photographs (all downloaded at 1920 px from Commons; originals linked)

`framing`: native = delivered aspect equals the sensor aspect; minor_crop = centre shift <= ~4 %; cropped = > 4 % (axis geometry unreliable); source_at_edge = sun cut by the frame edge.

| # | Short name | Author | License | Camera / lens | Exposure | Framing | Commons page |
|---|-----------|--------|---------|---------------|----------|---------|--------------|
| 1 | To the Sun | Abraham Galih | CC BY 2.0 | Canon EOS 5D Mark III / EF 50 mm f/1.2L | 50 mm f/1.2 1/3200 ISO 100 | native | https://commons.wikimedia.org/wiki/File:To_the_Sun.jpg |
| 2 | Scott St intersection | elysia | CC BY 4.0 | Fujifilm X-T10 / lens n/a | 35 mm f/2 1/2900 ISO 400 | native | https://commons.wikimedia.org/wiki/File:Protected_intersection_on_Scott_with_strong_lens_flare.jpg |
| 3 | Mauna Kea sunset | paul (dex) bica | CC BY 2.0 | Olympus E-5 / lens n/a | 60 mm f/4 1/60 ISO 100 | native | https://commons.wikimedia.org/wiki/File:Flickr_-_paul_bica_-_sunset_above_the_clouds.jpg |
| 4 | Elderflower Red | Alex Stargazer | CC BY-SA 3.0 | Nikon D3400 / lens n/a | 70 mm f/4 1/640 ISO 100 | source_at_edge | https://commons.wikimedia.org/wiki/File:Elderflower_Red_(256963183).jpeg |
| 5 | John Dunn Bridge | Matthew.kowal | CC BY-SA 4.0 | Sony A7 III / Sigma 35 mm f/1.4 DG HSM Art | 35 mm f/6.3 1/125 ISO 200 | source_at_edge | https://commons.wikimedia.org/wiki/File:John_Dunn_Bridge_under_construction_on_11_November_2022_as_viewed_from_the_east_side_of_the_river_in_the_R%C3%8Do_Grande_del_Norte_National_Monument.jpg |
| 6 | Sunset of Allier 02 | John Samuel | CC BY-SA 4.0 | Canon EOS 1100D / lens n/a | 50 mm f/4.5 1/400 ISO 400 | native | https://commons.wikimedia.org/wiki/File:Sunset_of_Allier_02.jpg |
| 7 | Froettmaninger Heide | Flocci Nivis | CC BY 4.0 | Nikon D750 / 50 mm f/1.8 | 50 mm f/5.6 1/1000 ISO 125 | native | https://commons.wikimedia.org/wiki/File:20220204_S%C3%BCdliche_Fr%C3%B6ttmaninger_Heide_04.jpg |
| 8 | Sunstar tree | Henry Söderlund | CC BY 2.0 | Nikon Z 8 / Nikkor Z 50 mm f/1.4 S (9 blades) | 50 mm f/16 1/60 ISO 64 | native | https://commons.wikimedia.org/wiki/File:Sunstar_tree_(54172756887).jpg |
| 9 | Beilstein Maad | Roman Eisele | CC BY-SA 4.0 | Sony A7R II / Zeiss Loxia 2/35 (10 blades) | 35 mm f/11 1/800 ISO 100 | cropped (5:3) | https://commons.wikimedia.org/wiki/File:Beilstein_-_Maad_-_Blick_%C3%BCber_das_winterliche_Schmidbachtal_gegen_die_Sonne.jpg |
| 10 | Zealand 2018 | Guillaume Baviere | CC BY-SA 2.0 | Canon EOS 80D / Tamron 16-300 mm (7 blades) | 41 mm f/16 1/400 ISO 100 | minor_crop | https://commons.wikimedia.org/wiki/File:Zealand_2018-03-18_(41434413522).jpg |
| 11 | Vischering embrasure | Dietmar Rabich | CC BY-SA 4.0 | Canon EOS 5D Mark IV / EF 24-105 mm f/4L II | 42 mm f/20 0.8 s ISO 50 | minor_crop | https://commons.wikimedia.org/wiki/File:L%C3%BCdinghausen,_Burg_Vischering_--_2019_--_3661.jpg |
| 12 | ISS-64 sunrise | NASA | Public domain | Nikon D4 / 28-300 mm, through an ISS window | 56 mm f/11 1/500 ISO 400 | cropped (16:9) | https://commons.wikimedia.org/wiki/File:ISS-64_Sunrise_through_Earth%27s_horizon.jpg |
| 13 | Midnight sun Inuvik | Daniel Case | CC BY-SA 3.0 | Nikon D3X / 28-300 mm (9 blades) | 36 mm f/27 1/180 ISO 640 | minor_crop | https://commons.wikimedia.org/wiki/File:Midnight_sun_over_Inuvik_from_Dempster_Highway.jpg |
| 14 | Threading the Needle | John Brighenti | CC BY 2.0 | Sony A7R IV / Sigma 24-70 mm f/2.8 DG DN Art (11 blades) | 59.2 mm f/16 1/125 ISO 200 | cropped (5:4) | https://commons.wikimedia.org/wiki/File:Threading_the_Needle_With_a_Sunstar_(52647287361).jpg |

Blade counts in parentheses are the manufacturers' published values as I know them, not read from EXIF; only the spike counts were measured.
Use as: 1 Spikes/halo: 8, 9, 13, 14 (clear), 10, 11 (visible). Ghosts: 1, 3, 6, 7 (t=-1 ghost), 5, 10 (chains). Veil/halo on a dark background: 12, 7, 3. Qualitative only: 2, 4.
Special cases: 3 is HDR tone-mapped and saturation-boosted (Photoshop CS4) - keep for ghost colour, not for tonality. 12 is shot through ISS window glass (extra surfaces), so no ghost statistics.

## 3. Literature numbers (cited)

Primary = I read the page. Secondary = number comes from a search-result summary or an abstract and the full text was not retrievable.

| Topic | Number | Source | Status |
|-------|--------|--------|--------|
| Veiling glare index (VGI), ISO 9358 | ratio of the luminance of the image of a black trap to that of the bright field around it, in %. Imatest camera+lens JPEG results 0.29-0.63 % | https://docs.imatest.com/2021.1/veilingglare | primary |
| Glare in cameras vs scene | veiling glare of camera lenses typically 1-8 %, the practical limit of captured dynamic range | https://mccannimaging.com/HDR/Glare_Limits_HDRI.html | primary |
| Glare = low-frequency veil + high-frequency reflection structure | the glare spread function has a long tail; treat veil and ghosts as two components | https://graphics.stanford.edu/papers/glare_removal/ (Talvala, Adams, Horowitz, Levoy, SIGGRAPH 2007) | primary |
| VGI of photographic lenses | <1 % to >10 % in 1982; grades <=1.5 / 1.5-3 / 3-6 / >6 % in 1984 | https://proceedings.spiedigitallibrary.org/conference-proceedings-of-spie/467/0000/Simplified-Method-For-Measuring-And-Assessing-The-Veiling-Glare-Of/10.1117/12.941584.full (page empty, numbers from search summary) | secondary |
| Uncoated glass surface, normal incidence | R = ((n-1)/(n+1))^2 = 4.0 % for n=1.5, 8.2 % for n=1.8 (my arithmetic); manufacturers quote ~4-6 % | Fresnel; https://lenspire.zeiss.com/photo/app/uploads/2022/02/technical-article-about-the-reduction-of-reflections-for-camera-lenses.pdf (PDF > 10 MB, not retrieved) | formula primary, quote secondary |
| Single-layer MgF2 | quarter-wave, n=1.38 on n=1.52: R = ((n1^2 - n0 ns)/(n1^2 + n0 ns))^2 = 1.26 % at design wavelength (my arithmetic); quoted 1-1.5 %, <=1.75 % averaged over 400-700 nm | thin-film formula; search summaries | formula primary, band number secondary |
| Modern multilayer broadband AR | typically 0.2-0.5 % per surface; <0.25 % for coatings with >= 7 layers; best quoted ~0.4 % on camera lenses by Imatest, "nano" coatings claim lower | https://docs.imatest.com/2021.1/veilingglare, search summaries | secondary |
| Sensor / cover glass reflection | silicon + microlens + colour-filter stack reflects about 4.1-5.5 %; IR-cut/cover-glass interfaces ~4 % when uncoated; light returning from the sensor re-reflects off rear lens surfaces or the IR filter and lands back on the sensor as a mirrored, aperture-shaped "sensor reflection ghost"; the periodic microlens/pixel grid also diffracts (petal flare) | patents https://patents.google.com/patent/US10325950B2/en and https://patents.google.com/patent/US11393861B2/en (both unreachable: HTTP 503 and a scanned PDF), figures from search snippets only | secondary |
| Sun luminance | 1.6e9 cd/m2 at noon; 6e5 cd/m2 at the horizon (maximal air mass) | https://en.wikipedia.org/wiki/Orders_of_magnitude_(luminance) | primary (encyclopedic) |
| Sky luminance | clear blue sky ~8e3-1e4 cd/m2, overcast ~2e3; sky near the horizon is about half the zenith value | same page | primary (encyclopedic) |

## 4. Derived expectations (my calculations, so check them)

- Sun luminance at 8-13 deg elevation: Kasten-Young air mass 6.6 (8.4 deg) to 4.4 (12.8 deg); vertical optical depth 0.15-0.30; extra-atmospheric ~1.9e9 cd/m2
  -> about 3e8-1e9 cd/m2. Sky in the 10-30 deg ring around such a sun: about 5e3-2e4 cd/m2 (EV 15-17 at ISO 100, L = 2^EV x 12.5/100). Sun/ring ratio = 1.5e4-2e5.
- Ghost energy: two reflections at 0.2-0.5 % each give 4e-6 to 2.5e-5 of the source flux. A ghost disc 13x larger in area than the sun image (radius 0.02 diag)
  is ~3e-7 to 2e-6 of the sun's surface radiance = ~1e2-2e3 cd/m2, i.e. <= 0.4x the sky but 0.3-40x a shaded foreground at 50-300 cd/m2.
  That is why the same ghost is nearly invisible against bright sky but 2.0-2.9 stops over dark ground in photos 1, 3, 6, 7.
  Consequence for the renderer: the sun must be radiometrically correct (>= 1e5 x sky) and unclipped, or the ghost-to-ground ratio comes out 1-3 stops low.
- A 12-surface design has 66 two-bounce paths (plus sensor paths); in 14 photos only 1-4 stay separable from the veil.

## 5. How the ghost numbers were obtained, and what they cannot say

1. The sRGB clip. 8-bit JPEG cores are clipped at 255 and the camera/editor curve is baked in. So: the sun core radius is exposure, not physics;
   ghost brightness ratios saturate (a ghost that clips shows only a lower bound, and its hue turns white); spike length is where the spike falls
   under the local background in the display image; the veiling floor is mostly set by the black point chosen in editing (12 of 14 files carry
   Lightroom, Photoshop or darktable tags; only the Fuji and Canon 1100D files have no editor tag). Near-vs-far black ratios (15-230x in 13 of 14 frames, median 29x; Sunstar tree 0.15 because foliage covers the near field) were
   computed but are dominated by scene content and are not used as a target.
2. Ghost selection is hybrid. An automatic axis-significance detector proposes ghosts, but on textured scenes it produced dozens of false positives. I therefore
   picked the unambiguous ghosts by eye on the annotated images, the code snaps each pick to the local contrast maximum (+-2 radii) and does all photometry
   (position t, radius, contrast, hue, saturation) automatically. Photos where no ghost could be isolated (2 Scott St, 4 Elderflower, 8 Sunstar tree,
   9 Beilstein, 11 Vischering, 13 Midnight sun, 14 Threading) are marked "skip": absence of a number there is not evidence of absence of ghosts.
   Beilstein (Zeiss Loxia at f/11, clear sky) shows a clean starburst and no visible ghost at all, so a "no visible ghosts" frame is a legitimate outcome.
3. Sample bias. These are photos someone chose to upload because the flare looks dramatic; typical frames show less. n=11 ghosts from 6 photos,
   4 of 14 lenses unidentified (photos 2, 3, 4, 6), 3 of 14 delivered with a large crop and 3 with a small one, the dominant t=-1 ghost comes from 4 low-sun frames (field angle 2.5-4.3 deg).
4. Spike counts come from a Lomb-Scargle spectrum of ring profiles (whitened, fundamental chosen over the harmonic comb) and were checked against known
   blade counts (5 of 5). The FFT gate (SNR >= 5) is conservative: Zealand (14 spikes by eye) and Vischering fail it.
5. Not measurable from these files: absolute ghost/source flux ratios, ghost spectra beyond display RGB, veiling glare index of the lens, sensor-reflection ghost
   intensity. Use section 3 and 4 for those.

## 6. Qualitative traits to match (seen on the photos, inspected at full size)

- Starburst: thin, needle-like, tapered spikes, white-cream near the core and fading into the sky colour; slightly uneven brightness from spike to spike (foliage, blade edge irregularities); no clear rainbow fringes at f/11-f/16 in these images; core is a small hard disc (Sunstar tree) or a wide soft bloom with 14 broad pastel spikes (Zealand, 7-blade lens at f/16).
- Veil: a smooth warm or blue glow lifts everything near the sun (Scott St at f/2: the upper half of the frame sits in orange haze, near/far p5 ratio 45x); contrast returns with distance.
- Ghost chain (Zealand): equal-looking small round dots, each a different pastel (teal, mint, lavender, pale blue), on a straight line through the sun and the centre, plus a rainbow-edged elongated ghost beyond the sun and a thin orange tangential streak further out; faint low-contrast ring-like discs elsewhere in the sky.
- Big soft ghost (To the Sun, Mauna Kea, Allier): a filled disc at the mirror point of the sun, saturated, soft-edged, with a fainter large halo of a related hue (orange core/red halo, magenta core/violet halo, green core/orange halo). To the Sun also shows a faint red ring about 0.2 diag in radius concentric with the sun.
- Edge ringing: ghost discs at f/16 have a thin brighter rim; at f/1.2-f/4.5 the edge is soft with no polygon. Aperture polygon shape is visible only when stopped down.
- Smear: only at large field angle (one tangential streak in Zealand at ~14 deg off axis); near the centre ghosts are round.
- Sensor reflection ghost: the t = -1 ghosts (4 frames) are consistent with the mirrored, bright, saturated, nearly in-focus blob expected from the sensor/IR-filter double bounce. This is an inference from position and size, not proven by these photos.

## 7. Lighting source

Recommended HDRI (details, md5 checks, camera framing in `research/hdri/hdri_stats.json`): Poly Haven `rogland_sunset` 4k, CC0, sun 12.8 deg elevation,
unclipped (peak 1.85e5, one pixel at max), peak/median sky 8.6e5, peak/10-30 deg ring 3.1e5, sun 74 % of horizontal irradiance (clear-sky model 62 %).
Calibration knob: peak/ring 3.1e5 is above the physical 1.5e4-2e5 (row 16) and the sun share of irradiance is 1.8x the clear-sky odds, so the map's sun is probably ~2x too strong relative to its sky; a sun scale of 0.5 is the defensible adjustment (checked only by these two estimates).
Alternates: `sisulu` (2.1e6, 15.2 deg, trees), `kiara_7_late-afternoon` (3.6e6, 8.4 deg, but sun ~7x too strong vs sky).
