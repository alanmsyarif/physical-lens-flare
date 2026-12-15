# Deeper brief: a lens flare indistinguishable from a photograph

## 1. What a top professional would do that the current task does not ask for

An optical engineer who also does VFX plates (an ILM/Weta lens-department person, or the
Hullin/Eisemann research line) would not start from "make the flare look good". They would
start from **one specific, real lens** and treat the flare as a *measurement* of that lens:

- **Model a real, published lens**, not a "classic" approximation. The current prescription is
  hand-built and its coatings are tuned for "iconic" colours. A pro picks one patent (one example per
  surface: radius, thickness, glass code, clear aperture) and refuses to touch any number the patent fixes.
- **Treat the aperture as the object that is imaged by every ghost.** A curved-blade 9-blade iris is
  a *rounded convex* nonagon. Every ghost is a defocused, distorted image of it, clipped by barrel
  edges (cat's-eye). The current ghost bank shows *concave stars*. The audit (`research/AUDIT.md`)
  traced this to the invented prescription: its ghost paths carry 51–94 % cubic (aberration) share at
  the pupil edge, which folds a convex iris into a star. The iris code is correct. A real, corrected
  patent lens is the fix.
- **Add the wave optics inside the ghosts**, not only in the starburst: Fresnel ringing at the iris
  edge of each ghost, iridescence that varies across a ghost with the local angle of incidence on the
  coating, and the faint diffraction fringe from the barrel edge.
- **Add the digital-camera parts of the image chain**: the sensor and IR-cut/cover-glass reflection
  ghost (the sharp, bright, often magenta/green ghost of modern cameras), lateral chromatic
  aberration, vignetting (cos⁴ plus mechanical), veiling glare that lifts the blacks, sensor
  blooming around clipped highlights, photon and read noise, a Bayer/demosaic stage and the
  camera's own tone curve. Much of the "weight" of a real flare comes from the contrast loss it
  causes across the whole frame. Bright ghosts on their own do not give it.
- **Drive it with real radiometry.** The sun is about 1.6·10⁹ cd/m², about 10⁵ × the sky. The flare
  should come out of convolving a true, unclipped HDR scene, with no "kilo-flux" fudge factor.
- **Keep it continuous over angle.** Three baked regimes cause pops. Ghosts must evolve smoothly as
  the light moves, so they need a dense angle bake or a per-angle trace.
- **Show it in a photographic context.** A flare over abstract grey blocks reads as CG whatever
  the physics. A real HDR plate with an unclipped sun makes the result readable as a photograph.

## 2. The rawest material to start from

| Digested material in use now | Raw material a pro starts from |
| --- | --- |
| "Classic 50 mm f/1.4 Double-Gauss (7e/5g)" invented numbers | The **patent text and its numerical example table** for a production 50 mm f/1.4 |
| Art-directed coating centre wavelengths | Published **multilayer AR stack recipes** (layer materials, thicknesses) and measured reflectance curves (R ≈ 0.2–0.5 % per surface for modern multicoating, ~1.3 % single MgF₂, ~4–5 % uncoated) |
| Schott Sellmeier for "N-LaK8"-style names | The **glass codes nd/νd in the patent**, matched to catalogue glasses (Schott/Ohara/Hoya AGF data) |
| A sRGB-ish light colour | **Spectral power distributions**: CIE D65, real solar spectrum at a given air mass, LED/tungsten SPDs; **camera spectral sensitivities** instead of CIE-to-sRGB shortcuts |
| Synthetic test scene | A **calibrated, unclipped HDR environment** (Poly Haven CC0, sun pixel kept) with known absolute scale |
| Looking at our own renders | **Real flare photographs**, freely licensed (Wikimedia Commons, CC-BY/CC0), at known lens/angle, as the visual ground truth |

## 3. Methods and tools a pro would use

- **Sequential + non-sequential ray tracing** of every two-bounce path (N(N−1)/2 pairs), real-ray
  with Sellmeier dispersion, 2×2 polarised TMM thin-film reflectance evaluated *per ray* at its
  own incidence angle. Already partly in place, and the iris model needs fixing.
- **Independent optical verification** with an optical design package that we did not write:
  **`rayoptics`** (open-source, Python): EFL, BFL, f-number, paraxial ghost foci, real-ray intercepts.
- **Brute-force physical rendering** of the lens as real glass meshes in **Blender Cycles**
  (Principled BSDF with its own thin-film layer), point light at infinity, sensor plane. This gives
  a ground truth for ghost position and shape that shares no code with our tracer.
- **Fraunhofer + Fresnel diffraction** (FFT, Fresnel ringing texture per Hullin 2011) for starburst,
  ghost-edge ringing and dust/scratch scatter. **Spectral accumulation** at ≥ 31 wavelengths, then
  converted through camera sensitivities.
- **Image-chain modelling**: lateral CA, vignetting, veiling-glare PSF (ISO 9358 veiling glare index),
  sensor-reflection ghost, bloom, Poisson + read noise, demosaic, AgX/filmic display transform.
- **Spatially varying convolution** of the HDR scene (starburst/veiling glare per bright pixel) instead
  of sprite stamping for the one light.
- **Image statistics** for comparison: radial energy profiles, spike count/angle, ghost-to-source
  luminance ratios, black-level lift, power spectrum, all on linear EXR.

## 4. What, other than us, shows the result is right

1. **`rayoptics`** independently reproduces the lens's EFL/f-number from the patent table, and the patent's own
   stated focal length and f-number agree.
2. **Cycles path-traced glass** puts ghosts at the same positions, sizes and cat's-eye shapes as our
   tracer for the same angles (position error in pixels, IoU of ghost masks).
3. **Physics laws with known answers**: Airy null at 1.22 λ/D, 2N spikes for odd N blades, energy
   conservation (flare energy plus image energy equals the input), TMM reciprocity, and ISO 9358 veiling
   glare index in the range published for 50 mm primes.
4. **Real photographs**: measurable statistics of our render (ghost/source ratios, spike structure,
   veiling lift, colour of ghosts) fall inside the range measured on freely licensed real flare photos.
5. **Blind A/B**: a viewer who did not make it cannot pick ours from real photos above chance.
   We can't run this one ourselves; the user can, with the provided side-by-side sheet.

---

## Rewritten prompt

> Upgrade this Blender 5 lens-flare project from "physically inspired" to **photographically
> indistinguishable**, by modelling one real lens end to end and proving it with checks we did not
> write.
>
> 1. **Lens.** Replace the invented prescription with a real published 50 mm f/1.4 Double-Gauss patent
>    example (cite patent number and example). Match each glass to a catalogue glass by nd/νd. Verify
>    EFL, f-number and BFL independently with `rayoptics` against the patent's stated values.
> 2. **Iris and barrel.** Model a 9-blade curved iris as a rounded convex nonagon and real clear
>    apertures per element. Every ghost must be a (distorted, clipped) image of that shape.
> 3. **Coatings.** Use realistic multilayer AR recipes (modern multicoat ≈ 0.2–0.5 % per surface in the
>    visible, a few single MgF₂ surfaces), evaluated per ray at its own incidence angle. No
>    art-directed colour choices.
> 4. **Wave optics.** Starburst from the real iris (2N spikes), fine ciliary corona, Fresnel edge ringing
>    inside ghosts, faint dust/scratch scatter, spectral at ≥ 31 wavelengths.
> 5. **Camera.** Add the sensor/cover-glass reflection ghost, lateral CA, vignetting, veiling glare that
>    lifts blacks to a VGI typical of a 50 mm prime, bloom, photon/read noise and a filmic transform.
> 6. **Radiometry and context.** Drive everything from an unclipped CC0 HDR sky with the sun in
>    frame at true luminance, in a photographic scene, with no fudge gain.
> 7. **Continuity.** Ghosts evolve smoothly over light angle, with no pops between baked regimes.
> 8. **Proof.** (a) `rayoptics` reproduces the lens. (b) A Cycles render of the lens as real glass
>    matches our ghost positions and shapes. (c) Known physics laws pass. (d) Statistics of our render fall
>    inside those measured on freely licensed real flare photos. (e) A blind A/B sheet against real photos
>    is produced for a human viewer.
> 9. **Deliverables.** Updated code, rebuilt `.blend`, hero stills plus a light-sweep sequence, a
>    validation report, and an honest list of what is still approximate.
