# Cycles glass ground truth (independent of src/physical_lens_flare)

Script: `scripts/cycles_glass_ground_truth.py`. It reads only `research/lens/prescription.json` and launches Blender 5.3 headless on itself.

```
python scripts/cycles_glass_ground_truth.py --angles 10 --budget-s 240            # about 4.5 min (this folder)
python scripts/cycles_glass_ground_truth.py --angles 0 5 10 15 20 --budget-s 240  # full set, about 23 min
python scripts/cycles_glass_ground_truth.py --angles 10 --analyse-only            # rebuild outputs from photons_10.npz
```
Other options: `--fnum --iris-rot-deg --pupil-px --mesh-step --n-phi --device --out --blender`. Needs numpy, scipy and opencv.

## Method

- **Backward photon render.** Specular paths are reciprocal. A forward render (sun plus screen) finds a 2-reflection ghost with probability about 1e-8 per path.
  - An orthographic camera looks along the light direction through the lens at 1 sample per pixel, so each pixel is one photon.
  - The Glass BSDF (roughness 0) splits each photon by exact Fresnel R/T at every surface.
- **Encoding.** The sensor is an emitter that writes world x, y and the glossy depth into the pixel colour, so the landing point and the reflection count decode exactly.
- **Geometry.**
  - One spherical-cap sheet per surface, 12 in all, using the relative IOR. A cemented interface is a single sheet.
  - Black absorbers for rims, barrel, plates, tube and the 9-blade iris.
  - The iris is a rounded nonagon with inradius 3.0725 mm at f/5.6.
  - 5.94M triangles; the largest facet deviation is 0.33 µm.
- **Frame.** Lens frame in mm, +x right, +y up. A real camera shows the image rotated 180°.

## Result at 10° (9.77e8 photons, 240 s render on OptiX / RTX 5050)

- Primary centroid 8.7792 mm vs exact chief ray 8.7800 mm (−0.8 µm). EFL·tan θ is 8.8162 mm; the difference is −0.41 % distortion.
- Primary energy is 0.526 of the pupil area. The uncoated Fresnel expectation is about 0.51, plus about 2 % from the nonagon iris.
- 2-reflection ghosts carry 9.7 % of the primary energy (uncoated). 4-reflection photons: 0.27M; 3-reflection: 107.
- Mirror symmetry in y: chi²/dof 1.06, support IoU 0.997.
- All 6 compact on-axis ghosts contain the chief-ray landing of a 2-reflection surface pair from an independent numpy trace.
- Spot checks: 0° primary −5 µm from the exact chief ray; 20° gives 17.9057 vs 17.9071 mm.

| # | centroid x,y mm | area mm² | solidity | E/primary | nearest pair (chief x), centroid − chief |
|---|---|---|---|---|---|
| 0 | 15.59, 0.00 | 7.67 | 0.80 | 5.2e-3 | S08/S12 (15.654), −0.07 |
| 1 | −6.96, 0.00 | 5.22 | 0.76 | 5.0e-3 | S07/S11 (−6.721), −0.24 |
| 2 | 11.10, 0.00 | 3.60 | 0.95 | 4.1e-3 | S09/S11 (11.180), −0.08 |
| 3 | 5.87, 0.00 | 0.14 | 0.93 | 1.8e-3 | S03/S05 (5.879), −0.00 |
| 4 | −13.03, 0.02 | 9.94 | 0.97 | 1.1e-3 | S07/S12 (−13.285), +0.25 |
| 5 | 22.31, −0.02 | 2.62 | 0.81 | 4.3e-4 | S08/S09 (22.828), −0.52 (off sensor) |
| 6, 7 | 5.85, ∓7.46 | 8.1 | 0.84 | 3.0e-4 | mirror pair, no match |
| 8, 9 | 19.97, ∓13.35 | 9.7 | 0.86 | 2.4e-4 | mirror pair, off sensor |

Union of all 2-reflection ghosts: centroid (7.57, 0.00), area 2176 mm², 33 % of it on the sensor.

## Limitations

- Only 10° was run in full.
- Ghosts are not separated per surface pair. Blobs come from a top-hat heuristic, and only those ≥ ~1e-3 of the primary are reproducible. Pair labels are nearest chief-ray matches, not measured identities.
- Uncoated, d-line, geometric optics, unpolarised, zero-size source. TIR counts as a reflection.
- Barrel, plate and tube radii, the sensor window, and the iris shape and orientation are assumptions.
- Bugs fixed during the build: inconsistent triangle winding (it inverted the IOR), and an E/E0 scale error of ×233.
