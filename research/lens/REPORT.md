# Real lens prescription: US 3,560,079 Example 1 (Nikon, Wakimoto & Simizu, 1971)

- Source: https://patents.google.com/patent/US3560079A/en (numbers read from the PDF scan).
  Modified Gauss, 7 elements / 5 groups, F:1.4, ±23°, back focus 0.75 f, length 1.01 f. Patent f = 1, scaled ×50.
- Transcribed twice (Example table and claim 1 table identical). Paraxial self-check: EFL 1.00023 f, BFL 0.74994 f.
  Example 2 rejected (recomputed EFL/BFL off 0.12 % / 0.19 %).
- Not verified: that Example 1 is the production Nikkor-S 50/1.4.

## Independent check (rayoptics 0.9.12, d line, paraxial)

| quantity | patent ×50 | rayoptics, patent nd/vd | rayoptics, SCHOTT glasses |
| --- | --- | --- | --- |
| EFL | 50.000 mm | 50.0116 (+0.023 %) | 49.9994 (−0.001 %) |
| BFL | 37.500 mm | 37.4972 (−0.007 %) | 37.4452 (−0.146 %) |
| F/# | 1.4 | 1.4008 | 1.4000 |
| vertex length | 50.5 mm | 50.575 (+0.15 %) | 50.575 |

Real rays vs patent FIG. 2: spherical aberration and distortion (−1.05 % at 16°, −2.09 % at 23°) agree.
Astigmatism at 23° disagrees (cause not found).

## Uncertainties

1. Stop position (22.50 mm behind S1) is derived from the patent's second-set Seidel sums (±0.2 mm). It is not stated in the patent.
2. Semi-diameters come from FIG. 1 (±0.4 mm, schematic), raised where the f/1.4 axial beam needs it. Barrel details are unknown.
3. F/# is paraxial (stop r 12.29 mm). A sine-condition F/1.4 would need r = 11.81 mm.
4. Glass substitutes: |Δnd| ≤ 0.00062, |Δνd| ≤ 0.30.
5. The patent says nothing about coatings, iris blades or transmission.

Files: `prescription.json`, `make_prescription.py`, `verify_rayoptics.py`, `verify_rayoptics_output.txt`.
Regenerate: `python make_prescription.py`, then
`research\.venv-rayoptics\Scripts\python.exe -I research\lens\verify_rayoptics.py --write`.
