# imaging_v3: spectral PSF, veiling glare, camera chain

Scope: build only. Geometry 36 × 20.25 mm, 1920×1080 (pitch 18.75 µm) and 3840×2160, f/5.6,
EFL 49.9994 mm, 31 wavelengths 400–700 nm.
Code: `diffraction_engine.py` (323 lines, v2 removed; `main()` kept as a 4 s self-check), `camera_chain.py` (193),
`tests/test_imaging_v3.py` (12 tests, 36 s), `research/imaging_v3/make_test_frame.py`, `test_frame_agx.png`, `metrics*.json`.

## API

- `spectral_psf(width_px, pixel_pitch_mm, f_number, efl_mm=50, n_wavelengths=31, kernel_px=None, dust=300, roughness_nm_rms=1.5, *, height_px=None, iris_sdf=None, ...)` gives float32 (ky, kx, 3) with per-channel sum 1. Default size (2H−1, 2W−1) covers every in-frame offset.
- `veiling_psf(width_px, pitch, efl_mm, height_px=, psf=, vgi_pct=1.0)` sums to eps. Combined kernel = (1−eps)·psf + veil.
- `lens_iris(lens, N)` gives `(sdf, efl)` for the shared iris in optics_engine.
- `measure_vgi(kernel, width_px)`.
- `camera_chain.apply_camera_chain(hdr, sources, psf, veil, f_number, iso, exposure, seed, *, efl_mm, vignette, lca, sensor=Sensor(), bayer=False, noise=True)`.
  Order: relative illumination on the plate, float64 padded FFT convolution (no wrap), lateral CA, ghosts × E_src × RI(source), then the sensor.
  Clips at 1/exposure. AgX white is about 16 scene units, so use exposure ≤ 1/16.
- `camera_chain.to_display_agx(linear, out_png, exposure_ev=0)` runs Blender 5.3 headless for the real AgX. `BLENDER_EXE` overrides the path.

## Method

- Near zone: FFT of the real iris (4096², 1.6× oversampled pupil) at 550 nm. Each wavelength scaled by the scaling theorem and integrated over the true pixel box (summed-area table).
- Far zone: stationary-phase asymptote from the iris boundary. Straight blades give 18 thin lines; curved blades give fans; a circle gives the Airy envelope. Handover at 0.75–1.0 × r_near (50 px at 1080p).
- Scatter: first-order roughness TIS (PSD ∝ ξ^−2.5 on 1/mm…1/λ) plus a MIL-STD-1246C dust ensemble (ensemble average: no speckle or hair).
- Veil: 1/(r² + r_c²) with r_c = f·tan 1°, neutral. Amplitude comes from the ISO field integral, so the total fraction is an output.

## Numbers

- VGI 0.999 % (ISO 18844 geometry; target 1.0 %). Targets 0.3 / 0.63 / 3.0 reproduce as 0.300 / 0.630 / 2.998. Veil eps 1.249 % (1080p), 1.250 % (4K).
- 18 spikes for 9 blades at 10° + 20°k. At f/5.6 the shared curved iris gives 18 soft fans 10.3° wide; they narrow to 7.2° at f/8, 5.3° at f/11, 3.6° at f/16.
  With the sun at 5·10⁴ × sky, a fan stays above 0.1 × sky to about 135 px at f/5.6 and about 271 px at f/16. Real-photo spike length (~6°) is matched at f/11–f/16.
- Roughness TIS (R, G, B) 0.120 / 0.145 / 0.205 % (σ 1.5 nm). Dust level 300 gives 0.025 % coverage.
- Central-pixel energy 0.935 / 0.940 / 0.948 at 1080p.
- Timings (24 cores), 1080p / 4K: spectral_psf 19.9 / 38.5 s, veiling_psf 0.8 / 1.6 s, optics maps 7.5 / 4.3 s, chain 3.5 / 13.8 s, AgX 2.8 / 3.6 s. Kernel 99 MB / 398 MB.

## Citations (P = read, S = search summary only, A = assumption)

- VGI 0.29–0.63 % for modern lenses: Imatest, docs.imatest.com/2021.1/veilingglare (P). Camera glare 1–8 %: McCann, mccannimaging.com/HDR/Glare_Limits_HDRI.html (P). SPIE 1984 grades (S).
- Spectral: Wyman, Sloan, Shirley, JCGT 2(2) 2013; CIE 15 D65; ITU-R BT.709. Diffraction: Born & Wolf ch. 8.
- Roughness: Stover, *Optical Scattering* 3rd ed.; Church, Appl. Opt. 27, 1518 (1988) (S). σ 1.5 nm and exponent 2.5 (A).
- Dust: MIL-STD-1246C (S), level 300 (A). Veil form: Stiles–Holladay 1/θ² (shape only), 1° core (A). Sun 0.533° (NASA).
- Sensor: Sony A7R III 4.51 µm, 52,000 e⁻ full well (Kasson / Photons to Photos, S). Read noise 4.3 e⁻ (ISO 100) / 1.9 e⁻ (ISO 800) (A). PRNU 0.5 % (A).

## Limitations

1. One field-independent PSF per frame. No aberration phase (matters at f/1.4–2.8).
2. The far zone has no vertex or Fresnel ripple (below 1e-9 of line level). The iris must be convex.
3. Roughness, dust, veil core, read noise and PRNU are assumptions (see above). VGI is the single control.
4. Not modelled: blooming (no cited CMOS coefficient), dark current, row noise, ADC quantisation. Bayer mode samples at the delivered pitch.
5. Ghost layers are scaled by E_src and RI only. They are not convolved or CA-shifted.
6. `test_frame_agx.png` uses a synthetic plate and a synthetic ghost.
