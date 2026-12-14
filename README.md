# Blender 5.0 Physically Based Real-Time Lens Flare (50mm f/1.4 Double-Gauss)

A science-accurate, real-time optical lens flare pipeline for the **Blender 5.0+ GPU Compositor**. Every visual element—two-bounce lens ghosts, spectral rainbow starbursts, ciliary corona needles, and wide-angle veiling glare—is derived offline from optical glass prescriptions, thin-film interference equations, and Fraunhofer wave diffraction, then rebuilt natively in Blender 5's GPU compositor with zero FFT lag, automatic HDR occlusion, and zero-Python live light tracking.

![Hero 1080p AgX Render](docs/images/hero_deg14.png)

## Key Features

- **Real Optical Physics (Not Presets):**
  - Exact 3D non-paraxial sequential and two-bounce ghost ray tracing (`66` surface pairs on a 7-element, 12-surface **50mm f/1.4 Double-Gauss** lens).
  - Official **Schott Sellmeier** dispersion equations $n(\lambda)$ and exact **2×2 polarized oblique Transfer-Matrix Method (TMM)** thin-film anti-reflection coatings (Zeiss T*-style 3-layer broadband AR + single-layer $\text{MgF}_2$).
  - Realistic **9-blade curved iris diaphragm** + mechanical barrel semi-diameters producing authentic caustic rims, astroid/swallowtail folds, and off-axis cat's-eye clipping.
  - **100-wavelength (390–700 nm)** CIE 1931 2° Fraunhofer diffraction FFT with sub-micron optical polishing phase roughness (`0.21 rad` RMS, Strehl `0.954`) and micro-dust motes for authentic rainbow ciliary corona needles.
- **Zero-FFT Real-Time GPU Compositor Architecture:**
  - Eliminates Blender's heavy full-res `CompositorNodeConvolve` (`~220 ms`) and `CompositorNodeGlare` (`~55 ms`).
  - Vectorized `2 × VectorMath(DOT_PRODUCT) + MapUV(Clip)` affine ghost projection on `128×128` 3-regime float32 sprites (`0.35×` ghost canvas) with float16-safe kilo-flux scaling.
  - Exact `512×512` Fraunhofer starburst + ciliary corona placed at native `1920×1080` via `MapUV(Clip)` (`60.31 dB` PSNR vs exact FFT).
  - 3-level NNLS-fitted `Fast Gaussian` pyramid (`0.25×, 0.125×, 0.0625×`, `55.86 dB` PSNR vs CIE Glare Spread Function) providing full-scene veiling glare across all highlights and specular reflections.
- **Zero-Python Live Tracking & Real HDR Occlusion:**
  - Native Blender **Simple-Expression Drivers** (`is_simple_expression = True`) project any 3D Light through the active Camera in real time—works immediately even with **Auto-Run Python Scripts disabled (`--disable-autoexec`)** and zero security popups.
  - GPU `MapUV` occlusion sampler measures actual rendered HDR light visibility so foreground geometry smoothly dims and fully blocks ghosts and starbursts (`0.0` flux behind solid pillars).

![9-Frame Occlusion and Tracking Sweep](docs/images/occlusion_sweep_sheet.png)

## Quick Start (Blender 5.0+)

All runtime 32-bit float OpenEXR assets (`31` files) are **packed directly inside the `.blend` files**:

1. Open [`blend/double_gauss_50mm_showcase.blend`](blend/double_gauss_50mm_showcase.blend) in **Blender 5.0.1+** (no Python auto-run required).
2. Switch the 3D Viewport to Rendered/Material Preview with **Viewport Compositor = Always** (or scrub frames `1–9`).
3. Move `HeroKeyLight`, rotate/move `HeroCam`, or adjust focal length—the flare tracks automatically and occludes behind `OccluderPillar`.
4. To reuse the compositor node group in your own scene, **File → Append** `DoubleGauss_50mm_LensFlare` (10 ghosts) or `DoubleGauss_50mm_LensFlare_8G_Fast` (8 ghosts) from [`blend/double_gauss_50mm_lens_flare.blend`](blend/double_gauss_50mm_lens_flare.blend).

## Validation & Benchmarks

All verification JSON reports are stored in [`validation/`](validation/):

| Check | Measured | Reference / Target | Status |
| :--- | :--- | :--- | :--- |
| TMM thin-film optical reciprocity | `1.13e-17` max error | `0.0` | Pass |
| Cooke Triplet 50mm f/4.5 (15 pairs, 3D vs paraxial ABCD @ 1°) | `0.2127%` centroid, `0.5801%` mag | `< 1.0%` | Pass |
| Double-Gauss 50mm f/1.4 primary optics | `EFL = 50.000 mm`, RMS spot `0.0108 mm` (f/2.0) | `50.0 ± 1.0 mm` | Pass |
| Airy first dark ring (50mm f/2.8, λ = 550 nm) | `1.219651 λ/D` | `1.219670 λ/D` (`0.00154%` err) | Pass |
| N-blade aperture spike counts (`N = 5, 6, 7, 8, 9`) | `10, 6, 14, 8, 18` | `2N` (odd), `N` (even) | Pass |
| Spectral dispersion ratio (`650 nm / 450 nm` first null) | `1.444257` | `1.444444` (`0.0130%` err) | Pass |
| Zero-Python driver tracking error (9 frames, `--disable-autoexec`) | **`0.0001 px`** max | `< 2.0 px` | Pass |
| Solid-pillar occlusion attenuation (`F01`, `F05`) | **`0.0` flux** (`1.51M` unoccluded) | `0.0` | Pass |
| Auto HDR flux recovery calibration | `1000000.7 / 1000000.0` (`1.0000`) | `1.00` | Pass |
| Starburst vs exact `512×512` Fraunhofer FFT | **`60.31 dB` PSNR**, sum ratio `1.0000` | High fidelity | Pass |
| 3-level CIE veiling pyramid vs `psf_veiling_glare_256.exr` | **`55.86 dB` PSNR**, `R² = 0.9990` | High fidelity | Pass |
| 15-ghost compositor vs 66-pair ray-traced `gt_sweep_deg14.exr` | **`39.57 dB` PSNR**, energy ratio `0.8214` | `~0.90` in-frame | Pass |
| **RTX 5050 1080p GPU pass time** (`K=1..8` warmed slope) | **`4.92 ms`** (8G), **`6.52 ms`** (10G) | `44–59×` faster than v1 (`289 ms`) | 60 FPS budget |

### Visual Diagnostics

| Ray-Traced 2-Bounce Ghost Bank (16 × 3 Regimes) | 9-Blade Curved Iris & Ciliary Corona |
| :---: | :---: |
| ![Ghost Sprites](docs/images/ghost_sprites_sheet.png) | ![Diffraction Closeup](docs/images/diffraction_closeup.png) |

| CIE Veiling Pyramid Fit (`55.86 dB`) | Solid-Pillar Occlusion (`0.0` Leak) |
| :---: | :---: |
| ![Pyramid Fit](docs/images/pyramid_fit_comparison.png) | ![Occluded Frame](docs/images/occluded_behind_pillar.png) |

## Repository Structure

```text
├── blend/                          # Ready-to-open packed Blender 5.0 .blend files
│   ├── double_gauss_50mm_showcase.blend
│   └── double_gauss_50mm_lens_flare.blend
├── src/physical_lens_flare/        # Core Python physics & Blender 5 rig package
│   ├── exr_io.py                   # Zero-dependency float32 linear OpenEXR writer/reader
│   ├── optics_engine.py            # 3D non-paraxial ray tracer, Sellmeier, TMM AR coatings
│   ├── diffraction_engine.py       # 100-wavelength Fraunhofer FFT, ciliary corona, CIE GSF
│   ├── fast_assets.py              # Atlas packer & NNLS 3-level CIE veiling pyramid fitter
│   └── blender_rig.py              # Blender 5.0 GPU compositor node builder & simple drivers
├── scripts/                        # Reproducible build & verification CLI entry points
│   ├── build_all.py                # Rebuilds all offline EXRs, manifests, and validation plots
│   ├── build_showcase.py           # Rebuilds packed .blend files & runs occlusion test
│   └── verify_and_benchmark.py     # Flux calibration, PSNR checks, & GPU slope benchmark
├── assets/                         # Optical & kernel manifests (heavy EXRs gitignored)
├── validation/                     # JSON validation reports & benchmark measurements
└── docs/images/                    # Rendered visual proofs & optical verification plots
```

## Rebuilding From Scratch

Requires **Python 3.10+** (`numpy`, `scipy`, `pillow`) and **Blender 5.0+**:

```bash
pip install -r requirements.txt

# 1. Regenerate all offline optical ghosts, Fraunhofer diffraction kernels, 128px sprites, and CIE pyramid fit
python scripts/build_all.py

# 2. Rebuild packed Blender 5.0 .blend files and run the 9-frame --disable-autoexec occlusion sweep
blender --background --disable-autoexec --python scripts/build_showcase.py

# 3. Run flux calibration, ground-truth PSNR fidelity checks, and RTX 5050 GPU slope benchmark
blender --background --disable-autoexec --python scripts/verify_and_benchmark.py
```

## References

- Hullin, M. B., Eisemann, E., Seidel, H.-P., & Lee, S. (2011). *Physically-Based Real-Time Lens Flare Rendering*. ACM SIGGRAPH.
- Lee, S., & Eisemann, E. (2013). *Practical Real-Time Lens-Flare Rendering*. Computer Graphics Forum (EGSR).
- Wyman, C., Sloan, P.-P., & Shirley, P. (2013). *Simple Analytic Approximations to the CIE XYZ Color Matching Functions*. JCGT.

## License

[MIT](LICENSE)
