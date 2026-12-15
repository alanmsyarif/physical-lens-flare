# Golden image changes

The golden file pins the engine's output. It changes only on purpose, and each change is recorded here with how far the
old golden moved (`harness.compare`: max per-pixel relative change, total-energy change, relative L2, mean FLIP).

## v3 (initial)
Written from the pre-refactor `render_cinematic.py`, before the scene-independent pipeline. The refactor reproduced it
bit for bit.

## v3.1: density-adaptive smoothing of sparse preview ghosts
Preview quality traces only a few rays per covered pixel on large defocused ghosts. Each ray carries one of 31
wavelengths, so the R3 lattice showed as coloured diagonal hatching (strong on uncoated and single-coated lenses, faint
on this multicoated one). `ghost_renderer` now blurs a path whose density is below 32 rays per pixel by
sigma = 1.0 * sqrt(32 / rpp - 1) px. Hero quality is unchanged. Preview now lands closer to hero on every case measured
(`research/controls/preview_smoothing.json`). Drift of the old golden:

| run | max_rel_px | sum_rel | sq_rel | FLIP mean |
|---|---|---|---|---|
| preview_nonoise/open | 4.64 | 4.9e-6 | 4.1e-4 | 0.0021 |
| preview_nonoise/occluded | 1.04 | 1.1e-5 | 7.3e-4 | 0.0045 |
| preview_nonoise/out_of_frame | 4.9e-4 | 0 | 0 | 0.0005 |
| preview_noise_iso400/open | 479 | 9.7e-6 | 1.2e-3 | 0.0114 |

Total energy is unchanged (sum_rel < 1.1e-5). The large per-pixel numbers are dark pixels between hatch lines. The noisy
run moves most because the noise is drawn on the new signal.
