# Speed: what a Blender user waits for, measured

**Machine.** A cloud container with 4 vCPUs and no GPU, Python 3.13, numba 0.68. This is *not* the 4-core laptop the goal
names. Laptop timings are still unmeasured and could be slower (lower clocks, thermal limits) or faster (higher boost
clocks).

**What is timed.** The flare stage only. The user's own Cycles render comes before it and is not included.

## Where the time went (before this step)

`bench.py` profiles a 480×270 frame with one sun, at preview quality:

| stage | time | depends on |
|---|---|---|
| ghost tracing | 8–9 s per light | lens optics, f-stop, light direction (**not** resolution: the ray budget is fixed) |
| lens products: PSF, veil, relative illumination | 9–10 s, once | lens, f-stop, frame size |
| camera chain: convolution, lateral colour, sensor | 0.07 s (480 px), 1.1 s (1080p) | everything, every time |

Ghost tracing measured 8.1 s at 480×270, 8.8 s at 960×540 and 6.9 s at 1920×1080 (one-off runs). Of a typical 8 s:
- 4.6 s plans the 136 ghost paths (scout rays, Fresnel-ringing fits);
- 3 s traces about 16 million rays.

**Every kept path is visible.** Its peak is between 1 % and 29,000 % of the frame's median brightness, so leaving paths out
would change the picture.

## What changed

1. **Nothing is recomputed that did not change.**
   - Ghost layers are cached by what they depend on: lens optics, f-stop, light direction, frame size and quality.
     Intensity, veiling glare, vignetting, noise and ISO act later, so they reuse the traced ghosts.
   - Lens products are cached in three levels:
     - optics (with the diffraction pattern, which does not depend on coating);
     - PSF, which adds dust and roughness;
     - veil, which adds the veiling glare index.

     So dust re-runs only the scatter (0.5 s), and glare only the veil (0.04 s).
   - The combined glare kernel and the lateral-colour sample positions are kept for the next frame.

   `spectral_psf` was split into `diffraction_kernel` + `add_scatter` with the same arithmetic. The golden images still
   match bit for bit.
2. **The add-on keeps the last render.** After Render Flare, changing any flare setting re-flares the kept plate, and Cycles
   is not run again. The update waits until the controls have been still for 0.3 s, so dragging a slider does not start a
   render at every step.
3. **Live updates run on a proxy of at most 960 px** (`pipeline.proxy`): the plate binned k×k. Each light's in-focus disc
   is added before binning, so energy and positions carry over exactly. Tested against the full frame binned: total energy
   within 1 %, picture within 5 % away from the sun core (`tests/test_pipeline.py`). Render Flare and Animation still give
   the full size at the chosen quality.
4. **A "draft" ghost tier for live updates** (`draft_quality.py`): coarser scout grids, about 8× fewer rays, and no Fresnel
   edge ringing. FLIP against Final, through AgX:

   | plate / lens | Preview | Draft | Draft ghost time |
   |---|---|---|---|
   | day, multicoat | 0.0037 | 0.0056 | 1.0 s |
   | sunset, multicoat | 0.0103 | 0.0120 | 1.4 s |
   | day, uncoated | 0.063 | 0.084 | 1.2 s |
   | sunset, uncoated | 0.068 | 0.094 | 1.6 s |

   On a multicoated lens, Draft is as close to Final as Preview is. On an uncoated lens neither is close (see
   `research/controls/REPORT.md`). Draft is used only while you adjust; the final frames do not use it.

   Turning ringing off saves 0.4–1.05 s per light on top of the smaller ray counts (tiers C → D in `draft_quality.json`).
5. **The iris shape function** that the PSF evaluates on a 4096² pupil grid is now a parallel numba loop with the same
   arithmetic and no fastmath. It matches NumPy bit for bit (checked for straight, curved and round blades) and is 16×
   faster: 0.05 s instead of 0.85 s.

6. **Relative illumination as one batched trace** (`ghost_renderer.primary_power_batch`). The 627 field nodes ×
   5 wavelengths are traced in a few large launches instead of 3,135 small ones, each node keeping its own window, R2
   points and growth rounds. It agrees with the per-node version to 1.4e-14 relative, not bit for bit: fastmath reorders
   one division. The kernel time went from 1.2 s to 0.16 s for 81 nodes. For the whole map the rays themselves are now the
   cost: 2.6 s → 1.7 s.
7. **Draft-only shortcuts**, which never affect Render Flare or Animation:
   - the live view uses a 17×10 vignetting-map node grid instead of 33×19: at most 0.22 % different (mean 0.04 %), and
     0.6 s instead of 2 s;
   - ghosts are blurred per sigma bin (bins 25 % apart) instead of one filter per ghost: 0.9 s → about 0.1 s.
8. **The PSF and veil depend only on the lens geometry, dust and VGI**, not on coating, so a coating change no longer
   recomputes them.

Shipped draft (`draft_quality.json`, `shipped_draft`), FLIP against Final: day multicoat 0.0068, sunset multicoat 0.0121,
day uncoated 0.086, sunset uncoated 0.096. Ghost time 1.1–1.4 s per light.

## Result (`live_update.py`; `live_update_live.json`, `live_update_full.json`)

These are the sunset plate's settings changed one at a time, in this order, after Render Flare.
- **Live** is the add-on's live update: a ≤ 960 px proxy at Draft quality.
- **Full** is Render Flare at full size with Preview quality (measured before items 6–8; slower than it is now).

| change | live, 960×540 render | live, 1920×1080 render | full, 1920×1080 |
|---|---|---|---|
| first flare after the render (cold) | 5.7 s | 5.5 s | 18.6 s |
| flare intensity | **0.24 s** | **0.31 s** | 1.3 s |
| veiling glare | **0.33 s** | **0.38 s** | 1.6 s |
| lens vignetting | **0.19 s** | **0.28 s** | 1.1 s |
| sensor noise / ISO | **0.25 s** | **0.41 s** | 1.3 s |
| dust | **0.86 s** | **0.93 s** | 4.0 s |
| lens look, first time | 3.1 s | 3.8 s | 15.7 s |
| f-stop, first time | 6.6 s | 6.6 s | 20.2 s |
| back to a look / f-stop already seen | **0.31–0.35 s** | **0.37–0.43 s** | 1.8–4.0 s |

**Against the goal (Preview under 1 s on 4 cores):**
- **Met** for the artistic and sensor controls, dust, and going back to any look or f-stop already used, at any render size.
- **Not met** the first time a lens look is used (3–4 s) or an f-stop (6.6 s). An f-stop change needs a new diffraction
  pattern (a 4096² FFT of the pupil plus a summed-area table, about 2 s), a new vignetting map, and new ghosts.

  Blender's interface is blocked while this runs.

## Not done, in order of payoff

1. **Run the re-trace off Blender's main thread.** The interface would stay responsive during a look or f-stop change; the
   kernels would need `nogil`.
2. **Disk cache for lens products**, so a look or f-stop that was used once is fast in later Blender sessions too.
3. **A smaller pupil FFT for the draft diffraction pattern** (2048² instead of 4096²). It needs a FLIP check on the
   sunstar.
4. **A batched ghost planner.** It plans 136 paths one at a time, and 1.4 s of its time (Preview) goes to paths that end up
   skipped.
