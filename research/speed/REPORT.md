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

## Result (`live_update.py`; `live_update_live.json`, `live_update_full.json`)

These are the sunset plate's settings changed one at a time, in this order, after Render Flare.
- **Live** is the add-on's live update: a ≤ 960 px proxy at Draft quality.
- **Full** is Render Flare at full size with Preview quality.

| change | live, 960×540 render | live, 1920×1080 render | full, 1920×1080 |
|---|---|---|---|
| first flare after the render (cold) | 8.2 s | 7.6 s | 18.6 s |
| flare intensity | **0.28 s** | **0.42 s** | 1.3 s |
| veiling glare | **0.36 s** | **0.45 s** | 1.6 s |
| lens vignetting | **0.27 s** | **0.26 s** | 1.1 s |
| sensor noise / ISO | **0.37 s** | **0.38 s** | 1.3 s |
| dust | 1.1 s | 1.05 s | 4.0 s |
| lens look, first time | 6.8 s | 6.1 s | 15.7 s |
| f-stop, first time | 8.0 s | 9.2 s | 20.2 s |
| back to a look / f-stop already seen | **0.46–1.0 s** | **0.65–1.2 s** | 1.8–4.0 s |

**Against the goal (Preview under 1 s on 4 cores):**
- **Met** for the artistic and sensor controls, and for going back to any look or f-stop already used, at any render size.
- **Dust is at about 1 s.**
- **Not met** the first time a look or f-stop is used: 6–9 s live. That time is split between:
  - relative illumination (2.6 s): 627 small ray-trace calls, each dominated by thread start-up;
  - the diffraction pattern (about 2 s);
  - draft ghosts (1–1.6 s per light).

  Blender's interface is blocked while this runs.

## Not done, in order of payoff

1. **Relative illumination as one batched trace** instead of 627 calls. Estimated 2.6 s → under 0.5 s. A mirror-symmetry
   shortcut is not exact with a 9-blade iris, so it was not used.
2. **Run the re-trace off Blender's main thread.** The interface would stay responsive during a look change; the kernels
   would need `nogil`.
3. **Disk cache for lens products**, so a look or f-stop that was used once is fast in later Blender sessions too.
4. **A batched ghost planner.** It plans 136 paths one at a time, and 1.4 s of its time goes to paths that end up skipped.
