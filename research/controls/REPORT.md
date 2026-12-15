# Which controls to give a Blender hobbyist: measured, not guessed

**Question.** The engine has more than a dozen physical parameters. Which ones visibly change the picture, and which can
be hidden without anyone noticing?

**Method.** `make_plates.py` renders three Cycles plates at 480×270 and 64 spp:

- **day**: a sun high in a blue sky, at f/5.6.
- **sunset**: a low, orange sun behind blocks, at f/5.6.
- **night**: a 1500 W street lamp (point light) and an 800 W car light (spot), at f/2.8.

`sensitivity.py` then changes **one** setting at a time against a baseline:
- the lens as designed (multicoat, no filter);
- dust level 300, roughness 1.5 nm, veiling glare 1 %, sensor reflectance 0.05;
- the plate's own f-stop, ISO 100, noise off, preview quality.

Both the baseline and the variant are shown through Blender's AgX view, which is what the user sees. They are compared
with NVIDIA FLIP (LDR) using two numbers:
- the **mean** over the frame;
- the **99th percentile**, which catches a change in one ghost that the mean dilutes.

**Visibility threshold.** This is our choice, stated so it can be challenged: a setting counts as visible if, on any plate,
the mean FLIP is at least 0.01 or the p99 is at least 0.1. For scale, Preview against Final on the multicoated lens scores
0.004–0.010.

## Results (`sensitivity.json`; FLIP mean per plate, max p99)

| setting | value | day | sunset | night | p99 | verdict |
|---|---|---|---|---|---|---|
| f-stop | f/1.4 | 0.246 | 0.150 | 0.145 | 0.55 | **visible**: corner darkening, ghost size |
| f-stop | f/2.8 | 0.039 | 0.051 | — | 0.42 | **visible** |
| f-stop | f/5.6 (night) | — | — | 0.026 | 0.26 | **visible** |
| f-stop | f/11 | 0.035 | 0.062 | 0.041 | 0.38 | **visible**: sunstar spikes |
| f-stop | f/16 | 0.046 | 0.080 | 0.053 | 0.42 | **visible** |
| coating | single MgF2 | 0.071 | 0.146 | 0.033 | 0.50 | **visible**: more, warmer ghosts |
| coating | uncoated | 0.455 | 0.720 | 0.533 | 0.97 | **dominant**: frame-filling ghost haze |
| front filter | coated | 0.007 | 0.010 | 0.003 | 0.04 | at the threshold |
| front filter | uncoated | 0.021 | 0.030 | 0.015 | 0.31 | **visible**: one extra ghost |
| dust level | clean (0) | 0.004 | 0.005 | 0.004 | 0.04 | invisible |
| dust level | 100 | 0.004 | 0.005 | 0.004 | 0.04 | invisible |
| dust level | 750 | 0.074 | 0.117 | 0.089 | 0.56 | **visible**: glow around lights |
| dust level | 1000 | 0.133 | 0.200 | 0.209 | 0.86 | **visible** |
| surface roughness | 0.5 nm | 0.005 | 0.006 | 0.005 | 0.05 | invisible |
| surface roughness | 3 nm | 0.010 | 0.014 | 0.011 | 0.13 | barely |
| veiling glare index | 0.3 % | 0.140 | 0.239 | 0.152 | 0.56 | **visible**: haze |
| veiling glare index | 3 % | 0.219 | 0.363 | 0.261 | 0.62 | **visible** |
| sensor reflectance | 0.02 | 0.009 | 0.030 | 0.009 | 0.18 | visible at sunset |
| sensor reflectance | 0.10 | 0.010 | 0.042 | 0.016 | 0.24 | visible at sunset |
| ISO, noise on (vs ISO 100, noise on) | 800 | 0.010 | 0.009 | 0.008 | 0.02 | at the threshold |
| ISO, noise on (vs ISO 100, noise on) | 3200 | 0.014 | 0.015 | 0.015 | 0.03 | barely |
| ghost quality | Final vs Preview | 0.004 | 0.010 | 0.004 | 0.03 | at the threshold |

## What the panel shows, and why

**Main panel: three controls and two buttons.**
- **Lens look** (preset). Coating era and filter are the biggest physical differences, so they are what a look changes.
- **Flare intensity**, the one artistic control. It scales the ghosts and the veiling glare together; 1 gives the physical
  result. Changing the glare share keeps total energy, so a stronger veil does not brighten the image overall. Tested in
  `tests/test_controls.py`.
- **Quality**: Preview or Final. Preview is the default because Final differs from it by FLIP ≤ 0.010 on a multicoated
  lens. See the uncoated caveat below.
- The **Render Flare** and **Animation** buttons.

**Advanced** holds only the physical settings that passed the threshold:
- **f-stop**, taken from the camera's depth of field by default;
- **coating**;
- **filter**;
- **dust**: no visible effect below about 300; strong at 750–1000;
- **veiling glare %**: very visible, and its true value is uncertain (published 50 mm primes measure 0.3–3 %), so the user
  should be able to set it;
- **lens vignetting**, the switch from step one;
- **sensor noise** and **ISO**: barely visible, so ISO stays behind the noise switch.

**Hidden, at fixed values:**
- **Surface roughness** (1.5 nm): invisible.
- **Sensor reflectance** (0.05). It is visible at sunset (FLIP 0.03–0.04), but it belongs to the camera body and a hobbyist
  has no way to know it. It stays fixed and is listed as a source of uncertainty: a real sensor could make the sensor
  ghosts up to about twice as bright, or half as bright, as shown.

## Presets (`src/physical_lens_flare/presets.py`)

| look | coating | filter | dust | why it is distinct (sweep row) |
|---|---|---|---|---|
| Modern multicoat | multi | none | 300 | baseline |
| 1970s single coat | single | none | 300 | coating single: 0.03–0.15 |
| Vintage uncoated | none | none | 300 | coating none: 0.45–0.72 |
| Cheap filter | multi | uncoated | 300 | filter uncoated: 0.015–0.03, p99 0.31 |
| Dirty front element | multi | none | 1000 | dust 1000: 0.13–0.21 |

All looks use veiling glare 1 %. VGI is **not** derived from the coating. A real uncoated lens also has more veiling glare,
so Vintage understates the haze from stray light that this model does not trace. That is a known gap.

## Three user jobs, mapped to controls

1. *"Make my sunset shot look like it went through a real lens."* Add Physical Lens Flare, then Render Flare. Defaults:
   Modern, intensity 1, Preview.
2. *"Give it a 70s or vintage character."* Change Lens look. One dropdown changes the coating and filter.
3. *"Fade the flare in as the camera pans."* Keyframe Flare intensity, then press Animation. Every frame is re-rendered,
   and the ghosts follow the sun on their own.

## A defect the sweep exposed, now fixed

The first sweep showed **coloured diagonal stripes** on the uncoated and single-coated looks. This was an artefact of the
renderer, not optics:
- Preview traced about 4 rays per covered pixel on large defocused ghosts.
- Each ray carries one of 31 wavelengths, so the R3 low-discrepancy lattice showed up as structured colour.

The fix is density-adaptive smoothing (`ghost_renderer`). In Preview only, a path is blurred by
1.0·√(32/rays-per-pixel − 1) px. `preview_smoothing.py` measures FLIP against Final; σ = 0.6, 1.0 and 1.5 were tried on
sunset, and 1.0 is the knee:

| plate | coating | Preview vs Final, before | after |
|---|---|---|---|
| day | multi | 0.0043 | 0.0037 |
| day | single | 0.0132 | 0.0091 |
| day | uncoated | 0.131 | 0.063 |
| sunset | multi | 0.0122 | 0.0103 |
| sunset | single | 0.035 | 0.015 |
| sunset | uncoated | 0.190 | 0.068 |

The flare energy in Preview stays within 0.5 % of Final. **Still open:** an uncoated Preview remains visibly different
from Final (0.06–0.07); it places the large octagonal ghosts less precisely. Use Final for the Vintage look's final
frames. The golden image was re-blessed for this change, and its drift is recorded in `tests/golden/CHANGELOG.md`.

The sweep table above was run after the fix.

## Reproduce

```bash
python research/controls/make_plates.py        # needs bpy; writes _plates/ (gitignored)
python research/controls/sensitivity.py        # ~30 min on 4 cores
python research/controls/preview_smoothing.py  # ~10 min
```
