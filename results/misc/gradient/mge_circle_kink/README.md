# The MGE gradient is right at a perfect circle: the likelihood has a kink there

**Question.** Autodiff and finite differences disagree by 0.1 to 5% on the MGE likelihoods at `ell_comps` = 0, and agree everywhere else. Is the gradient wrong?

**Answer: no.** `lp.Gaussian` has a genuine kink at zero ellipticity. Autodiff gives the slope on one side of it. A central difference averages the two sides.

## Cause

`lp.Gaussian` has width `sigma / sqrt(q)` in the eccentric radius. Written in `e = ell_comps`, its exponent near the circle is

`-(r^2 - 2 (e1 (x^2 - y^2) + 2 e0 x y) - 2 |e| r^2) / (2 sigma^2)`

The first `e` term is smooth. The `|e|` term is a cone: at fixed `sigma` the Gaussian gets larger whichever way it is stretched. `lp.Sersic` and `lp.Exponential` use the eccentric radius alone, which has no such term, and they are smooth at the circle.

PyAutoGalaxy moves a traced `ell_comps` of exactly (0, 0) by 1e-8 along its second component, so autodiff returns the slope on that side.

## Evidence

`imaging/mge/hst`, the real 8-parameter model at its prior medians, slope along the second ellipticity component:

| | Autodiff | Right of the circle | Left of the circle | Central difference |
|---|---:|---:|---:|---:|
| Lens, as shipped | -9279.9 | -9280.8 | -9328.4 | -9304.6 |
| Lens, kink removed | -9304.6 | -9305.5 | -9303.7 | -9304.6 |
| Source, as shipped | -15961.9 | -15962.1 | -15936.8 | -15949.4 |
| Source, kink removed | -15949.4 | -15949.6 | -15949.2 | -15949.4 |

"Kink removed" sets the width to `sigma`, in the test process only.

`interferometer/mge/sma`: the standard check fails in 3 of 3 directions as shipped (`../mge_circle_cloud_2026_12_25/sma.json`) and passes in 3 of 3 with the kink removed (`sma_kink_free.json`).

The returned log likelihood at the circle is 2.5e-4 below its neighbours. That is the 1e-8 move times the gradient, so it is not a jump in the likelihood.

## What follows

- **No library change is proposed.** The gradient is exact at every point that is not a perfect circle. Removing the kink would change what `sigma` means.
- The kink is small: the two slopes of the lens ellipticity differ by 0.5%.
- A failed check at the circle on a likelihood with `lp.Gaussian` is expected. Judge those likelihoods at the ordinary point.

## Not shown

- The imaging cells for AO, Euclid and JWST were not rerun with the kink removed.
- No sampler was run, so any effect of the kink on a gradient sampler is not measured.

Reproduce: `scripts/misc/gradient/circle_kink.py`. The SMA record is the standard `scripts/interferometer/mge/gradient_breakdown.py` with the same replacement (`circle_kink.kink_free_gaussian`). Run on 2026-12-25 on a 4-core cloud machine with PyAutoGalaxy e11ae29e, PyAutoArray 254d35e5 and PyAutoLens 30d23e284; nothing here is a timing.
