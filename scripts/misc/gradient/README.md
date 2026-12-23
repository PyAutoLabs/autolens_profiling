# gradient

Likelihood lifecycle phase 6 (autolens_profiling#505): what a gradient evaluation of a
likelihood costs beside the forward call, and whether the gradient is correct.

- `harness.py` times the forward call and `jax.value_and_grad` (first call, steady single-call
  median, vmap per call), checks the gradient at two points and writes the cell's `gradient.json`.
- `../tooling/gradient_witness.py` holds the rules, turns the measurements into verdicts, and
  validates every stored file (`--check`).
- Each likelihood's `scripts/<dataset_type>/<variant>/gradient_breakdown.py` builds the cell's
  fused likelihood exactly as its runtime script does and calls the harness. The pilot is
  `scripts/imaging/mge/gradient_breakdown.py`.
- `fd_sweep.py` is a diagnostic. It records slices of the likelihood and never writes a
  `gradient.json`.
- `build_catalogue.py` reads each `gradient.json` as a `measurement: gradient` record (headline
  `value_and_grad.single_call_s`). A version 3 record gives each point's status, classes, likely
  causes and continuity in `gradient.points`, first point first. The block's own classes, `finite`
  and `continuity` describe the first point; its verdict and hazard cover both.

**A pass says the gradient matches the likelihood near two points. It never shows that a likelihood
is suitable for a gradient-based search.**

## What is checked

Everything is in fp64, along 3 seeded random unit directions.

1. **Step sweep.** Central differences at 13 steps from 1e-1 to 1e-8 are compared with the
   gradient. A direction agrees when 3 steps in a row are within 1e-4 of it (relative). This decides
   the verdict. (Human rulings, 2026-11-01 and 2026-12-22.)
2. **A second, ordinary point.** Every parameter moves by 0.5% to 1.5% and the sweep is repeated.
   Prior medians are often special values, such as a perfect circle. The witness passes only if both
   points pass, and says which one failed. A gradient that is not finite there fails, as it does at
   the first point. If the likelihood is not finite there, or cannot be evaluated, the verdict is
   `not_assessed`, not a pass.
3. **Continuity.** The slope on each side of the point, the noise in one value, and how the gradient
   changes at 1e-2, 1e-4 and 1e-6 either side.
4. **Forward mode.** `jax.jvp` against the reverse-mode slope. It is `not_applicable` where JAX has
   no forward rule, as for any likelihood with the NNLS solve.

The older check at steps 1e-3 and 5e-4 (Richardson) is kept for comparison and decides nothing. A
hazard is a failed verdict, or a gradient that costs more than 4 forward calls.

Checks 2 to 4 are witness version 3. Versions 1 and 2 keep their own rules.

### How the second point is chosen

Each parameter moves by 0.5% to 1.5% of its size, or of 1 if it is smaller than 1, in a random
direction from a fixed seed. A parameter that would reach or cross zero moves away from zero
instead. A regularisation coefficient or an intensity therefore stays positive, although a very
small one can grow many times. An exact zero moves either way.

Every entry of the gradient's input is moved separately, even where the model uses one value in
several places. The second point can therefore be a model that the search would never draw, and its
likelihood can be much lower.

## Likely causes

Each direction that fails gets a likely cause. It is read from the stored numbers and never changes
the verdict.

| Cause | What the numbers show |
|---|---|
| `wrong_gradient` | The differences settle, down to steps of 1e-5 or less, on a slope that is not the gradient, and the gradients near by settle too |
| `rough_function` | The likelihood jumps, kinks, moves in flat steps or scatters, so differences cannot confirm the gradient |
| `high_curvature` | The differences approach the gradient, but rounding takes over before three steps agree |
| `precision_limited` | The slope is too small to measure above the noise |
| `insufficient_evidence` | None of these is clear, or they conflict |

A wrong gradient beside a jump or a kink is usually `insufficient_evidence`. So is a likelihood with
structure finer than the steps, because the differences average over it. If that structure is finer
than about 1e-7, `wrong_gradient` can still be a false alarm.

`rough_function` does not say the gradient is right. At a kink it does mean that the gradient lies
between the slopes of the two sides. In flat steps the true slope is zero.

The constants behind the causes, the continuity check and the second point are explained beside each
one in `gradient_witness.py`. No human has ruled on them.

## Options

- `--no-forward-mode` skips the forward-mode check, which compiles the likelihood once more.
- `--point-solver certified` checks the certified solver's gradient for the image-plane point source
  and the cluster. The point source's goes in the cell's `certified/` folder. The cluster's goes in
  the cell folder itself, because the certified solver is that cell's default.

Tests: [`test/`](test/test_harness.py) (needs JAX, no dataset).
