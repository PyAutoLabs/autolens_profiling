# Adversarial review: algorithm choice, JAX feasibility, test design

Reviewer: Claude Opus 5.5, 2026-11-28. Plan reviewed: `wiki/project/plan.md` (as of 2026-11-28).
Scope: algorithm family, engineering under JAX (jit, vmap, static shapes), likelihood behaviour,
cost model, test design, tier definitions. The plan was not modified.

## What was checked, and how

**Code read**
- `autolens/point/solver/shape_solver.py` (`AbstractSolver.steps`, `_initial_triangles`, filters),
  `point_solver.py`, `implicit_diff.py`, `step.py`.
- `autoarray/structures/triangles/array.py` (`containing_indices`, `for_indexes`, `up_sample`,
  `neighborhood`, `remove_duplicates`) and `coordinate_array.py` (outline).
- `autolens/point/fit/positions/image/pair.py`, `pair_repeat.py`, `pair_all.py` (headers and
  pairing policies).
- `autolens_profiling/scripts/cluster/image_plane/_oracle.py` (method docstring, `_seeds`,
  `_describe`, `solve`) and `_datasets.py` constants.
- The project prototype `archive/2026/12/point_solver_robust/_diagnostics_2026-11-28/tol_lib.py`.
- Evidence: `scratch/cluster_solver_grid_2026-11-28/README.md` and
  `autolens_profiling/wiki/campaigns/cluster/image_plane/cluster_pointsolver_campaign.md`.

**Web sources checked**
- lenstronomy `LensEquationSolver` source (GitHub `lenstronomy/LensModel/Solver/lens_equation_solver.py`).
- Oguri 2010 (glafic; arXiv:1005.3103). Text extracted locally.
- Keeton 2001, "Computational methods for gravitational lensing" (arXiv:astro-ph/0102340).
  Text extracted locally.
- Lombardi 2024 (gravity.jl; arXiv:2406.15280, section 4.1).
- Lenstool-HPC (arXiv:2004.06352), via its search-result summary only. Not read in full.

**Scripts run** (all in `archive/2026/12/point_solver_robust/review/scripts/`, outputs in `results/cluster/image_plane/point_solver/review/*.json`)
- `deflection_cost.py`: deflection wall time against point count on the 191-profile Pandora
  quick-fit model, NumPy and jitted JAX (laptop CPU, fp64). Output: `deflection_cost.json`.
- `seed_newton_probe.py`: lattice seeds (local minima of |r| plus sign-change cells) followed by a
  fixed-iteration damped Newton, against the library triangle solver and the oracle, on Simple
  cluster truth. Output: `seed_newton_probe.json`.
- `ring_seed_probe.py`: the same, with optional seeds on rings around every mass-profile centre.
  21 sources (truth plus 20 drawn by image-plane sampling), family `point_0`. Output:
  `ring_seed_probe.json`.

Everything not listed above is my argument and is marked as such.

---

## Findings (ranked)

### 1. FATAL: the tolerant keep rules (A1 to A5) cannot run in the JAX path as written. The 20-slot cap truncates them silently, with a spatial bias.

*Code read.* `ArrayTriangles.containing_indices` returns
`jnp.where(inside, size=self.max_containing_size, fill_value=-1)[0]`, so it keeps the **first 20 by
triangle index**. On the static lattice the index is row-major, so a truncated set keeps the
triangles nearest `y_min` and drops the rest. Nothing reports the overflow. The 20 slots are shared
by **all images of one source**, not allotted per image.

*Plan's own evidence.* Fact 7 says the tolerant rule raises kept triangles per step from 5–9 to
27–209. Every one of those runs would overflow the cap in JAX. A5 makes this worse: it must keep
every triangle that holds a singular centre, whatever the source position. That is one forced keep
per zero-core member, so at least about 190 per step on Pandora, before any image is counted.

*Static cost (argument from the code).* One later step with cap K:
- the neighbourhood holds 4K triangles;
- `up_sample` turns that into 16K triangles;
- `remove_duplicates` pads the vertex table to 2 × 16K = 32K rows, all of which are traced,
  NaN rows included.

At K = 20 that is 640 traced points per step, about 6.4k over 10 steps. Step 0 on the production
120 × 120 grid is about 14k unique vertices. At K = 200 the later steps cost 64k points, about 4.5
times step 0. The step count is set by `ceil(log2(scale / precision))`, 10 at 1.0" and 0.001".

**Change to the plan:**
- Add a "capacity" design item ahead of any keep-rule work. It needs a per-image or
  per-region budget, an overflow flag returned with the solution, and a stated policy when the
  flag fires (fall back to a higher tier, or return a sentinel the likelihood treats as invalid).
- Report **static slots × steps** as the JAX cost of each option, not the kept count measured in
  NumPy.
- Handle singular centres outside the triangle search (see Finding 5).

### 2. SERIOUS: the family the plan builds on is the outlier among established codes. All of them use a source-independent mesh plus root polishing.

*Web sources checked.*
- **Keeton 2001 (gravlens/lensmodel).** The image plane is tiled with triangles and mapped to the
  source plane. Tiles are sub-tiled recursively where det A changes sign across a tile, and "near
  the additional galaxies to resolve their critical curves". A numerical root finder then refines
  the images. The refinement does not depend on the source. Keeton also warns that mixing tile
  sizes creates gaps or overlaps in the source-plane tiling (his Fig. 4) and fixes this with 2×2
  sub-tiling.
- **glafic (Oguri 2010).** Adopts Keeton's adaptive mesh in rectangular coordinates. Critical
  curves come from marching squares.
- **gravity.jl (Lombardi 2024, §4.1).** Hierarchical binary refinement around critical lines (det A
  sign change on cell sides), observed images and lens centres, followed by Newton–Raphson. The
  paper claims only that it "generally ensures" all solutions are found.
- **lenstronomy.** Default solver: a grid of spacing `min_distance` (default 0.1) over
  `search_window` (default 10). Local minima of the source-plane distance become seeds; a seed is
  dropped if its distance exceeds `5 × min_distance × max(|mu|, 1)`. Each seed is refined
  iteratively to `precision_limit` 1e-10 with a step cap of `min_distance`, and then de-duplicated
  with `findOverlap`. There is a closed-form path for SIS/SIE/EPL (+ shear) in one plane only, and
  a stochastic solver.
- **Lenstool** (from the Lenstool-HPC description only): seeds a triangle around each **observed
  constraint** and subdivides it. That is not allowed here, so Lenstool's image-plane method does
  not apply.

*Argument.* The plan refines per source and decides with a containment test whose failure (the
non-linear map across a triangle) it then patches with a tolerance. The established design keeps
three jobs apart:
1. a source-independent mesh refined where the map is non-linear (det A sign changes, lens
   centres);
2. a cheap per-source seed pass;
3. root polishing.

Even the plan's own oracle is lenstronomy-like: it seeds from local minima of |r| and sign-change
cells, then runs Newton. Seen this way, A1–A4 are a fourth, untested way to decide which cells to
keep. C1, C2 and D1 already are the established method.

*Script run* (`seed_newton_probe.py`, `ring_seed_probe.py`; Simple truth, oracle at h = 0.1):

| Method | Misses on `point_0` (10.36, 8.15), μ −0.89 | Misses on 21 sources / 47 oracle roots |
|---|---|---|
| Library triangle solver, 1.0" | missed (also missed at 0.5" and 2.0") | 8 |
| Lattice seeds + Newton, h = 1.0 | missed | 5 |
| Lattice seeds + Newton, h = 0.5 | **found** (30 seeds) | not run |
| Lattice seeds + Newton, h = 2.0 | missed | 9 |
| h = 2.0 + rings around the 12 profile centres (864 ring seeds) | **found** | **0** |

Caveats: one model, one family, a small sample, and the cost was not tuned. The ring seeds
dominate the cost: about 864 × 40 iterations × 5 evaluations. This shows that model-informed seeding
closes the documented failure class. It does not show that it is cheap.

**Change to the plan:**
- Add a family **F, "seed and polish"**: a source-independent seed mesh (coarse lattice,
  conforming refinement at det A sign changes, rings around profile centres scaled by each
  profile's core or Einstein radius), per-source seeds (local minima of |r| plus sign-change cells,
  top-K by |r|), a fixed-iteration Newton, and acceptance at round-off.
- Benchmark F against A-to-D on identical sets.
- Demote the triangle containment test to one possible seed generator.

### 3. SERIOUS: A2, A3 and A4 cannot detect the documented failure, because they sample at the same points that already miss the member.

*Plan's evidence.* At 1.0" the traced triangle around the Simple image has area ratio +1.05: "the
corners see no sign of the member".
- A2 takes second differences at lattice vertices, so it sees only what the corners see.
- A4 evaluates the Jacobian at the corners, so it is blind for the same reason.
- A3 samples edge midpoints, which halves the blind radius but does not remove it. A member closer
  to a triangle's interior than to any sample point is invisible.

*Argument.* This is a sampling limit. No rule built only from samples can detect a feature smaller
than the sample spacing. Only model-informed methods (A5, C1, ring seeds) can see a member that
lies between samples. A2–A4 will look good on members that happen to sit near vertices, and on
average-case tests, and fail on adversarial placement (Finding 8).

There is a second problem at later steps. The full lattice is no longer present, only kept
triangles plus one ring. The A2 stencil is then truncated exactly at the edge of the kept set,
which is where it is needed.

**Change to the plan:**
- Keep A3 at most as a cheap supplement.
- Drop A2, or test it explicitly with a member placed at a triangle centroid.
- Make the member-informed mechanism (C1 or ring seeds) a requirement of tier 3, not an option.

### 4. SERIOUS: "number of deflection evaluations" is a misleading cost metric. It hides per-call overhead, compile time, padded slots and memory.

*Script run* (`deflection_cost.py`; Pandora quick fit, 191 profiles, laptop i9 CPU, fp64):

| Points | NumPy (ms) | NumPy (µs/pt) | JAX jit warm (ms) | JAX first call (s) |
|---|---|---|---|---|
| 16 | 10.2 | 639 | | |
| 256 | 12.0 | 47 | 0.94 | 10.2 |
| 4 096 | 23.8 | 5.8 | | |
| 16 384 | 59.0 | 3.6 | 18.5 | 8.2 |

Facts from this:
- **NumPy has a fixed cost of about 10 ms per call**, from the Python loop over 191 profiles. A
  later step with 300 points costs about 20 % of a 16k-point step 0, not 2 %. The oracle source
  says the same ("a call's fixed cost dominates at cluster scale").
- **JAX CPU** costs about 0.6 ms per call plus 1.1 µs per point.
- **Compiling one deflection call site takes 8–10 s** at 191 profiles.

The library solve has at least 13 call sites inlined:
- step 0 and 10 later steps (a Python loop, unrolled);
- the magnification filter, which builds a Hessian;
- the residual filter;
- the JVP `jacfwd`.

At about 10 s each, that matches the measured 181–190 s Pandora compile and the over 6 min MACS
compile (the evidence README). The RAL A2744 pilot also died of LLVM "Cannot allocate memory"
after repeated compiles (campaign ledger, 85.5 GB MaxRSS).

*Argument.* Under jit the cost is set by **static** sizes: padded NaN slots are evaluated too.
Under vmap the memory is roughly B × N_points × N_profiles × temporaries.
- At B = 64, N = 14.5k, P = 191 in fp64, one (y, x) intermediate is about 2.8 GB.
- The dPIE has several temporaries that XLA may not fuse. A batch that works on CPU can run out of
  memory on a 40 GB A100.
- On GPU, the per-step sorts (`jnp.unique` with `axis=0` is a lexicographic sort) and kernel-launch
  latency set a floor that the evaluation count does not show. For a 1–3 profile galaxy lens that
  floor dominates.

How each option is mis-ranked by the evaluation count:
- **Under-costed:** options that add call sites or sequential depth (A3 per step, A4 `jacfwd`, D1
  iterations, D2, B2 counters).
- **Over-costed:** options that only enlarge one batch (C1 or C3 points merged into step 0).

**Change to the plan.** Replace the cost metric with a vector:
- deflection call sites in the HLO (a proxy for compile time);
- static points per call × calls;
- sequential depth (number of steps);
- peak memory at vmap B = 1, 16, 64;
- warmed wall time on laptop CPU and on an A100;
- compile time at 13 and 191 profiles.

Keep the NumPy evaluation count only as a diagnostic.

### 5. SERIOUS: the A5 guarantee holds only in a narrower setting than the plan states, and its singular-centre rule is unworkable as written.

*Argument.*
- The core inequality holds. For a C² map, the affine interpolant on a triangle errs by at most
  about (R²/2)·M (Waldron-type bound; R is the circumradius for non-obtuse triangles, which the
  lattice's equilateral triangles are). The image θ* lies in its triangle, and the affine map sends
  it into the traced straight triangle, so β lies within that error of the traced triangle. So
  containment is safe for one lens plane *if M bounds the vector second derivative in a consistent
  norm*.

The plan understates five things:
- **(a) Multi-plane.** The map is a composition. Its second derivative involves products of
  earlier-plane Jacobians and second derivatives, so the bound needs a first-derivative bound for
  every earlier plane as well. The Simple and A2744 test models have mass at more than one
  redshift (8 planes for A2744).
- **(b) Ellipticity.** A circular "from distance" bound does not bound an elliptical profile. The
  bound gains q-dependent factors, which grow large at high ellipticity with a small core.
- **(c) Divergent second derivatives.** M is infinite not only at zero-core dPIE and point-mass
  centres. It is also infinite at NFW centres (∇²α ~ 1/r) and for power laws. Forced keeps grow
  with the number of members and overflow any static cap (Finding 1).
- **(d) Floating point.** The barycentric test has exact-tie behaviour that changed with XLA's FMA
  contraction (the `array.py` comment on PyAutoArray#703). A "certified" rule needs an epsilon
  margin.
- **(e) Completeness.** D2 certifies that a *found* root exists and is unique. It says nothing
  about roots that were *not* found. The tier-2 "never loses" claim rests on A5 alone.

**Change to the plan:**
- Restrict the tier-2 claim to one lens plane plus profiles with derived bounds.
- Excise a disc around each singular centre. Inside the disc, show with the profile's own κ bound
  that |μ| < `magnification_threshold`, which the tier contract allows: images below the threshold
  are not misses. For a singular isothermal profile det A → −∞ at the centre, so this disc exists
  and is easy to size. Drop "never discard".
- Consider the first-derivative exclusion test instead of the second-derivative one: a cell is
  root-free if |r(c)| > R · sup‖A‖. It needs only Lipschitz bounds, which are easier to derive per
  profile, and it is the standard branch-and-bound step.

### 6. SERIOUS: tolerant rules make the likelihood worse unless D1 with round-off acceptance is mandatory.

*Code read.* The fit default `FitPositionsImagePairRepeat` uses `unmatched_model_policy =
"magnification_filter"`. Every model image with |μ| above threshold that is not the nearest
neighbour of any observed image is penalised by its distance to the nearest observed image.
`FitPositionsImagePairAll` marginalises over permutations, so the number of model images changes
the permutation set. The residual filter accepts a candidate up to `residual_threshold ×
precision` = 0.01" in the source plane.

*Argument.*
- **(a) Duplicates.** Fact 7 reports near-duplicates near |μ| ~ 180. Each unmatched duplicate adds
  (d/σ)². With σ = 0.005" (Simple) and d of a few mas, that is order 1 and flickers between
  neighbouring models. The prototype hides this with a 0.01" post-hoc de-duplication that the
  library does not have.
- **(b) False positives near caustics.** If the source lies within the tolerance *outside* a fold
  caustic, triangles straddling the critical curve are kept to the last step, and their centroids
  have source residual about equal to the distance to the caustic. Below 0.01" they pass the
  residual filter. The model then predicts an image pair that does not exist, which can *raise* the
  likelihood of a wrong model. That is worse than a miss.
- **(c) Missed images.** A miss costs about (separation/σ)², up to about 10⁶. Because finer grids
  are not monotonically safer (evidence README; campaign ledger), these misses depend on lattice
  alignment and appear as random holes in the likelihood. A nested sampler rejects them with a
  slight bias; an HMC run reports them as divergences. The implicit gradient cannot see them.
- **(d) What survives.** The implicit-diff rule is correct for any tier whose outputs are true
  roots. D1 improves it, because the rule assumes β = θ − α(θ) exactly, and D0 centroids carry a
  residual of order the precision.

**Change to the plan:**
- Make D1 (fixed-iteration Newton, acceptance |r| < 1e-8 and Newton correction < 1e-7) part of
  *every* tier, Fast included. This replaces the 10 × precision residual filter.
- De-duplicate after Newton at about 1e-6", not 0.01".
- Guard fold pairs: two seeds that converge to one root may mean the partner was lost. Require
  parity bookkeeping (Finding 9).
- Add a metric: **image-count flicker rate** along 1-D parameter sweeps through a fixed model,
  plus a count of spurious candidates whose oracle partner is missing.

### 7. SERIOUS: the compile-time items (E2) are listed but have no option. They are a prerequisite, not an orthogonal saving.

*Code read.* `steps()` is a Python `for` loop, so jit unrolls it. Steps 1 to n have identical
static shapes (cap → 4·cap → 16·cap), so they can be a `lax.scan` with one copy of the deflection
in the HLO.

*Argument.* The 188 scaling members share one functional form, so the tracer could evaluate them as
one vectorised profile, with stacked parameters and a single kernel. Compile time would then be
O(1) in the number of members instead of O(N). Today every option that adds a call site costs about
10 s of compile at 191 profiles (Finding 4).

**Change to the plan:**
- Add E3: scan the later steps.
- Add E4: batch every per-step evaluation (vertices, midpoints, Newton seeds) into one call.
- Add E5: profile-family vectorisation, as a library proposal through Mind.
- Measure each option's compile time at 191 profiles before judging it.

### 8. SERIOUS: the test sets cannot support "cannot lose images in reasonable setups". "Reasonable" is undefined and the draws are too few and too benign.

*Argument, with a numerical bound.* Zero misses in n independent images bounds the miss rate below
3/n at 95 % (the rule of three). Bounding 1e-3 per image therefore needs **at least 3 000
independent images with zero misses**. Images from one draw-source are correlated (pairs are lost
together: draws 73 and 81 in the ledger), so the effective n lies between the number of
draw-sources and the number of images. Plan for about 1 000–3 000 draw-sources.

Oracle cost:
- 6 s per draw-source on Simple, about 2–5 h of CPU in total;
- 84–172 s per draw on A2744, so 1 000 draws is 1–2 days of CPU: a RAL array, which needs the
  human's OK.

The existing stress set found every miss in 3 of 100 draw-sources. The 5-draw pilot found none.
Rare-geometry misses dominate.

*Missing configurations* (each should be its own targeted set with a parameter sweep, not left to
random draws):
1. Member centred exactly at a triangle centroid, and at a vertex, of the step-0 lattice. Sweep
   the member's offset over one lattice cell, which also exposes the alignment dependence.
2. A member whose Einstein radius or core is smaller than the triangle side (b from 0.05" to 1"),
   with images at 0.1–0.5" from it.
3. Sources on or within 1e-4–1e-2" of fold and cusp caustics, on both sides, to test misses and
   false positives (Finding 6b).
4. Radial-caustic pairs. The ledger's draw 81 (a 0.33" pair) is missed at every scale.
5. High ellipticity (q ~ 0.3) with a small core, and a power law with slope ≠ 2.
6. Multi-plane with mass in two or more planes, including a line-of-sight halo near an image.
7. Galaxy-scale lenses with a subhalo on or near the Einstein ring. This is the tier-4 domain,
   and today's set has only "one subhalo".
8. Images within one triangle side of the field edge, and sources whose images fall outside the
   field. Field-extent misses dominated the bbox rows.
9. Seven- and nine-image configurations, and sources inside several caustics.
10. A smooth-only control, to catch regressions on the easy case.

*Sampling.* Draw part of each set by **image-plane sampling**: θ uniform over the field, β = traced(θ).
This weights sources by total magnification. Real observed systems are magnification-biased in the
same way, so it is both more realistic and more adversarial than uniform β.

*Definition to make the claim falsifiable.* A setup is reasonable if all of these hold:
- the field covers every image with |μ| ≥ μ_thr plus a margin m (e.g. 2 step-0 sides);
- every profile's core or Einstein radius is at least r_min (stated);
- no two images with |μ| ≥ μ_thr are closer than s_min (e.g. 0.05"), *or* the solver returns a
  "near-critical" flag;
- there are at most P lens planes.

The tier-3 contract is then "miss rate < 1e-3 per image at 95 % within that domain", tested on
those sets.

**Change to the plan:** write this definition and the per-set draw counts into the plan before
any results, and add sets 1–10.

### 9. SERIOUS: the oracle is itself a lattice method and may share the solver's blind spot. One cheap topological check is missing.

*Code read.* The oracle uses a uniform lattice (h = 0.1 for `viz_cluster`) with local-minimum and
sign-change seeds, Newton, local refinement around roots already found, and a stability re-run at
h/2. If a sub-h critical loop around a zero-core member hides a pair at both h and h/2, it is missed
twice and flagged stable. It already records `parity_sum_accepted`, but nothing gates on it.

*Argument.* For a non-singular, transparent lens and a source off the caustics, the image parities
sum to +1: the odd-number theorem, counted *before* any magnification cut and including faint core
images. The degree check catches any odd loss, such as a lone saddle beside a member. It does not
catch a lost opposite-parity pair. Singular centres change the count in known ways.

**Change to the plan:**
- Gate the oracle on the parity sum (cored profiles) and add ring seeds around every profile centre
  to the oracle.
- Calibrate it on analytically solvable multi-image cases beyond SIS + shear: the binary point
  mass, SIE (lenstronomy-style closed form) and EPL.
- Expose the parity sum as a runtime "possible miss" flag in tiers 2 and 3. A static-shape
  `jnp.sum(sign(det A))` over the candidates costs almost nothing.

### 10. SERIOUS: tiers 3 and 4 are one algorithm with knobs, and tier 2 versus tier 1 is unclear.

*Argument.* Under the plan, tier 4 is A0+B0+D0 and tier 3 is A2/A3+B2+D1. Under family F
(Finding 2) both are one code path with knobs: lattice h, rings on or off with density, K seeds,
Newton iterations. Two code paths double the JAX maintenance (pytree registration, implicit diff,
the cap) for no gain.

Tier 1 (the oracle) is not certified either. If tier 2 is A5 on a coarse lattice, tier 2 is the
only *proof*-backed tier, and the oracle would serve as an independent check of it. That makes
the two complementary, but it means tier 1 is not "the reference" for tier 2's claim.

**Change to the plan:**
- One algorithm (F) with a settings ladder:
  - Fast: coarse h, no rings, small K;
  - Adaptive: rings, det A refinement;
  - Certified: add the bound-based exclusion of every discarded cell (Finding 5).
- Keep the oracle as an offline, NumPy-only reference.

### 11. SERIOUS: C1 patches create hanging-node gaps, and C3 multiplies cost and the overflow problem.

*Web source checked.* Keeton 2001 (Fig. 4): where tile resolution changes, the source-plane tiling
gets gaps and overlaps. He fixes it with 2×2 conforming sub-tiling.

*Argument.*
- A fine patch dropped onto the coarse lattice (C1 as described) has T-junctions on its boundary.
  An image under a gap is lost, which recreates the very loss C1 is meant to fix, at the patch
  rim.
- C3 with k offset lattices costs k times step 0, and each lattice has its own 20-slot cap in JAX.
  Merging them needs a cross-lattice de-duplication of size (k·cap)².

**Change to the plan:**
- Specify C1 as conforming refinement (2×2 or red-green), or move member handling to Newton seeds
  (ring seeds), where gaps cannot occur.
- Price C3 explicitly. It is dominated by C1/rings unless shown otherwise.

### 12. MINOR: B2 sticky retention mixes refinement levels.

*Argument.* The JAX containers hold one level per step, and `up_sample` assumes a single level.
Sticky footprints need a multi-level container (or footprints re-expressed at the current level,
multiplying count by 4 per step retained), age counters and a larger cap. Fact 5 (loss at step 1)
is better handled by D1 seeds, which stop depending on later steps, or by a tolerance only at
steps 0–1.

### 13. MINOR: the miss criterion lets duplicates count as hits and does not define a spurious candidate.

*Argument.* Within 0.01" a duplicate counts as a hit, and no candidate counts as spurious.

**Change to the plan:** match candidates to oracle roots one-to-one (Hungarian, ≤ 0.01"). Define a
spurious candidate as one with no partner and |r| > 1e-8, and a duplicate as one with no partner
whose distance to another candidate is ≤ 0.01".

### 14. MINOR: E1 is stated too narrowly.

*Argument.* For several lens planes, one multi-plane ray-trace still yields every plane's
positions. A shared vertex set therefore still amortises over sources at different redshifts, at
the cost of storing a (V, n_planes, 2) table. The bigger amortisation is a source-independent mesh
(Finding 2): with 60–90 sources per cluster, per-source refinement is repeated 60–90 times.

---

## Survived

- **S1. The diagnosis (facts 1–6) is consistent with linear-interpolation error.** The failure
  appears where the map is most non-linear across a triangle (beside members, area ratios far from
  the local value), and the distance falls about 4× per halving (0.017 → 0.007 → 0.0014"), which is
  the quadratic scaling. I did not rerun the trace.
- **S2. E1's exact rescaling holds for one lens plane** (α scales by D_ls/D_s), and the evidence
  README checked it against the uncached solver.
- **S3. The implicit-diff contract survives any tier that returns true roots.** It is improved by
  D1 (Finding 6d). The padded-row sanitising in `implicit_tangents_from` already handles a
  variable number of finite rows under a static cap.
- **S4. The A5 inequality itself is sound for one plane** (Finding 5), so a certified tier is
  achievable on a restricted domain, as the plan already hedges.
- **S5. "Truth is the oracle, not the solver at 0.1"" is the right rule** (fact 8). Finding 9
  narrows how far the oracle can be trusted. It does not overturn the rule.

## Static-shape formulations, by option

| Option | Data-dependent control flow needed | Static-shape form | Verdict |
|---|---|---|---|
| A1 | none beyond today's | as today, but needs the cap redesign (F1) | feasible; cost set by the cap |
| A2 | stencil across kept triangles at later steps | step 0 only (full lattice stencil) | feasible at step 0; blind by construction (F3) |
| A3 | none | evaluate midpoints in the same batch as the next level's vertices | feasible; +1 batch per step |
| A4 | none | `jacfwd` over vertices: 3× points, +1 call site | feasible; costly to compile |
| A5 | per-profile bound per triangle | (N_tri × P) elementwise bound: cheap | feasible; singular centres need excision (F5) |
| B1 | none | cap × 4^degree growth | feasible; costly |
| B2 | multi-level kept set, ages | footprints at the current level × 4^m, plus a counter array | very costly (F12) |
| C1 | patch merge, conforming refinement | fixed per-profile patches concatenated into step 0 | feasible as rings or Newton seeds; T-junctions if a mesh (F11) |
| C2 | variable refinement count | fixed top-K flagged cells refined to a fixed depth | feasible with a K cap plus an overflow flag |
| C3 | merge and de-duplicate | k lattices batched, (k·cap)² de-duplication | feasible; k× cost |
| D1 | convergence loop | `fori_loop`, fixed iterations, damped, step cap | feasible and cheap |
| D2 | interval Jacobian enclosure | Kantorovich test with A5's M bound | feasible only with derived bounds; proves existence of found roots, not completeness |
| F (new) | seed selection | stencil minima + `lax.top_k` → vmap Newton → mask de-duplication | the most JAX-friendly; no per-step `jnp.unique` sorts |

## Options the plan has missed

1. **Seed and polish (family F)** with model-informed ring seeds (Finding 2). Probed: 0 of 47 misses
   on 21 Simple sources, against 8 for the library at 1.0".
2. **A source-independent mesh shared by all sources of a model** (Keeton, glafic, gravity.jl).
3. **Lipschitz (first-derivative) branch-and-bound exclusion** for the certified tier (Finding 5).
4. **The parity-sum (odd-number) completeness flag** at runtime and in the oracle (Finding 9).
5. **Closed-form solvers** for SIE/EPL + shear in one plane (as in lenstronomy) for the tier-4
   domain, or as a calibration set. Without a subhalo this is exact and cheap; with one, its roots
   are good Newton seeds.
6. **Caustic-based image counting.** Critical curves by marching squares once per model; the
   expected image count per source from caustic crossings gives a completeness target. It is hard
   to do with static shapes, so it is more useful offline, in the oracle.
7. **Compile-time structure** (scan, batching, profile vectorisation; Finding 7).
8. **An overflow and possible-miss flag** in the return value, with a fallback policy (Findings 1
   and 9).
