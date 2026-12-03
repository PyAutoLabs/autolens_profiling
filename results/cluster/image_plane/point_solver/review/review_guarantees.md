# Adversarial review: the mathematics of the guarantees in `plan.md`

Reviewer: Claude (Opus 5.5), 2026-11-28. Scope: the claims behind A5, D2, tier 1 (the oracle),
tier 2, termination, and the degree/parity check. Each finding is tagged FATAL / SERIOUS /
MINOR / SURVIVED. **[run]** means I checked it with code in this folder. **[arg]** means it
rests on argument only.

Scripts (all in this folder, each under 5 minutes):

- `a5_checks.py`: pure NumPy. SIS + shear lenses (± SIS members), the A5 rule on an
  equilateral hierarchy with no padding, and an independent root set found by batched Newton
  from a 0.01" lattice. Parts: `1` the constant, `2` the cored-profile pitfall, `3` kept sets
  for quad/cusp/fold/near-ring, `m` member beside an image, `4` 30 members away from the
  images, `5` how the peak kept set scales.
- `ellipticity_constant.py`: the curvature constant of PyAutoLens `Isothermal` against q.
- `oracle_counterexample.py`, `oracle_scan.py`: `_oracle.solve` run exactly as the sweep runs
  it, on the oracle's own calibration host plus one small `IsothermalSph` member.

---

## 1. A5: the constant (R²/2)·M for a vector map — SURVIVED, with the norm made precise **[run]**

Derivation. Let f = θ − α be C² on a triangle T with vertices v_i, and let L be the linear
interpolant. For x ∈ T with barycentric weights λ_i, Taylor's theorem with integral remainder
gives f(v_i) = f(x) + Df(x)(v_i − x) + ρ_i, with
|ρ_i| ≤ ½ M |v_i − x|². Since Σλ_i(v_i − x) = 0,

  |f(x) − Lf(x)| = |Σλ_i ρ_i| ≤ ½ M Σλ_i|v_i − x|² = ½ M (R² − |x − c|²) ≤ ½ M R²,

where c is the circumcentre. The bound needs only the vector triangle inequality, so there is
no √2 loss for a 2-vector map. **M must be sup over x ∈ T and unit u of |D²α(x)[u,u]|₂** (the
Euclidean norm of the second directional derivative). Polarisation shows this equals the
bilinear norm sup_{|u|=|v|=1}|D²α[u,v]|, so the same M also serves as the Lipschitz constant of
the Jacobian in D2. This agrees with the design note in `state.md`.

Checks:
- For the SIS, sup_u|D²(x/|x|)[u,u]|·r² = 2/√3 = 1.1547, reached at sin²ψ = 2/3 from the
  radial direction (analytic, and finite differences give 1.15470).
- **A trap.** Using the "obvious" tangential curvature b/r² as M under-bounds the true
  interpolation error. On random triangles near an SIS, max err / bound = **1.127 > 1**, so
  that tolerance can drop an image. With M = (2/√3) b/d² the ratio is 0.976 ≤ 1.
- Waldron's sharper constant (the smallest enclosing circle instead of the circumcircle) gains
  nothing on the equilateral lattice. Ignore it.

## 2. A5: "summed over profiles from each profile's distance to the triangle" — SERIOUS as written **[run]**

Summing is valid: interpolation is linear in the function, so e = Σ_p e_p and
|e| ≤ Σ_p sup_T|D²α_p| R²/2. **Evaluating each profile's bound at its distance to the triangle
is not valid** unless the per-profile function is the monotone envelope
g_p(d) = sup_{|x−c_p| ≥ d} ‖D²α_p(x)‖, not ‖D²α_p‖ at radius d. ‖D²α‖ is not monotone in r
for any cored profile:

- Cored isothermal, s = 0.05 (part 2): sup_u|D²α| is 6.0 at r = 0.001, 103 at r = 0.025 and
  49.5 at r = 0.1. It is zero at the centre by symmetry.
- A triangle of side 0.2 whose nearest point is 0.001" from the core has a true maximum
  interpolation error of **0.211"**. The "value at the nearest distance" tolerance is
  **0.040"**, so an image at the worst point is discarded. With the correct sup (≈108) the
  tolerance is 0.72".

Affected profiles: dPIE with r_core > 0 (the `simple` and viz main lenses), cored power laws,
Gaussians/MGE, and NFW-like profiles once a core or CSE approximation is used.

**Ellipticity** (`ellipticity_constant.py`, PyAutoLens `Isothermal`): max over position angle
of sup_u|D²α|·r²/b is 1.155 (q = 1), 1.35 (0.8), 1.64 (0.6), 2.17 (0.4) and **3.67 (0.2)**.
A "spherical-equivalent" bound is wrong by up to 3.2×. The angular sup has to be derived per
family as a function of q, measured from the profile centre (Euclidean distance with an
angular sup is fine; an elliptical radius is also fine if the derivation matches it).

**A tabulated radial sup-envelope is not a certificate.** A sup over table nodes is not a sup.
In model fitting the table would also need extra dimensions (q, r_core/b, r_cut/b, r_s), and
interpolating across them is unbounded. It is acceptable for tier 3 only. For tier 2 use
closed forms: for a spherical deflection a(r) r̂ the third-derivative tensor has components
T_rrr = a'' and T_rtt = a'/r − a/r², and the sup over u is an explicit function of these two.
Give each family a written proof and a unit test that compares it against finite differences
on random points.

**Fix:** define M_p(d) as a provably non-increasing envelope (the sup over r ≥ d, or over the
annulus [d, d + 2R]). Derive it analytically per family including q. Add a property test of the
form "max interpolation error / tolerance ≤ 1 on 10⁵ random triangles per family and
parameter draw".

## 3. A5: singular centres and cusps — SERIOUS (cost), with a fix **[run]**

The plan says "triangles holding a singular centre can never be discarded". That is sound but
unnecessary and expensive. The C² remainder is only one way to bound e. There is also a
zeroth-order bound that needs no derivatives. Because θ is linear it cancels exactly, so

  e(x) = −Σ_i λ_i (α(x) − α(v_i)),  |e_p(x)| ≤ osc_T(α_p) ≤ 2 sup|α_p|.

Per profile, |e_p| ≤ min(M_p R²/2, osc_T(α_p)), and the minimum is still valid after summing.
- **Zero-core dPIE / SIS** (bounded deflection, |α_p| ≤ b_p): osc ≤ 2b_p. A triangle holding
  the centre can be discarded once dist(β_s, f_lin(T)) exceeds 2b_p plus the other profiles'
  share.
- **NFW cusp:** α ~ r ln r is continuous, so osc_T ~ R ln(1/R) → 0. Such triangles can be
  discarded. D²α ~ 1/r, so the C² bound alone never lets them go.
- **Point mass:** α is unbounded, so the centre triangle must be kept. It needs a separate
  exclusion argument: images near a point mass m need |β − β_pm| ≳ m/d.
- A centre exactly on a vertex makes that trace NaN or inf. The keep rule must treat a
  non-finite trace as keep, and the oracle has the same hole (finding 9, MINOR).

Measured (part 4, 30 SIS members with b = 0.03 placed away from the images): kept triangles
per level are 85, 64, 55, 53 … ≈55 for every level under "always keep centres", against 39,
20, 12, 10 … ≈10 with the C⁰ min. That is ≈1.5 extra triangles per member per level for ever.
For Pandora's 188 zero-core members that means ≈300 extra kept triangles in every step, about
15× `MAX_CONTAINING_SIZE`. No image was lost under either rule.

## 4. A5: multi-plane — SERIOUS **[arg]**

The plan restricts tier 2 to one lens plane. That restriction is required, not a convenience.
`simple` (3 planes) and A2744 (8 planes) are one massive lens plane plus massless source
planes, so the plane-j deflection is the plane-1 deflection times a distance ratio ≤ 1, and A5
holds with M scaled by that ratio. For a genuinely multi-plane model,
f = θ − Σ_j α_j(θ_j(θ)) and

  D²(α_j∘θ_j)[u,u] = D²α_j[A_j u, A_j u] + Dα_j · D²θ_j[u,u].

That needs (a) bounds on ‖A_j‖ and ‖D²θ_j‖ over T, which involve first and second derivatives
of earlier planes and are unbounded near their singular centres, and (b) **the distance from
each plane-j centre to θ_j(T), the traced footprint, not to T itself**. Concrete failure: a
plane-2 perturber 1" from the image-plane triangle can sit inside θ_2(T) when plane 1 deflects
by about 1". The "per-profile distance to the triangle" rule then under-bounds M without limit.
**Fix:** state the one-plane condition in the tier-2 contract and check it at run time (assert
that all massive galaxies share one redshift). For multi-plane, bound θ_j(T) by a ball of
radius Lip(θ_j)·R recursively (a Taylor-model or interval enclosure), or fall back to tier 3
with a flag.

## 5. A5: the claim "every triangle holding an image passes" — SURVIVED within its assumptions **[run + arg]**

If x* ∈ T and f(x*) = β_s, then L(x*) ∈ f_lin(T) and |β_s − L(x*)| = |e(x*)| ≤ tol. In every
run of part 3 (generic quad, cusp at 10⁻², 10⁻⁴, 10⁻⁶, fold at 10⁻⁴, near-ring with γ down to
3×10⁻⁴, member beside an image, 30 members) A5 with exact SIS bounds and **no padding** lost
no root at any level. The strict rule without padding lost roots in every case (expected; the
library pads). The guarantee holds only under all of these assumptions, which the plan should
list in the contract:

1. the initial lattice covers every image. Only the user's box is covered, so either state the
   guarantee relative to the box or compute a provable box with |θ| ≤ |β_s| + Σ_p sup|α_p|,
   finite for bounded deflections with |γ_ext| + κ_ext < 1;
2. M is a valid envelope for the *implemented* deflection. Quadrature, CSE or MGE
   approximations need +2·sup|α̂ − α| added to the tolerance; analytic NFW and dPIE are fine;
3. one massive lens plane (finding 4);
4. floating-point error is included. In fp64 the margin is huge (τ ≈ 10⁻⁷" at the last level
   against ~10⁻¹⁴" round-off). **In fp32 / the JAX `mp` path** the trace at |θ| ≈ 44" (Pandora)
   is only good to 44 × 6×10⁻⁸ ≈ 2.6×10⁻⁶", larger than τ at a 0.001" final edge, so the
   tolerance needs an explicit round-off term. That makes tier 2 an fp64-only contract.

## 6. Termination and kept-set size — SERIOUS (no uniform bound; incompatible with static shapes) **[run + arg]**

A kept triangle has dist(β_s, f_lin(T)) ≤ τ, so some y ∈ T has |f(y) − β_s| ≤ 2τ ≈ M R². The
kept set therefore lies in the sublevel set {|f − β_s| ≤ M R²}. Near a simple root with
smallest singular value σ that set has radius ≈ M R²/σ, so once R ≲ σ/M each root holds O(1)
triangles and the procedure terminates with O(N_roots + N_kept centres) triangles per level.
**The bound is not uniform over models:**

| configuration | measured peak kept triangles/level (A5, part 5) | scaling |
|---|---|---|
| generic quad | 38 (level 0), then ≈10 | O(1) |
| fold, 10⁻⁴ inside | 36, then ≈10 | O(1) (the sublevel set along the normal is √(ε/κ) ~ R) |
| cusp, δ inside = 10⁻², 10⁻⁴, 10⁻⁶ | 30, 52, **159** | ≈ δ^(−1/4…−1/3) (theory δ^(−1/3): cusp sublevel set ~ ε^(1/3)) |
| near-ring γ = 0.03 … 3×10⁻⁴ (β ∝ γ) | 42, 66, 125, 197, **328** | ≈ γ^(−1/2) (the whole ring is kept until M R² < caustic size s; count ≈ π√(θ_E/s)) |
| exact ring (γ = 0, β = 0) | strict rule alone: 10 689 at level 11, doubling per level | ∝ 1/h (a continuum of roots) |

Near a singular centre with M ~ b/d², the count stays O(1) once h < b (the member case
measured 17 to 26 per level). For a fixed model the procedure terminates, but the peak is
unbounded as γ → 0 or as the source nears a cusp, and both are routine in galaxy-scale fits
(round quads, and cusp sources during sampling). Even the generic quad needs 38 > 20 = the JAX
`MAX_CONTAINING_SIZE` at level 0.

**Count and position when two images are closer than the final edge:** not guaranteed. A5
returns about 10 kept triangles per image at the last level, so finishing *requires* grouping.
Distance grouping (D0/D1) cannot tell "one image covered by several triangles" from "two images
inside the grouping radius". A real case from the oracle run: a b = 0.003" member gives images
with μ = −1.43 and −1.60 that are **0.0066" apart**. They sit inside the plan's 0.01" match
radius and above the 0.001" precision. Newton from both centroids can converge to the same root.

**Fix:** (a) make the tier-2 contract "never loses an image *or reports overflow*". With static
shapes, the cap must be a detected overflow (fall back or flag), never a silent truncation.
(b) Size the cap from measured peaks (hundreds, not 20) or adapt the start level. (c) Count
only through certified boxes (finding 7). (d) Score with one-to-one matching (Hungarian, tol)
plus an explicit "merged pair" metric. The plan's "returned within 0.01"" lets one candidate
cover two roots 0.0066" apart.

## 7. D2 (Kantorovich / Krawczyk) — SERIOUS as specified (it certifies existence, not completeness) **[arg]**

What it needs: an interval enclosure of the Jacobian J over a box X. The mean-value form
J(X) ⊂ J(x̃) + M·w·[−1, 1] uses the same M as A5 (the bilinear norm, finding 1), plus an
enclosure of the residual at x̃ that includes round-off. Krawczyk succeeds when ‖I − Y J(X)‖ < 1
with Y ≈ J(x̃)⁻¹, roughly M w/σ_min < 1. Kantorovich succeeds when ‖J⁻¹‖·M·‖J⁻¹r‖ ≤ ½.

When it fails:
- **Near critical curves:** a fold pair at separation s has σ_min ~ κs, so the certifying box
  must have w ≲ σ_min/M ~ s. A box holding both images contains a singular J and never
  certifies. On the caustic (s = 0, a double root) nothing certifies at any w.
- **Near singular centres:** J is undefined at the centre, so X must exclude it. For a root at
  distance d from an SIS, M ≈ 1.15 b/(d − w)², which gives w ≲ σ d²/b. That is fine for the
  usual d ~ b, and shrinks fast for demagnified images close to the centre.
- **Plain Newton (D1) is not a substitute:** the oracle's own docstring notes that near a cusp a
  residual of 10⁻¹⁰ does not localise the root (σ_min ~ 7×10⁻⁹).

**Logical gap:** D2 proves "exactly one root in this box". It says nothing about roots outside
the certified boxes. Tier 2's completeness rests entirely on A5 exclusion. "A5 + D1 + D2"
therefore leaves a hole: final kept triangles that are neither inside a certified box nor
proven empty. **Fix:** the tier-2 finish must classify every final kept triangle as
(a) inside a box with a certified unique root (boxes disjoint, one root counted per box);
(b) proven empty (Krawczyk K(X) ∩ X = ∅, or 0 ∉ the interval enclosure of r; this also
replaces the residual filter for zero-core centres); or (c) unresolved. For (c), subdivide
locally down to a floor w_min. If still unresolved, return the cluster flagged with its local
Brouwer degree (finding 10) and never silently merge or drop it. In model fitting (c) has
measure zero, but the output must carry the flag.

## 8. The oracle as tier-1 truth — SERIOUS (no silent miss found, but it is not a certificate and the benchmark drops the hard cases) **[run]**

I did not find a silent miss with |μ| > 0.1:
- One SIS member (b_m = 0.03, 0.01 or 0.003) beside a minimum image of the calibration
  host: the oracle at h = 0.1 and 0.2 found all four member-split images (μ ≈ +7.7, +7.8,
  −1.43, −1.60), including the pair 0.0066" apart. The parity sum was −1, as finding 10
  predicts.
- `oracle_scan.py`, random b_m in [0.002, 0.05]" and random offsets beside every host image:
  **h = 0.2: 51 OK, 9 UNSTABLE, 0 silent (60 runs). h = 0.4: 35 OK, 5 UNSTABLE, 0 silent (40
  runs).** Every unstable case is a member beside a saddle image where the h pass missed one of
  the two member images (|μ| between 0.15 and 0.95) and the h/2 pass found it.

The sign-change cells catch the deflection jump at a zero-core centre, and the
failed-minimum and close-pair refinements recover the rest. That is good engineering. The
logical problems:

1. **The h vs h/2 check is not a certificate.** The two lattices are nested (the h/2 lattice
   contains the h lattice and shares its box alignment), so their seeds are strongly
   correlated. A root whose Newton basin (with the step capped at 4h) holds no seed at either
   resolution is invisible to both runs, and the check passes. No step of the procedure bounds
   where roots can be. The 9/60 unstable cases are exactly cases where h failed and only luck
   at h/2 rescued it. **[arg]**
2. **Unstable draws are excluded** (`robust_settings_sweep.py`: "A draw whose oracle is not
   stable is excluded from every row"). In the member scan that is **15% of draws at the
   sweep's A2744 h = 0.2"**, all of them small-member configurations, which is exactly the
   solver's failure mode. Excluding them biases the benchmark towards easy draws. **[run]**
3. A root found only in the h/2 pass is marked `accepted = False`, so even a kept unstable
   source has an incomplete truth set (`truth.py` keeps these flagged). **[run, code reading]**
4. `refine_capped` and `local_minima_truncated` do not enter `stable`/`accepted`. They are
   false on all 504 records I found, so this is MINOR today, but a capped run would silently
   lose roots.

**Could tier 2 be more reliable than tier 1? Yes.** Tier 2 (A5 exclusion plus Krawczyk boxes)
produces a proof under explicit assumptions. The oracle is a well-tuned heuristic. **Fix:**
make tier 1 the tier-2 algorithm run without caps, from a fine start lattice, in fp64, with a
round-off term (interval or ball arithmetic in the deflections if affordable). Demote the
current oracle to an *independent cross-check* whose disagreements are investigated. Never
exclude unstable draws: re-solve them at h/4 and h/8 or by local refinement until stable, and
report any that stay unstable. Change the scoring so that a tier-2 candidate missing from the
oracle but D2-certified counts as an oracle miss, not as "spurious". As written, the harness
would penalise the more reliable method.

## 9. Oracle: minor holes — MINOR **[arg, code reading]**

- A NaN trace (a centre exactly on a lattice vertex) makes `min`/`max` comparisons false, which
  disables the sign-change seeds and the local-minimum tests in the four adjacent cells.
  `_newton` also drops seeds with non-finite det. This is unlikely with catalogue centres, but
  it is a deterministic blind spot.
- Acceptance requires a Newton correction below 5×10⁻⁸". A root with σ_min ≲ 10⁻⁶ (|μ| ≳ 10⁶,
  within ~10⁻¹² of a caustic) fails it and is dropped. This is irrelevant in practice, but it
  means the oracle is not "complete" even in principle.
- The default threshold 0.1 is applied to the oracle's FD magnification. Roots within 10% of
  the threshold are excluded from both sides, which is sensible.

## 10. Degree / parity as an independent completeness check — SURVIVED as a cheap alarm; FAILS as a completeness proof **[run + arg]**

Statement (Brouwer degree). For a closed region D with no root of r = f − β_s on ∂D and f
continuous on D apart from isolated singular points c_k, the winding number of r around ∂D
equals Σ parity(roots in D) + Σ_k ind_k. Here ind_k is the winding of r on a small circle
around c_k:
- cored / continuous profiles (including the NFW cusp): ind = 0;
- **zero-core dPIE / SIS:** the small circle maps to the curve f_rest(c_k) − α_k-jump (a circle
  of radius b_k for a sphere), so ind_k = 1 if β_s lies inside it and 0 otherwise.
  **ind_k depends on β_s**;
- point mass: the map acts like an inversion and reverses orientation, so ind = −1.

For a box large enough that |α| < |θ − β_s| on ∂D, the winding is 1, so **Σ parity =
1 − Σ_k ind_k**. Checked: host-only calibration quad gives Σ = 0 (host SIS ind 1); with one
SIS member beside an image the oracle gives Σ = −1 = 1 − 2 **[run]**. So "sum of parities = 1"
is false for every model in the test sets (all have zero-core or singular members).

Where it breaks as a check:
1. **It cannot detect the loss of an opposite-parity pair.** Fold pairs and member-split pairs
   (+, +, −, − in the run above) are exactly the losses that matter, and dropping one + and one
   − leaves Σ unchanged.
2. **It must count every root, before the magnification filter**, including demagnified central
   images near cores (|μ| ~ 10⁻³). A solver that does not search for them raises false alarms.
3. Each zero-core member needs its own ind_k (188 for Pandora): a cheap analytic check
   (is β_s inside member k's cut curve?), but a per-member computation.
4. A finite field needs a certified winding number on ∂D. The traced boundary must be sampled
   finely enough, with segment exclusions dist(β_s, f(segment)) > tol, which uses A5-type
   bounds again, and an image on or near ∂D breaks it.
5. Degenerate roots (source on a caustic) have an ambiguous index.

**Use it** as a run-time alarm in tiers 3 and 4: it catches an odd number of missed images,
which covers the reported Simple and Pandora misses (a single image lost beside a member).
Compute it pre-filter with the ind_k correction. Do not cite it as evidence of completeness.

## 11. Tier 2 "never loses an image AND faster than the oracle" — achievable, under stated conditions **[arg + run]**

Achievable when all of these hold:
(i) one massive lens plane, or a recursive footprint enclosure;
(ii) a written, monotone per-family bound M_p(d) (with q) and an osc bound, valid for the
implemented deflection;
(iii) a provable bounding box, or a guarantee stated relative to the box;
(iv) fp64 with a round-off term in the tolerance;
(v) dynamic shapes, or a static cap whose overflow is detected and reported;
(vi) the output contract allows "unresolved cluster with degree" for non-simple roots (a
source on a caustic).

Cost is O(lattice) at step 0 plus O(N_roots + N_centres) × (≈10 to 20) triangles per level,
with peaks ∝ γ^(−1/2) near rings and ≈ δ^(−1/3) near cusps. The oracle uses
(2L/h)² × (1 + 4) evaluations, about 3×10⁶ per source for A2744 (±80", h = 0.2"). Tier 2 should
win by one to two orders of magnitude in evaluations. It cannot satisfy both the guarantee and
`MAX_CONTAINING_SIZE` = 20, and the "uniform over all models with a fixed static shape" version
is impossible (the near-ring and exact-ring rows).

## 12. Smaller points — MINOR

- External shear and mass sheets: D²α = 0, so they contribute nothing to M. **SURVIVED.**
- A source-plane-dependent scale (Dls/Ds) multiplies M per source plane. Easy, but it must be
  coded.
- A1 (f × the longest traced edge) is not a curvature bound: near a member the traced triangle
  can be tiny while the error is about b_m. That is consistent with the Pandora image needing
  f ≈ 0.43. No guarantee should be attributed to A1.

---

## Recommended changes to the plan (in priority order)

1. A5: define M_p(d) as a monotone sup-envelope over r ≥ d, derived analytically per family
   including ellipticity. Use M = sup_u|D²α[u,u]|₂ (the SIS constant is 2/√3, not 1). Replace
   "never discard singular centres" with the per-profile min(M_p R²/2, osc_T α_p). Add a
   per-family randomised property test.
2. Tier-2 contract: one massive plane (asserted), fp64 plus a round-off term, a box that is
   provable or stated, "never loses *or reports overflow/unresolved*". No silent static cap.
3. Finish: classify every final kept triangle as certified-unique, certified-empty or
   unresolved (local subdivision, then flag with the local degree). Remove the reliance on
   distance grouping.
4. Tier 1: promote the uncapped tier-2 algorithm in fp64 as truth, with the oracle as an
   independent cross-check. Never exclude unstable draws (refine them). Score certified roots
   the oracle missed as oracle misses. Use one-to-one matching and a merged-pair metric.
5. Add the pre-filter degree check, Σ parity = 1 − Σ ind_k, as a cheap alarm in tiers 3 and 4.
6. Record that the kept set has no uniform bound (γ^(−1/2), δ^(−1/3)). Size any JAX cap from
   measured peaks.
