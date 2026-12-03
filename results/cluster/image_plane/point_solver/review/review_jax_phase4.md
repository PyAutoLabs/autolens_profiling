# Adversarial review: the JAX certified solver at phase 4 (`K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p4`)

Reviewer: Claude Opus 5.5, 2026-11-30. Independent of the workers who built phases 1-4. Read: `AGENTS.md`,
`wiki/project/state.md`, `plan.md` ("Review outcome"), both earlier reviews (skimmed), the named sections of
`results/cluster/image_plane/point_solver/certified_jax_summary.md`, `solver_certified_jax.py`, `bounds.py`, the three property tests, and the scoring
path (`run_certified_jax.py`, `run_wild.py`, `run_phase4.py`, `score_generic.py`, `truth.py`). Scripts and logs of
every experiment below: `archive/2026/12/point_solver_robust/review/scripts/phase4/`. All runs on PyAutoGalaxy as checked out today, backend B, fp64, CPU.

## Verdict

**The contract as stated is not supported.** "For one massive lens plane, fp64, six profile families, the solver
returns every image with |mu| > 0.1 inside the field, or raises a flag" is false in two ways, each shown with a
counterexample of silent loss (no flag, image lost):

1. **The step-0 lattice does not cover the field box.** About 1 % of the box (a band up to 0.09" deep on a galaxy
   field and up to 0.94" deep on a 100" cluster field, along the two edges at y = +-size/2) lies in no lattice
   triangle. Every image planted there was lost without a flag (24 of 24). The scoring calls these images "in the
   field". The NumPy reference uses the same lattice, and no test set has an oracle image near those two edges
   (`field_edge` only moves the x = -12" edge), so every piece of evidence is blind to it.
2. **There is no parameter-domain check.** A dPIE with ra > rs (a valid, positive-mass profile that the library
   evaluates without complaint) makes the JAX cored-dPIE bound negative. 61 of 61 images near such a member were
   lost without a flag. NumPy `bounds.py` refuses this profile; the JAX port dropped the refusal. The wild cluster
   generator explicitly redraws until ra < rs, so the test sets never exercise it. Negative amplitudes (b, b0,
   kappa_s) are equally unguarded.

Both are cheap to fix (pad the lattice by one row and column, or clip the contract's field to the lattice union;
refuse or flag out-of-domain parameters at run time, and use |K| in the cored-dPIE bound), and both must be fixed
before this becomes a library default.

**The mathematics I was asked to attack held.** I checked every step of the proven-faint bound and found no error;
the member-centre test, the hierarchical SIE margin and the ball test also check out on paper. Adversarial numerical
tests outside the property-test generators (two zero-core centres closer than a cell, tiny cored members in the
cell, a subhalo on the host's critical curve, q down to 0.05, shear 0.6, distance ratio 0.05 to 3, rs smaller than
the cell, NFW centre beside the member, a tiny nearest member with a heavy one beyond it) found **no faint cell
holding a point with |mu| >= mu_min** (200,664 faint classifications over mu_min 0.1-3; tightest point 1.0025 x
threshold) and **no excluded cell holding a root** (162,000 planted-root
cells; 16,200 excluded control cells searched densely: 0 roots). What remains **unproven** is the same in all three
certificates: the radial and angular envelopes are sampled maxima times a 1-2 % factor, not interval bounds; the
autodiff Jacobian is assumed exact to 1e-8 (faint) or exactly (ball test); and the inequalities are evaluated in
round-to-nearest without directed rounding. I found nothing that makes these bite.

**The evidence is weaker than its headline.** The wild-draw "0 silent losses on 1,076 problems" is a check on 981
unflagged problems (29 % of the 3,331 unflagged wild problems), against a reference that shares the lattice, the
NFW and zero-core dPIE tables, the envelope construction and the cut-test derivation. 16 fresh-set problems whose
flag the faint class cleared were never compared with anything. The oracle-free check I recommend (plant theta
uniformly in the field box, set beta = beta(theta)) found finding 1 in minutes; run at scale it is the cheapest
independent test of the whole contract: 10,045 planted images with |mu| > 0.1 on the galaxy prior and the fresh
cluster and Pandora models, 163 silent losses, every one of them in the lattice gap of finding 1, 0 inside the
lattice.

## Findings, by severity

### PROVEN WRONG (counterexample)

#### 1. Images inside the field box but outside the step-0 lattice are lost silently

**Claim.** "Returns every image with |mu| > 0.1 inside the field." The scoring defines inside as
`max|pos - origin| <= size/2` (`run_certified_jax.outside_field`, `run_phase4._cmp_rows`).

**Why it is wrong.** `lattice()` takes the library's step-0 container (`PointSolver._initial_triangles`). Its
vertex rows run along x with spacing s/2 in y, so its top and bottom boundary is a zig-zag: triangles reach y =
+-size/2 only at their apexes. Nothing is searched outside the union of these triangles; there is no field mask and
no flag for it.

**Evidence.** `lattice_coverage.py`, `lattice_gap_where.py`: on every field in the truth files the lattice leaves
0.7-1.0 % of the box uncovered (142-205 of 20,000 uniform points; about half of all boundary points); the
uncovered band is at |y| > size/2 - 0.09" (galaxy, 7" field, side 0.4") and |y| > size/2 - 0.94" (100" field,
side 2"). Triangles are equilateral to 1e-14 (so the R = s/sqrt3 assumption of `eps_parts` holds).
`field_edge_gap.py`: SIE + shear on the 7" field and a cored-dPIE cluster host on the 100" field; theta planted at
12 uncovered points each (depth 0.001-0.5" from the edge, mu 1.3-2.0), beta = beta(theta): **24 of 24 lost, 0
flagged** (overflow False, n_unresolved 0, no image returned near theta).
Why nobody saw it: NumPy Certified (`solver_certified._initial`) uses the same container, so the wild comparison
cannot see it; the oracle sets have no image within 1" of a y edge (`field_edge` is 40 problems on the x = -12"
edge only; checked from `results/cluster/image_plane/point_solver/truth/field_edge.json`).

**Smallest fix.** Build the step-0 lattice over the box padded by one triangle height on every side (or offset rows
so the box is covered), and assert coverage at construction (sample the box edges). Alternatively state the
contract on the lattice union, which is not what any user means by "field". Exposure on random draws (`planted_uniform.py`): 158 of 9,597 uniformly planted images (1.6 %) on the wild_galaxy
prior's 12" field and 5 of 320 on the fresh 13-profile cluster models were lost this way, all silently. Images are
not uniform over the box in practice, so the rate on real configurations is lower, but it is not zero and it is not
flagged. Test: `planted_uniform.py`-style planted images uniform over the box, including 1,000 placed in the outer 1" band of each edge, 0 silent.

#### 2. No parameter-domain check: a dPIE with ra > rs (and any negative amplitude) gives a negative bound

**Claim.** Valid for the six families "for parameters that change every call" (module docstring).

**Why it is wrong.** `Bounds.eps_parts` bounds a cored dPIE by `K (e_PIE(ra) + e_PIE(rs))` with
`K = b0 rs / (rs - ra)`. For ra > rs, K < 0 and the bound is negative, while the deflection (library and backend
B agree to 6e-17") is a normal positive-mass profile pointing outwards. A negative term lowers eps_T for every
triangle near the member, so triangles holding images are discarded. `structure_of` only refuses unknown classes
and NFW inner slope != 1; nothing checks ra < rs, b0 > 0, b > 0, kappa_s > 0, rs > 0, and under `jit` the
parameters are traced, so a Python check would not even run. NumPy `bounds.bound_for_profile` refuses
`not (0 <= ra < rs and b0 > 0)`; the port lost that. The SIS, SIE, zero-core dPIE and NFW bounds are likewise
linear in their amplitude, so a negative b, b0 or kappa_s also gives a negative eps (not run; same algebra).
`cases_wild.wild_cluster` "redraws until positive and ra < rs", so no test set reaches this domain, but a fit with
independent priors on ra and rs does (that generator needed the redraw).

**Evidence.** `param_domain.py`: cored-dPIE host + shear + one member dPIE (centre (14, 9)", b0 1). Member eps on a
0.1" cell 1" away: **-2.0e-3** (ra 0.6, rs 0.3) against +4.0e-3 for the swapped control. 24 sources with images
around the member, truth by dense Newton: ra > rs **lost 61 of 61 images |mu| > 0.1, all 61 silent**; control lost
0 of 62.

**Smallest fix.** In `eps_parts`, `M_ball` and `_dpie_A_max` use |K| (the bound is valid for either order:
|alpha| = |K| |PIE(ra) - PIE(rs)|), or canonicalise (ra, rs) = (min, max) with the matching K. Add a traced
domain predicate (all amplitudes > 0, 0 <= ra, ra != rs, rs > 0, q in (0, 1]) and OR it into a `refused` output
flag inside `_solve_impl`, never a Python-side check. Test: the property tests with amplitudes and (ra, rs) drawn
across the whole real line, asserting "flag or eps >= true error".

### UNPROVEN (gap in an argument; no counterexample found)

#### 3. The proven-faint bound: derivation correct, numerics held, three assumptions unproven

**Claim** (Phase 3 §3, `faint_cells`). Every point of a faint cell has |mu| < mu_min in the exact model.

**What I checked on paper, step by step.**
- (i) D alpha_p. SIS: D alpha = (b/r) t t^T, so lam = b/|x - c| >= b/D. SIE: alpha_p is homogeneous of degree 0
  about c, so D alpha_p (x - c) = 0; with D alpha_p symmetric (a Hessian), D alpha_p = tr(D alpha_p) t t^T and
  tr = 2 kappa = 2 b q / ((1 + q) psi) with psi = sqrt(q^2 x'^2 + y'^2) <= |x - c| for q <= 1 (q comes from
  `axis_ratio_and_angle_from`, so q <= 1 always). Zero-core dPIE: a(r) = b0 (1 - r/(S + rs)), a/r decreasing,
  a'(r) = -b0 rs / (S (S + rs)), |a'| decreasing; all three statements correct. The SIE normalisation is also
  confirmed numerically: no faint SIE cell held a violating point (below).
- (ii) For 2 x 2 matrices det(B - s t t^T) = det B - s t^T adj(B) t, and t^T adj(B) t = n^T B n for t = n rotated
  by 90 degrees (expanded by hand; holds without symmetry). So det A = det B - r lam n^T B n and
  |det A| >= r lam |n^T B n| - |det B| with lam > 0. Correct.
- (iii) ||B(x) - B0|| <= r M_rest rho + r |mu_p| + symmetrisation + autodiff error. M_up is sup_u |D^2 alpha[u,u]|;
  for a symmetric bilinear map into R^2 this equals sup_{u,v} |D^2 alpha[u,v]| (apply the scalar polarisation
  identity to <w, D^2 alpha[.,.]> for each unit w), so it is the spectral-norm Lipschitz constant of D alpha along
  any segment in the disc, as used. The disc excludes p only (`excl`); any other zero-core, NFW or tabulated
  singular range inside the disc makes M_rest infinite (`M_ball`: d < 1e-6 b, x < X_LO, x < nfw x_sing), so a second
  singular centre in or near the cell can never be classified faint. Cored profiles enter with their finite closed-
  form or tabulated M. Correct.
- (iv) n^T B0 n = a + h cos 2(theta - phi) has |d/dtheta| <= 2h, the angle between n(x) and n0 over the disc is at
  most arcsin(rho/|g - c|), and w = pi/2 when the disc reaches c covers every direction (the form has period pi).
  The definite-B0 alternative min|eig| is also valid. |det(B0 + E)| <= |det B0| + (sigma1 + sigma2) ||E|| +
  ||E||^2 <= |det B0| + 2 ||B0|| delta + delta^2. Correct.
- Use in the solver: the class only removes a cell from the unresolved count; it never drops a returned image.
  Applied only to cells in the Newton slots (`faint & valid`). Correct.

**Unproven.** (a) `1e-8` is an assumed bound on |autodiff Jacobian - exact Jacobian| at g; plausible (the
backend-B kernels are cancellation-free) but not derived, and the margin of the worst point is 0.6 % in the
property test, 0.25 % in mine (below), so a relative error well above 1e-8 would be needed to matter. (b) M_rest
uses the radial tables' sampled sup times exp(2 max adjacent log ratio) and the SIE q-table's
max-of-two-nodes times exp(log ratio) times 1.01: an envelope, not a proof of the sup between nodes. (c) No
directed rounding in `Dlo`.

**Evidence of the attack.** `faint_attack.py` (log `faint_attack.log`): 23 configurations x 2 cell-size regimes x
3,000 cells, mu_min 0.1, 0.3, 1, 3; each faint cell checked at 496 barycentric points, the vertices, 64 random
points and 480 points from 1e-9" to 2 rho around a contained centre. Result (points exactly on a zero-core centre excluded, see next paragraph): faint cells 40,092 / 47,876 / 54,095 /
58,601 at mu_min 0.1 / 0.3 / 1 / 3, **0 violations**; smallest |det A| / (1/mu_min) 1.0132 / **1.0025** / 1.0152 /
1.039 (the 1.0025 is an SIE with q = 0.999995, the series branch, plus shear: the bound is tighter than the 0.6 %
the property test reports, but held). No faint class at all where it must not exist: two zero-core centres within a
cell, rs below the cell size.
A first run (`faint_attack_with_centre_points.log`) counted 2,324-2,494 "violations"; every one was a vertex lying
exactly on an SIS/SIE centre, where the implemented deflection is 0 with zero gradient and |det A| equals the rest's
determinant (e.g. 0.99 for shear 0.1). That point is not in the exact lens map (the claim excludes it), so they are
not violations; they do show that x = c is a root of the IMPLEMENTED map when beta = c - r alpha_rest(c), with
|mu| ~ 1 (a measure-zero spurious-image case; see finding 9).

**Smallest test that would settle (a)-(c).** Evaluate the faint inequality with interval arithmetic (or
`numpy.nextafter` outward rounding) on the 36 M property-test points' cells, and recompute the q-table and radial
tables' maxima between nodes by a bisection on the derivative (one-off, offline).

#### 4. The member-centre (cut) test: sound on paper and under attack; one subtle dependence

**Checked on paper.** A root x in the cell needs beta = f_rest(x) - r alpha_p(x). F_i = T_i + r alpha_p(v_i) cancels
the implemented alpha_p up to round-off (SIE: the same expression; zero-core dPIE: an algebraically equal form,
differing by a few eps |alpha_p|), which the `rnd` term (4 eps (|V| + |T| + r |alpha|)) covers; f_rest is within eps_rest of the triangle F because eps_q is a valid interpolation bound for every q != p
(including C0 = 2A for a second singular profile in the cell, so "only the nearest zero-core profile is tested" does
not open a hole: another singular profile in the cell is absorbed into eps_rest, it just makes exclusion rarer).
Radial intervals: SIS b(1 +- 1e-12); zero-core dPIE [a(D), a(d)] with a decreasing; SIE pre-test
[a_min - err, a_max + err] contains every curve modulus, so it implies the 720-sample test. Directional test: the
sampling error is C_L pi/720 with C_L >= ||D alpha|| b on the circle (the sampled quantity is alpha_p(c + b e(phi))
and |d/dphi| <= ||D alpha|| b <= C_L). Block margin: centre sample 15 of 30, so every sample is within 15 x 2 pi/720
= pi/24 = `half_w`; h is r C_L-Lipschitz; correct. A vertex on c_p: alpha_p(c_p) = 0 in both places, F = f_rest(c_p)
exactly. Correct.

**Evidence.** `cut_attack.py` (log `cut_attack.log`): 27 configurations (two zero-core centres 0.001-0.03" apart,
SIS + dPIE0, SIE + SIS, two SIEs 0.01" apart, SIE p with q 0.05/0.1/0.2 and 0.999995 (series branch), shear 0.3/0.6,
ratio 0.05/0.3/1.7/3, rs 0.001-0.01 smaller than cells, tiny nearest SIS with a heavy member 0.003-0.03" beyond)
x cell sides 1e-3-0.05" and 0.05-2" (level-0 sizes): **162,000 planted-root cells, 0 excluded.** Controls with beta
moved 0.05-1": 409-2,995 of 3,000 cells excluded per configuration (the test is active), and a dense search (231
points + Newton from the best 6) in up to 300 excluded cells per configuration: **0 roots in 16,200**.

**Unproven.** C_L and C_A come from the same sampled q-table (as in finding 3b). The radial dPIE interval uses
`a_of` evaluated in fp64 with a 1e-9 relative pad, not an error bound.

### UNTESTED or weakly evidenced

#### 5. The wild-draw evidence covers 29 % of the problems where a silent loss is possible, against a correlated reference

**Claim.** "0 lost, 0 silent, 0 extra" on six wild sets, 1,076 problems, 2,748 images.

**What it is worth.** A silent loss can only occur in an unflagged problem. `faint_coverage.py`: compared unflagged
problems per set 211 / 150 / 170 / 150 / 150 / 150 = **981 of 3,331 unflagged** wild problems (2,438 NumPy roots).
On the fresh sets the class that most needs an independent check was barely checked: **17 wild_galaxy_p4 and 8
wild_pandora_p4 problems were un-flagged only by the faint class; 5 and 4 of them were compared** (all of them were
on the existing sets, because the phase-2 sample took every flagged problem; the fresh sample did not).
The reference shares with the JAX solver: the step-0 lattice (finding 1 is invisible to it), the NFW and zero-core
dPIE radial tables and the `RadialTable` envelope/safety construction (`bounds.py` is imported by both), the
single-plane distance-ratio model, the cut-test derivation, the ball-test derivation, and the backend deflection
formulas up to round-off. It does NOT share: the faint class (NumPy has none: a genuine independent check of it), the
JAX SIE q-table (NumPy uses finite differences per profile), the closed-form cored-dPIE bound, the static-slot
mechanics. So the comparison is good evidence about static-shape bugs and the faint class, and close to no evidence
about anything in the shared list. It also matches at 1e-3" without one-to-one assignment (`run_phase4._cmp_rows`,
`run_wild`): two NumPy roots closer than 1e-3" are both "found" by one JAX image.

**Cheapest independent check (recommended; script provided).** Planted images, no oracle: per wild model draw
theta uniformly in the field box (plus a few per model near profile centres and on the critical curve), set
beta = beta(theta); theta is an exact root, so "theta returned or flagged" is a complete per-image test of the
contract that shares nothing but the deflection code. `planted_uniform.py` does this for the galaxy prior and the
fresh cluster and Pandora models (log `planted_uniform.log`): galaxy prior 300 models x 32, 9,597 images with
|mu| > 0.1, **158 lost, all 158 silent, all in the lattice gap**; wild_cluster_p4 10 models, 320 images, **5 silent,
all in the gap**; wild_pandora_p4 4 models, 128 images, 0 lost. Inside the lattice: 0 silent in 9,882 (95 % upper
bound 3.0e-4 per uniformly placed image). Runtime about 2 minutes. At about 10k planted images (minutes per set on CPU) it bounds the
silent miss rate below 3e-4 per uniformly placed image. Complement it with the lattice oracle (`_oracle.solve`) on a
seeded 300-problem subsample of the unflagged fresh problems, matched one-to-one at 0.01", for images the planting
does not produce (the other images of the same source). Also run NumPy on the 16 uncompared faint-unflagged fresh
problems.

#### 6. The 4,026 vs 4,041 discrepancy: traced. The JAX tables over-count in-field images by 15

`count_infield.py` (result files only): over the 13 unseen sets the accepted problems hold 4,049 oracle roots with
|mu| > 0.1, of which 23 are outside the field box (all in `field_edge`: 20; `galaxy_subhalo_fresh`: 3). NumPy
validation counted 4,049 - 23 = **4,026** in field. The JAX figure is 4,049 - 8 = **4,041**: "roots minus roots
LOST outside the field", so the 15 outside-field roots the JAX solver happened to find are counted as in-field. Same
error in the 18-set headline: 4,746 includes 23 outside-field roots (in field: 4,723). No loss is hidden by it, but
the denominators in `state.md`, the Pulse draft and the phase-4 tables should be 4,026 / 4,723.

#### 7. Static-shape mechanics: checked and held, with two notes

Every place a cell, candidate or root can be dropped, and what happens:
- level-0 and per-level compaction to K (`select_top`): `n_pass > K` sets `overflow`; padding slots carry
  `valid = False` and their children `tile(valid, 4)`; ties and NaN: score is -1 for non-finite triangles or eps, and
  dist/eps cannot be NaN for finite eps > 0 (eps >= delta_fp > 0) EXCEPT with a negative eps (finding 2).
- cut test compactions: more than C_r = 256 kept cells or more than C = 64 SIE candidates sets `cut_overflow`
  (folded into `overflow`); untested cells stay kept (sound). Scatter-back uses distinct `top_k` indices masked by
  validity. Correct.
- Newton slots: more than 32 cells needing Newton sets `newton_overflow`. Correct.
- finish: a cell is resolved only if the ball test passes; "ball_ok but Newton point more than 2 sides away" leaves a
  cell that provably holds no root (its ball holds exactly one root, which is outside the cell), correct. De-dup at
  1e-6" is safe whenever the surviving slot is ball-certified (the other Newton point lies in its ball, so they are
  the same root); when neither is, both cells are unresolved and flagged unless faint, and a faint cell holds no
  bright root. Correct.
- magnification cut: by design. Field mask: none; the lattice is the effective field (finding 1).
- `vmap`: every flag is per source; the caller must OR them across sources of a likelihood. A library wrapper must
  do that and must report which source flagged.
- NaN: `fin` and `isfinite` guards keep or flag; a dPIE with ra == rs gives NaN deflections, every triangle is kept,
  and the result is overflow (flagged; not run).
Notes: (a) the ball test's Krawczyk inequality uses A = (autodiff J)^-1 and treats ||I - A J_exact(x)|| as 0; it is
~1e-15 ||A|| ||J||, irrelevant unless ||A|| > 1e12, but it is an unstated assumption. (b) With backend A (the library
tracer) `use_cut` and the faint class are silently switched off (`self.backend == "B"` checks): the validated
configuration exists only on the project's own stacked kernels.

#### 8. Scoring: no loss can be scored as found on the grid; minor looseness on the wild sets

Grid scoring (`score_generic`): Hungarian one-to-one at 0.01", oracle roots filtered by the oracle's |mu| (so a root
whose computed |mu| straddles 0.1 counts against the solver, the safe direction), outside-field decided on the
truth position. Nothing filters problems before scoring except refusals (counted). Loopholes: an oracle root marked
`accepted = False` is not a target (the oracle did this once for a real image); and the wild comparisons are not
one-to-one (finding 5).

### Smaller observations

9. **Implemented-model root at a zero-core centre.** With alpha_p(c) = 0 (bf4d9552 and backend B), x = c solves
   the implemented lens equation for beta = c - r alpha_rest(c), with |mu| = 1/|det(I - r D alpha_rest(c))| ~ 1. A
   cell containing c whose Newton lands there converges, fails the ball test, and if the cell is faint the "root"
   is returned unflagged as a spurious image. Measure zero for a random source; worth a one-line exclusion
   (reject a root within 1e-12" of a zero-core centre).
10. **The configuration depends on the project's deflection kernels.** Bounds, cut test and faint class are
    derived for backend B's formulas; the library moved under the project twice in two days (phase 3 harness
    fault). A library default must evaluate the bounds against the deflection code it actually calls, and keep a
    regression test of kernel-vs-library agreement.

## What I could not check

- The radial and SIE q-table envelopes between nodes (only the property tests' and my samples).
- Multi-plane and the elliptical families (out of scope; the elliptical work was in progress).
- No A100 / fp32 behaviour (the contract is fp64).
- The NumPy reference itself (I assumed its uncapped result, as the project does).
- Negative amplitudes for SIS/SIE/NFW were argued from the algebra, not run.
