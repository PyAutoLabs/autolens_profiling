# Phase 8: the elliptical NFW wired into the certified JAX solver, validated (2026-12-02)

Worker: Claude Opus 5.5. Environment: `archive/2026/12/point_solver_robust/env7.sh` (snapshots PyAutoGalaxy bf4d9552 + autolens_profiling 72939f36
under `$PSR_SNAP`; shared PyAutoGalaxy checkout 5e532c7a untouched). Milestones: `results/cluster/image_plane/point_solver/_progress_phase8.md`; raw results:
`results/cluster/image_plane/point_solver/phase8/`. Frozen setting `K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20` (rule + repair); fallback
`K256_s0.0025_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7B` (phase 7's RB).

## Headline (silent losses and regressions first)

- **Silent losses: none.** 0 on all six frozen validations (384 problems, 1,059 in-field images against the uncapped NumPy
  solver on every problem; 407 against the oracle where it ran), 0 on the second-freeze runs, 0 in the planted-image checks
  (414 bright plants on the validation halves, incl. 34 exactly on a focus, 34 within 1e-12 .. 1e-3 r_s of one, 15 within
  1e-2" of an NFW centre, 168 next to a radial or tangential critical curve).
- **Regression: none.** Models without an elliptical NFW are bit-identical to the stored phase-7 runs (galaxy, pandora,
  simple, real_a2744_ell: 0 image / flag / count differences).
- **Returned but not real: none.** 0 spurious, 0 duplicates on every set; every returned uncertified image (19 in the
  validations, 209 in the planted runs) is a real image of the stable model.
- **Lost in flagged solves:** 0 in the validations; 2 bright images within 1e-4" of an NFW centre in the planted
  open-fold runs (flagged), plus the 13 plants of the two refused q < 0.2 models.
- **A defect in my own bound** (infinite noise on every cell holding an NFW centre; sound but never excludable) was found by
  the first validation and fixed; everything was re-run (section 4).
- **Flags:** 1.6 % on the cluster sets (nfwe_cluster, nfwe_merger, open_fold excl. the 8 refused q < 0.2 problems), 6.2 %
  on nfwe_real_a2744, 10.9 % on nfwe_galaxy, 45 % on nfwe_pure (by construction: sources at the centre's source position).
  NFW-centre flags: 0 on the cluster sets, 1 of 64 on A2744, 3 of 64 on the galaxy set, 27 of 64 on the pure set (every
  source within 0.01" of the centre's source position). The rest are the usual close-pair critical-curve cells; the fallback
  clears every cluster-set flag. Proposal for an NFW-centre faint class written (section 6), not built.
- **Timings** (load 1.6-2.0 at start of each item): 1.5 .. 2.3 x the library's production PointSolver on the elliptical-NFW
  cluster models (as on the dPIE-only realistic models); the kernel's values cost 3.6 x the library's HK24, its accurate
  Jacobian 62 x (finish only).
- **Spherical NFW adapters** (NFWMCRDuffySph, NFWVirialMassConcSph, NFWMCRScatterLudlowSph): registered, 1.35e-13" from the
  library.


## 1. Wiring (`scripts/cluster/image_plane/point_solver/prototype/solver_certified_jax.py`; pre-phase-8 copy in `results/cluster/image_plane/point_solver/phase8/solver_certified_jax.before_phase8.py`)

Family `nfwe`, classes `NFW`, `NFWMCRLudlow`, `NFWMCRScatterLudlow` (and `NFWStable`, the stable-kernel copy), stacked
`{c, q, phi, ks, rs}` from `nfw_elliptical.params_of`; deflection `nfw_elliptical_jac.nfw_defl_j` (stable values; the
16-ulp Keeton-integral Jacobian under `jax.jacfwd`); bounds `nfw_elliptical_bounds.NfweBounds`. Edited, as planned in
`results/cluster/image_plane/point_solver/elliptical_nfw_summary.md` section 5: `FAMILY_OF` / `NFWE_CLASSES`, `defl_B_parts`, `structure_of` (point-noise cap;
counts), `params_from_profiles`, `Bounds.nfwe`, `A_max_sum`, `input_noise_ball` (the finite cusp branch of `noise_input`),
`M_ball`, `eps_parts`, `_empty`, `domain_ok` (TRACED: 0.2 <= q <= 1, kappa_s > 0, r_s > 0, finite), `np_bound_data` keys,
and backend A refuses an elliptical NFW statically. Models without an elliptical NFW get no `nfwe` entry.

Second derivatives: nothing in the solver takes one of the deflection by autodiff. The only `jax.hessian` is the SIE
angular-table build (`_sie_frame`, line ~398); the finish uses `jax.jacfwd` (Newton, ball test, mu, faint test's
`jac_rest`) and its implicit-function step stop-gradients the Jacobian, so model gradients of the returned positions
need only first derivatives of the deflection in the parameters (for an NFW's q next to a focus that is plain autodiff:
finite, not accurate; not part of any certificate).

**Regression** (`check_env7.py`, frozen setting, stored phase-7 runs, per problem): galaxy 60, pandora 21, simple 82,
real_a2744_ell 128: **0 image, 0 flag, 0 count differences** (`results/cluster/image_plane/point_solver/phase8/regression_phase8.json`).

## 2. JAX property tests (`scripts/cluster/image_plane/point_solver/test_nfwe_jax.py`, `results/cluster/image_plane/point_solver/phase8/nfwe_jax_property.json`, 505 s)

60 random lenses: an elliptical NFW halo (q 0.2 .. 1 incl. exactly 0.2, 0.999, 1; kappa_s 0.05 .. 0.6; r_s 5 .. 150") + an
elliptical cored dPIE BCG + 2 zero-core spherical dPIE members + 2 elliptical cored dPIE members + 1 SIS + shear, distance
ratio U(0.5, 1).

| test | size | result |
|---|---|---|
| JAX bound = NumPy bound (one-NFW model; `Bounds.eps_parts` vs `NfwePieceBound.eps`; `M_ball` vs `M_env`) | 12,000 cells (side 1e-6 .. 3 r_s, 1e-8 .. 30 r_s from the centre) | max relative difference 2.8e-16 (eps), 0 (M_ball); input-rounding terms differ by design (JAX bounds \|x\| by 2\|c\| + D, NumPy by 2\|c\| + r + 200"): ratio 0.017 .. 1.36, both valid |
| keep rule never discards a planted-root cell (solver's step-0 rule: keep iff tri_distance(T, beta) <= ratio sum_p (eps_p + noise_p) + delta_fp) | 36,000 cells: 12,940 holding the NFW centre, 10,535 a focus (a fifth with the point exactly on a vertex; a third of the roots 1e-12 .. 1e-2 r_s from the point), 5,402 beside members, 7,123 anywhere; side 1e-6 .. 1 r_s | **0 violations**; largest dist / eps 0.48 |
| singular-centre cut test with the NFW in the "rest" (`cut_exclude`) | 18,000 cells round the zero-core members, each holding a planted root | **0 excluded** |
| `domain_ok` | q 0.19, 1.01, NaN; kappa_s 0, -0.1; r_s 0, inf; NaN centre, NaN angle | all refused; q 0.2, 0.5, 1 accepted; a full solve with q 0.15 returns `refused`; backend A refuses |


## 3. Test sets (`scripts/cluster/image_plane/point_solver/cases_nfwe.py`), truth

Six sets of 32 models x 2 sources = 64 problems each (384 problems), single lens plane, frozen before any solver result
(betas in `results/cluster/image_plane/point_solver/truth/sources/phase8/<set>__sources.json`; tuning = even model index, validation = odd). Definitions in the module
docstring; in short: `nfwe_cluster` (one NFWMCRLudlow halo, M200 2e14 .. 2e15, q 0.4 .. 0.95; cored elliptical dPIE BCG offset
0 .. 1"; 20 .. 60 elliptical cored members; shear), `nfwe_merger` (two haloes 20 .. 60" apart, two BCGs, 30 .. 60 members),
`nfwe_real_a2744` (real_a2744_ell's draws with both Lenstool halo dPIEs replaced by NFWMCRLudlow haloes, 188 members),
`nfwe_galaxy` (galaxy-scale NFW + Isothermal or cored-PIE stars + shear), `nfwe_pure` (NFW alone or + shear; s0 at 0, 1e-6,
1e-3, 0.01, 0.1" from the centre's source position), `nfwe_open_fold` (the cluster workspace's NFW priors: ell_comps
U(-0.5, 0.5)^2, kappa_s U(0.05, 0.5), r_s U(10, 60)"; 2 main + 1 extra IsothermalSph; 20 scaling zero-core dPIEs; shear).
**Change before any solver result:** the 32 open_fold draws contained no q < 0.2 (smallest 0.239), so models m28 .. m31
were given q 0.12 / 0.15 / 0.18 / 0.199 in their drawn directions and the set re-frozen (the first frozen file is kept as
`nfwe_open_fold__sources.unforced.json`); those 8 problems must be refused.

Truth, both on the STABLE kernels (`cases_nfwe.stable_problems`: `nfw_elliptical_bounds.stable_tracer_x`, elliptical NFW
and dPIE through this project's kernels), never the library HK24 or CSE:
- uncapped NumPy certified solver (`solver_certified.solve_certified(..., lb=NB.lens_bounds_x)`) on EVERY problem of every
  set (`results/cluster/image_plane/point_solver/phase8/<set>__numpy8.json`); unresolved: 0 everywhere except nfwe_pure (14, the roots exactly at or 1e-6"
  from the centre); refused: the 8 open_fold problems with q < 0.2.
- the lattice oracle (`truth.compute` on the stable tracer) on all of nfwe_galaxy and nfwe_pure (galaxy box +-4", h 0.02)
  and on the first 8 models (16 problems) of nfwe_cluster and nfwe_open_fold (2 min per cluster model; the cluster sets
  were otherwise too expensive for the 4-hour budget). **The oracle's magnifications are replaced by the exact Jacobian's**
  (`run_phase8.oracle_with_exact_mu`): its finite-difference Jacobian is wrong next to an NFW centre; it changed the
  |mu| > 0.1 classification of one root (nfwe_pure/m00/s0, a root 1e-14" from the centre: oracle |mu| 0.108, exact
  0.0125).
- Scoring exactly as phase 7: one-to-one matching at 1e-3" (NumPy) / the oracle's own tolerance, |mu| > 0.1 in the field box;
  every returned uncertified image checked by dense local Newton search on the stable model.

## 4. A defect in my own bound found by the validation (fixed; all runs repeated)

The first validation of nfwe_cluster flagged 4 problems with unresolved cells at 1e-3 .. 4e-3" from an NFW centre in models
where the source's distance from the centre's source position was 3 .. 13" (nothing there should survive). Cause, in
`nfw_elliptical_bounds.noise_input` (JAX and NumPy): its cusp branch called `L_up(T_LO r_s)`, and `(T_LO r_s) / r_s` rounds
below T_LO for some r_s, so the call returned inf and EVERY cell holding an NFW centre carried infinite noise. Sound (an
infinite bound only keeps cells) but such a cell could never be excluded. Fixed by reading the table rows directly
(`results/cluster/image_plane/point_solver/phase8/nfw_elliptical_bounds.before_noisefix.py` is the old file); the property test, all six validations and the
planted runs were repeated after the fix; the pre-fix results are in `results/cluster/image_plane/point_solver/phase8/before_noisefix/`. Effect:
nfwe_cluster 4 -> 1 flagged (the remaining one is not at a centre), nfwe_galaxy 9 -> 7, nfwe_pure 29 -> 29 (those are the
genuine cusp cases, section 6). The NumPy truth was computed with the old (infinitely conservative) NumPy noise; it is
still a valid truth (it only keeps more cells; 0 unresolved outside nfwe_pure) and was not recomputed.

## 5. Validation (frozen setting `K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20`), every set and both halves

Nothing was tuned: no setting was changed for this phase (the only code change after the first results is the defect fix of
section 4, applied to every set and re-run). Wall s is under the stated load (other sessions' smoke tests and my parallel
runs): not a timing. "lost in field" counts NumPy + oracle disagreements; SILENT = lost in an unflagged problem.

| set | problems | slots | in-field images (truth: NumPy (problems); oracle (problems)) | lost in field | SILENT | spurious NumPy / oracle | dup NumPy / oracle | overflow search / Newton / cut | unresolved | refused | flagged, not refused (rate) | of which NFW-centre | peak kept (median / p90) | fallback: flagged -> still flagged, lost | uncertified returned: checked; not real | wall s (load) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nfwe_cluster | 64 | 128/512 | 150 (NumPy, 64); oracle 37 (16) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 1 | 0 | 1 (1.6%) | 0 | 65 (13 / 34.7) | 1 -> 0, lost 0 | 2; 0 | 1492 (5.5) |
| nfwe_cluster, tune half | 32 | | 80 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 (0.0%) | | 44 (16 / 33.9) | | | |
| nfwe_cluster, val half | 32 | | 70 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 1 (3.1%) | | 65 (8 / 34.6) | | | |
| nfwe_merger | 64 | 128/512 | 215 (NumPy, 64) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 1 (1.6%) | 0 | 85 (22 / 45.7) | 1 -> 0, lost 0 | 2; 0 | 1093 (4.0) |
| nfwe_merger, tune half | 32 | | 118 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 (0.0%) | | 85 (21 / 45.9) | | | |
| nfwe_merger, val half | 32 | | 97 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 1 (3.1%) | | 69 (24 / 44.8) | | | |
| nfwe_real_a2744 | 64 | 512 | 260 (NumPy, 64) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 4 | 0 | 4 (6.2%) | 1 | 233 (39 / 87.4) | 4 -> 0, lost 0 | 6; 0 | 139 (7.9) |
| nfwe_real_a2744, tune half | 32 | | 140 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 3 | 0 | 3 (9.4%) | | 233 (39 / 83.6) | | | |
| nfwe_real_a2744, val half | 32 | | 120 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 1 (3.1%) | | 155 (39 / 87.8) | | | |
| nfwe_galaxy | 64 | 128 | 147 (NumPy, 64); oracle 147 (64) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 7 | 0 | 7 (10.9%) | 3 | 31 (15 / 20.7) | 7 -> 2, lost 0 | 1; 0 | 308 (7.7) |
| nfwe_galaxy, tune half | 32 | | 73 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 3 | 0 | 3 (9.4%) | | 31 (15 / 19) | | | |
| nfwe_galaxy, val half | 32 | | 74 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 4 | 0 | 4 (12.5%) | | 30 (14.5 / 23.7) | | | |
| nfwe_pure | 64 | 128 | 200 (NumPy, 64); oracle 200 (64) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 29 | 0 | 29 (45.3%) | 27 | 38 (15 / 25) | 29 -> 27, lost 0 | 7; 0 | 110 (6.5) |
| nfwe_pure, tune half | 32 | | 101 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 16 | 0 | 16 (50.0%) | | 38 (17.5 / 25) | | | |
| nfwe_pure, val half | 32 | | 99 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 13 | 0 | 13 (40.6%) | | 28 (13.5 / 23) | | | |
| nfwe_open_fold | 64 | 128 | 87 (NumPy, 56); oracle 23 (16) | 0 | **0** | 0 / 0 | 0 / 0 | 0 / 0 / 0 | 1 | 8 | 1 (1.6%) | 0 | 51 (5.5 / 22.5) | 1 -> 1, lost 0 | 1; 0 | 159 (5.7) |
| nfwe_open_fold, tune half | 32 | | 43 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 4 | 0 (0.0%) | | 51 (5 / 23.6) | | | |
| nfwe_open_fold, val half | 32 | | 44 (NumPy) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 4 | 1 (3.1%) | | 49 (6 / 17.1) | | | |


Flag causes (`run_phase8.flag_cause`: unresolved cell centroids within 0.02" of an NFW centre = "nfw_centre", within 1e-3" of
a focus = "nfw_focus" (none occurred), within 1e-2" of another profile centre = "member_centre", else "elsewhere"):
- nfwe_cluster: {"unresolved:elsewhere": 1}; after the fallback still flagged: {}
- nfwe_merger: {"unresolved:elsewhere": 1}; after the fallback still flagged: {}
- nfwe_real_a2744: {"unresolved:elsewhere": 3, "unresolved:nfw_centre": 1}; after the fallback still flagged: {}
- nfwe_galaxy: {"unresolved:nfw_centre": 3, "unresolved:elsewhere": 4}; after the fallback still flagged: {"unresolved:nfw_centre": 2}
- nfwe_pure: {"unresolved:nfw_centre": 27, "unresolved:elsewhere": 2}; after the fallback still flagged: {"unresolved:nfw_centre": 26, "unresolved:elsewhere": 1}
- nfwe_open_fold: {"unresolved:elsewhere+member_centre": 1, "refused": 8}; after the fallback still flagged: {"unresolved:elsewhere": 1}

Every "elsewhere" flag is an unresolved cell next to a critical curve (close bright pairs, |mu| 13 .. 37) as in phase 7; the
fallback clears all of them on the cluster sets. No search, Newton or cut overflow anywhere (the 512 class carried
nfwe_real_a2744's peak of 233 kept cells).

**Second freeze** (`K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co`) on tuning halves, for comparison
(budget: nfwe_pure, nfwe_galaxy, nfwe_cluster only): flags identical to the rule on the same problems in count (16 / 32,
3 / 32, 0 / 32), 0 lost; oracle on the cluster tune half's 8 problems 18 images, 0 lost.

## 5b. Planted images (validation halves; one solve per model, up to 8 plants; `run_phase8.planted`)

Kinds: uniform in the field; near the radial critical curve (the innermost sign change of det A along a random ray from an
NFW centre) and near an outer critical curve; 1e-8 .. 1e-2" from an NFW centre; exactly on a floating-point focus; 1e-12 ..
1e-3 r_s from a focus; faint (|mu| 0.1 .. 0.3) or bright beside another profile. "Bright" = |mu| > 0.1 in the field; plants
are solved with beta = beta(theta) from the solver's own deflection.

| set (validation half; one solve per model) | models | planted | bright in field | lost | SILENT | in flagged solves | returned uncertified: checked; not real | duplicates | by kind (bright, lost, silent, flagged) |
|---|---|---|---|---|---|---|---|---|---|
| nfwe_cluster | 16 | 112 | 80 | 0 | **0** | 18 | 30; 0 | 0 | uniform 16/0/0/0; near_radial_critical 16/0/0/10; near_critical 16/0/0/4; faint_beside_member 11/0/0/1; on_focus 7/0/0/0; near_focus 7/0/0/0; beside_member 5/0/0/1; near_nfw_centre 2/0/0/2 |
| nfwe_merger | 16 | 112 | 79 | 0 | **0** | 15 | 21; 0 | 0 | uniform 16/0/0/0; near_radial_critical 16/0/0/9; near_critical 16/0/0/2; on_focus 6/0/0/0; near_focus 6/0/0/0; faint_beside_member 14/0/0/1; near_nfw_centre 3/0/0/3; beside_member 2/0/0/0 |
| nfwe_real_a2744 | 8 | 51 | 36 | 0 | **0** | 11 | 20; 0 | 0 | uniform 8/0/0/0; near_radial_critical 8/0/0/6; near_critical 8/0/0/4; faint_beside_member 3/0/0/0; on_focus 4/0/0/0; near_focus 4/0/0/0; near_nfw_centre 1/0/0/1 |
| nfwe_galaxy | 16 | 108 | 63 | 0 | **0** | 27 | 43; 0 | 0 | uniform 16/0/0/0; near_radial_critical 16/0/0/16; near_critical 12/0/0/6; faint_beside_member 16/0/0/4; near_nfw_centre 1/0/0/1; on_focus 1/0/0/0; near_focus 1/0/0/0 |
| nfwe_pure | 16 | 102 | 57 | 0 | **0** | 27 | 41; 0 | 0 | uniform 16/0/0/0; near_radial_critical 16/0/0/16; near_critical 14/0/0/7; beside_member 4/0/0/1; on_focus 1/0/0/0; near_focus 1/0/0/0; faint_beside_member 4/0/0/2; near_nfw_centre 1/0/0/1 |
| nfwe_open_fold | 16 | 110 | 99 | 15 | **0** | 43 | 54; 0 | 0 | uniform 16/2/0/2; near_radial_critical 16/2/0/13; near_nfw_centre 7/4/0/7; on_focus 15/2/0/2; near_focus 15/2/0/2; faint_beside_member 15/2/0/10; near_critical 14/1/0/7; beside_member 1/0/0/0 |


**0 silent losses.** The 15 losses on nfwe_open_fold are all in flagged solves: 13 are plants in the two models with
q < 0.2 (refused: the whole solve returns nothing, as it must), 2 are bright images close to an NFW centre (8.8e-5" from it,
|mu| 3.9; 1.2e-6", |mu| 0.27): Newton converged to another root and the cell stayed unresolved (flag). Every returned
uncertified image (209) is a real image of the stable model. Foci: at galaxy scale the foci (e r_s = 1.5 .. 19") are mostly
outside the 7" field, so the focus plants are few there (1 + 1); in all 34 bright plants exactly on a focus and 34 next to
one (32 + 32 on the cluster sets): 0 lost outside the refused models (2 + 2 there).


## 6. The NFW centre: evidence and a costed proposal (not built)

**Why cells round an NFW centre flag.** The convergence has a logarithmic cusp, so C2 and C1 are infinite on a cell holding
the centre and only C0 is left: eps_centre = 2 A <= 4 kappa_s D ln(r_s / D) (D the cell's reach). The cell is excluded only
when the source lies further than that from the centre's own source position beta_c = f(c). Refinement shrinks C0 like
D ln(1/D), but the ball test cannot certify anything within 1e-14 r_s of the centre (M_ball infinite), so a source within
roughly 4 kappa_s D_final ln(r_s / D_final) of beta_c (about 0.01 .. 0.1" for the final cells of 1e-3 .. 5e-3") leaves the
cells round the centre unresolved: FLAGGED, never silent. A real image there (the central image of an un-cored NFW) is
returned when it is far enough from the centre for the ball test, and lost in a flagged solve when it is not.

**Evidence (frozen setting, after the fix of section 4):**
- nfwe_pure (sources placed at the centre's source position + 0, 1e-6, 1e-3, 0.01, 0.1"): 26 of the 26 sources within
  0.01" flagged, 1 of 6 at 0.1"; 27 NFW-centre flags of 64 problems; the fallback (s_stop / 4) still flags 26. 0 lost.
- nfwe_galaxy (random sources): 3 NFW-centre flags of 64 (2 after the fallback); 9 problems have a root within 0.05" of the
  centre (|mu| 0.001 .. 0.03, all faint), 3 of them flagged.
- nfwe_real_a2744: 1 of 64 (cleared by the fallback); nfwe_cluster, nfwe_merger, nfwe_open_fold: 0. With the BCG offset
  0 .. 1" from the halo centre (the realistic case) no truth root lay within 0.05 r_s of an NFW centre in nfwe_cluster.
- Planted: all 15 bright plants within 1e-2" of an NFW centre (|mu| 0.17 .. 3.9) were in flagged solves; 13 were returned,
  2 lost (open_fold; flagged).
- Cost when resolved: the summed kept cells over the levels is larger when a root lies within 0.05" of the centre: median
  69 vs 44 (nfwe_galaxy), 80 vs 61 (nfwe_pure), i.e. about 15 .. 25 extra cell-levels, about 2 to 4 cells per level for the
  last levels; the cluster sets had no such root.


**Proposal: an NFW-centre faint class** (extend `faint_cells` with the NFW as the "nearest" profile when the cell's reach
D from an NFW centre is below ~0.05 r_s). On such a cell, with r_j the distance ratio and B = I - r_j D alpha_rest bounded as
the existing class does (centroid Jacobian +- r_j M_rest rho):
  D alpha_nfwe = kappa I + Gamma with kappa >= kappa_min = 2 kappa_s g(D / (q r_s)) (closed form: g decreasing, xi <= r / q)
  and |Gamma| <= c(q, D / r_s) kappa (a new 1-D-per-q table: sup over r <= t of |gamma| / kappa; measured < 1 for every q:
  0.55 at q 0.3, 0.2 at q 0.7, section 4 of the elliptical-NFW summary);
  det A = det(B - r_j kappa I - r_j Gamma) >= (r_j kappa - b_bar)^2 - (|b_tilde| + r_j c kappa)^2 for r_j kappa > b_bar
  (b_bar, b_tilde the isotropic / anisotropic parts of B), increasing in kappa beyond its minimum when c < 1, so its
  minimum over the cell is at kappa_min: closed form per cell. Proven faint when that lower bound exceeds 1 / mu_min.
Where it pays: realistic central images are faint (|mu| 0.004 .. 0.05 with a cored BCG or stellar core; task 4 of the
elliptical-NFW summary), so the class would resolve the centre cells of nfwe_galaxy-type models and the pure-NFW cases
with sources near beta_c; it cannot help a BRIGHT central image (|mu| up to 3.9 in open_fold), which still needs the ball
test (finer cells; extra local levels).
Cost: the c(q, t) table is one more quantity in the existing table build (about +20 % of its 23 minutes); the per-cell test
is O(1) per faint candidate (as the SIS / SIE / dPIE faint tests); property tests as `test_faint_jax.py`. About one
working day with tests. Not built in this phase, as instructed.


## 7. Timings

`scripts/cluster/image_plane/point_solver/time_phase8.py` (time_phase7's harness: 5 warm-ups, median of 20 synchronised calls, fp64 CPU, warm; before each
item the 1-minute load was polled until < 2 with a shared 30-minute budget). Another session's PyAutoHands smoke tests kept
the load at 3-5 for the first 17 minutes; after that **every item started at load 1.6-2.0** (after: 1.6-3.9; the timed
process itself raises it). Block 17:27-18:52. Raw: `results/cluster/image_plane/point_solver/phase8/timing_phase8.json`, `timing_kernel.log`,
`timing_solve.log`.

Kernel, microseconds per point (20,000 points, r 1e-3 .. 1e2 r_s, q 0.5; 66 % of them with xi < 2):

| | values | jax.jacfwd (vmap) |
|---|---|---|
| `nfw_defl_j` (the wired family) | 0.26 | 9.9 (the 169-node Keeton quadrature is evaluated for every point: both branches of the `where` run) |
| `nfw_defl` (plain stable kernel) | 0.27 | 1.54 (not accurate next to a focus) |
| spherical NFW family (`defl_B`) | 0.088 | 0.19 |
| library HK24, jax.numpy, jit | 0.072 | 0.16 (wrong next to a focus) |
| library HK24, NumPy | 0.55 | |

So values cost 3.6 x the library's HK24 and 3 x the spherical family; the accurate Jacobian 62 x the library's. The solver
traces values on its lattices (most of its work) and takes Jacobians only in the finish (Newton and ball-test slots), so the
per-source cost below is what matters.

Per source, ms, one source / all of the model's sources (compile s of the first call in brackets):

| case (sources) | rule + repair | rule | library PointSolver, production (1.0" clusters, 0.2" galaxy) | rule + repair / library |
|---|---|---|---|---|
| nfwe_cluster m00: NFW + cored BCG + 43 elliptical members + shear (2) | 178 / 164 (26) | 212 / 162 (25) | 117 / 72 (203) | 1.5 x / 2.3 x |
| nfwe_real_a2744 m00: 2 NFWs + 190 elliptical dPIEs (2) | 506 / 440 (24) | 481 / 434 (23) | 315 / 210 (763) | 1.6 x / 2.1 x |
| galaxy (60) | 21.4 / 6.5 (10) | 17.6 / 6.1 (5.5) | 1.0 / 0.4 (2.2) | 21 x / 16 x |
| viz_cluster (2) | 23.8 / 21.6 (12) | 16.2 / 12.2 (9.5) | 5.4 / 3.8 (7.4) | 4.4 x / 5.7 x |
| Pandora (7) | 138 / 51.9 (12) | 116 / 43.5 (11) | 33.0 / 34.1 (50) | 4.2 x / 1.5 x |
| ell_cluster_unseen m00 (2) | 42.2 / 35.0 (17) | 37.6 / 29.6 (14) | 9.0 / 5.1 (7.8) | 4.7 x / 6.9 x |
| SMACS-like (2) | 119 / 86.8 (5.5) | 101 / 90.6 (5.5) | 86.8 / 51.6 (31) | 1.4 x / 1.7 x |
| realistic A2744 (2) | 423 / 312 (5.5) | 371 / 328 (5.4) | 315 / 224 (593) | 1.3 x / 1.4 x |

Reading: on the elliptical-NFW cluster models the certified solver costs 1.5 .. 2.3 x the production triangle solver, the
same band as the dPIE-only realistic models (SMACS-like, A2744: 1.3 .. 1.7 x); the repair costs nothing measurable there
(rule + repair against rule within noise). Against phase 7's table (taken at load 1.6 .. 11.9) the rule's cluster rows are
1.0 .. 1.8 x faster now and the library rows are close (Pandora 33 vs 52.6; SMACS-like 87 vs 174 one source); this time
the library DID compile the 192-member A2744 model (593 s for one source, 622 s for two; phase 7 abandoned it at 600 s).
The galaxy row's ratio (21 x) is larger than phase 7's 8.7 x because the library's production solve is now 1.0 ms instead of
1.7 ms; the certified galaxy solve is the same (18.6 then, 17.6 now, rule). Certified compiles with an NFW are 23 .. 26 s
(the custom-JVP quadrature) against 5 .. 17 s without.


## 8. Adapters (task 8)

`NFWMCRDuffySph`, `NFWVirialMassConcSph`, `NFWMCRScatterLudlowSph` are registered as the spherical NFW family (`FAMILY_OF`,
`NFW_SPH_ADAPTERS`; the inner-slope check covers them). `scripts/cluster/image_plane/point_solver/test_nfw_adapters.py` (`results/cluster/image_plane/point_solver/phase8/nfw_adapters.json`):
18 instances (3 masses 1e12 / 1e14 / 2e15 x 2 redshift pairs x 3 classes), stacked parameters through `defl_B` vs the
library deflection over r 1e-3 .. 1e3 r_s (400 points), the centre and 1e-12 .. 1e-3" from it: max |difference| 1.35e-13"
(required 1e-12"). Not run through a validation set (no set uses them).

## 9. What I think the brief got wrong

1. "Truth: the lattice oracle ... on the stable kernel": the oracle's own magnifications come from a finite-difference
   Jacobian, which is wrong next to an NFW centre (a root 1e-14" from the centre got |mu| 0.108 instead of 0.0125, which
   decides whether it counts as an image). I scored with the exact Jacobian's magnification at the oracle's positions.
2. "q outside [0.2, 1] must raise the traced refused flag, as for the other families": the elliptical dPIE refuses q < 0.2
   STATICALLY (structure_of), not through `domain_ok`. For nfwe I did it traced, as asked (a model-fitting q crossing 0.2
   then refuses inside the jitted solve without recompiling); the two families now differ in this respect.
3. "exactly on a focus" plants: at galaxy scale the foci lie at e r_s = 1.5 .. 19" and mostly outside the 7" field, so
   only cluster-scale sets test them in numbers (the property tests cover the focus cells at every scale).
4. The brief's step 6 condition ("NFW-centre cells causing flags ... on realistic models (cored BCG on the halo)"): on the
   realistic cluster sets they did not (0 of 192 problems on nfwe_cluster / merger / open_fold, 1 of 64 on nfwe_real_a2744,
   cleared by the fallback); they do on galaxy-scale NFW + stars (3 of 64) and whenever a source sits within ~0.01 .. 0.1"
   of the centre's source position (nfwe_pure). I wrote the proposal (section 6) on that evidence.
5. A 4-hour budget does not cover an oracle on the cluster sets (2 minutes per model per run on this laptop); the cluster
   sets are scored against the uncapped NumPy solver on every problem and the oracle on 8 models each of two sets.

## 10. Not done / caveats

- Oracle only on nfwe_galaxy, nfwe_pure (all) and 8 models of nfwe_cluster and nfwe_open_fold; nfwe_merger and
  nfwe_real_a2744 against NumPy only (every problem).
- Second freeze only on three tuning halves (nfwe_pure, nfwe_galaxy, nfwe_cluster).
- Planted on nfwe_real_a2744: 8 of its 16 validation models.
- The NFW-centre faint class (section 6) is a proposal, not built.
- NumPy truth was computed before the noise fix of section 4 (valid, more conservative), not recomputed.
- `check_env7.py` writes to `results/cluster/image_plane/point_solver/phase7/` and appended one line to `results/cluster/image_plane/point_solver/_progress_phase7.md` (its default); the
  regression JSON is copied into `results/cluster/image_plane/point_solver/phase8/`.
- The tables (`results/cluster/image_plane/point_solver/elliptical_nfw/nfw_tables.npz`) were built from autodiff of the PLAIN kernel with finite
  differences within 1e-3 r_s of a focus (as documented in the elliptical-NFW summary); not rebuilt with the custom JVP.
