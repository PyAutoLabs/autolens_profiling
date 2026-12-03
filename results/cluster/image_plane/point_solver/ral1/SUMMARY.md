# ral1: the last run against the new library (2026-12-03)

Human, 2026-12-03: "yes go ahead, set off the RAL runs" (after the library's elliptical deflection and gradient PRs
merged; PyAutoGalaxy main 67fcc7fc, carried as `snap/PyAutoGalaxy`). Run on RAL `ral` partition, project root
`/mnt/ral/jnightin/development/point_solver_robust`; array 419804 (126 tasks, `archive/2026/12/point_solver_robust/hpc/ral1_manifest.txt`) and 419932 (4
tasks, `archive/2026/12/point_solver_robust/hpc/ral1_manifest_fix.txt`). Output pulled to `results/cluster/image_plane/point_solver/ral1/` on 2026-12-03 21:25 (logs in `logs/`). Read with
`scripts/cluster/image_plane/point_solver/ral1_analysis/` (run from the project root).

**Verdict: the new library changes nothing.** Every flag count, fallback outcome and planted result is identical to
phases 7 and 8; where an oracle existed it gives the same images; against the new oracle no image is missing.

## Frozen setting with fallback, 40 sets (`val/`, `scripts/cluster/image_plane/point_solver/ral1_analysis/valsum.py`)

6,514 problems (every set in full, including the four wild sets the laptop had subsampled: wild_cluster 400,
wild_galaxy 1,200, wild_galaxy_p4 600, wild_pandora 700).

- Flagged 335 (30 of them the two_plane set, refused by design), 120 still flagged after the fallback: **identical to
  phases 7 and 8, set by set.**
- Old oracle: lost 0, silent 0, spurious 0. NumPy comparison (2,705 problems: flagged, acted-on and random): lost 0,
  silent 0, extra 0. Returned uncertified images that are not real: 0.

The 9 `nfwe_*_tune` and 4 `wild_*_subN` tasks of the first manifest failed at start on set names (my error: those are
file names, not sets); the tune halves are inside the full nfwe sets and the full wild sets ran as 419932.

## Planted images (`planted/`)

Identical to phases 7 and 8: lost only in flagged solves (wild_galaxy 1/1,170 bright, wild_pandora 3/1,093,
wild_pandora_p4 4/1,107, nfwe_open_fold 15/99), silent 0 everywhere. nfwe_real_a2744 now on all 16 models: 104
planted, 74 bright, 0 lost.

## Lattice oracle on the library tracer (`libtruth/`, `stabletruth/`, `scripts/cluster/image_plane/point_solver/ral1_analysis/libcmp.py`)

- Where an oracle existed (ell_cluster_tune, ell_cluster_unseen, ell_open_fold, ell_wild_smacs 40 problems,
  nfwe_cluster 16, nfwe_galaxy, nfwe_open_fold, nfwe_pure): identical images, 0 missing, 0 extra, largest shift 5e-11".
- New oracle truth: ell_members_p6, ell_members_p6b, ell_wild_smacs (all 120), ell_wild_smacs_p6, real_a2744_ell,
  real_a2744_ell_zc, real_members_sweep, nfwe_merger, nfwe_real_a2744, nfwe_cluster (all 64). On nfwe_merger and
  nfwe_real_a2744 the oracle on the stable kernels gives the same root counts (215, 260).

## The frozen run against the new oracle (`scripts/cluster/image_plane/point_solver/ral1_analysis/score_new.py`)

16 sets, 4,701 oracle images (accepted, |mu| > 0.1, in field; matched at 1e-6"):

- Lost in unflagged solves: 2, both FOUND, 1.1e-6" and 2.3e-6" from the oracle root with the same mu
  (`scripts/cluster/image_plane/point_solver/ral1_analysis/p6check.py`). Both are in ell_members_p6 model m50, the only model of those checked with an
  elliptical dPIE below the prototype's ellipticity clip (|ell_comps| = 3.4e-6; the prototype clips at 1e-5, the
  library at 67fcc7fc does not). So the prototype solves a model that differs from the library's by a tiny ellipticity:
  a model-definition difference, not a certification failure. The port follows the library (no lower clip).
- Lost in flagged solves: 10 (nfwe_open_fold 9, nfwe_pure 1), before the fallback; the fallback then lost 0 against NumPy.
- Extra: 0 apart from the same two images.

## JAX persistent compile cache (`cache/cache_summary.json`)

nfwe_cluster validation (64 problems, 32 models) twice in fresh processes: pass 1 (empty cache) compile 661 s, process
880 s; pass 2 compile 170 s, process 314 s. Cache 115 files, 530 MB. A persistent cache cuts a fresh process's compile
cost by about 4 x on cluster models; worth recommending in the port's docs for many-model runs.

## Timing (separate jobs)

- **A100 (419806, `archive/2026/12/point_solver_robust/hpc/ext_timing_gpu.sh`, done in 2 h 32)**: `timing_a100/timing/timing_phase8.json`; fp64,
  forward only, 5 warm-ups + median of 20 synchronised calls. ms per source, one source / all of the case's sources;
  the project's frozen setting (rule + repair) vs the library PointSolver at its production scale:

  | case | sources | project solver | library PointSolver | project compile | library compile |
  |---|---|---|---|---|---|
  | galaxy | 60 | 2.6 / 0.07 | 1.6 / 0.03 | 10 s | 7 s |
  | viz_cluster | 2 | 3.7 / 2.0 | 7.4 / 3.5 | 18 s | 21-24 s |
  | pandora | 7 | 4.7 / 0.92 (3 flagged) | 3.9 / 0.67 | 18 s | 250 s |
  | ell_cluster_unseen | 2 | 5.5 / 2.8 | 9.6 / 4.8 | 24 s | 32-38 s |
  | SMACS-like (47 ell. dPIE) | 2 | 3.1 / 1.9 | 28 / 14 | 8 s | 206-227 s |
  | A2744 (192 ell. dPIE) | 2 | 4.8 / 3.2 | 121 / 64 | 8 s | 1,433-1,750 s |
  | nfwe_cluster | 2 | 6.3 / 3.8 | 35 / 17 | 32-34 s | 290-324 s |
  | nfwe_real_a2744 | 2 | 6.1 / 5.8 | 118 / 59 | 28-174 s | 1,485-1,647 s |

  On a GPU the project's solver costs 3 to 6 ms per source whatever the cluster's size, and is 2 to 25 x faster than
  the library PointSolver on clusters (the library grows with the number of profiles); on a galaxy and on pandora the
  library is 1.2 to 2.5 x faster. Compile: the library's elliptical-dPIE and NFW models take 3.5 to 29 minutes to
  compile on the GPU (XLA "very slow compile" alarms), the project's at most 3 minutes. The flagged pandora solves would
  add a fallback solve, not timed here. For scale (not like for like, GPU vs one CPU core): the fastest external code
  that lost no image on SMACS-like, glafic at 3.0/5, took 61 to 93 ms per source on one core.
- One-node CPU with the external codes (419805, `archive/2026/12/point_solver_robust/hpc/ext_timing.sh`): waiting for an exclusive node.

## Library against the project's kernels (`kernel_vs_library.json`, `scripts/cluster/image_plane/point_solver/kernel_vs_library_ral1.py`, laptop, 675 s)

PyAutoGalaxy 67fcc7fc (the ral1 snapshot), 13 profiles (elliptical NFW at q 0.2 to 1 - 2e-8, NFWMCRLudlow, five
elliptical dPIEs), 20,000 dense points plus centre, foci, axes and xi -> 1 sets; NFW also against 50-60 digit references.

- **Elliptical NFW deflections: the library is now exact.** Values, NumPy and JAX, agree with the project's kernel and
  with the mpmath references to 1e-14 relative everywhere, foci included (the focal defect of 2026-11-30 is gone).
  `jax.jacfwd` of the library: 1e-12 relative; second derivatives through its `custom_jvp`: 3e-9 relative at worst.
- **Elliptical dPIE: library = project to 1e-13**, except `dPIEMassB0_near_round` (|ell_comps| = 1e-7): 1e-5 relative,
  the prototype's lower ellipticity clip at 1e-5 (the m50 explanation above). The port follows the library.
- **Library finding (not used by the solver): the elliptical NFW `convergence_2d_from` and `shear_yx_2d_from` lose
  accuracy near the centre.** Against autodiff of the (exact) deflection, q = 0.5: 3e-7 relative at 1e-3 r_s, 2.7 %
  (kappa 25.41 vs 26.12) and 3 % (shear) at 1e-6 r_s, up to 40 % at 1e-12 r_s (also against the mpmath references).
  PyAutoGalaxy#831 fixed the foci, not the centre. Physically harmless for imaging (well inside a pixel), but a
  magnification or kappa map evaluated at an NFW centre is wrong. Not yet filed.
- Zero-core dPIE: library `jax.jacfwd` disagrees within 1e-12 to 1e-3 of the centre (relative 1), where the Jacobian
  diverges; the library's analytic Hessian agrees with the project there. The certified solver screens zero-core centres.
