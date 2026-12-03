# External codes: Lenstool, glafic2, lenstronomy (2026-12-03)

Asked by the human: "Can you do timing comparisons to other software (e.g. LensTool) if possible". This is the
local half: builds, translation checks, images lost against the project's truth, and a local timing pilot. The
quotable timings are a single-node RAL job (`archive/2026/12/point_solver_robust/hpc/ext_timing.sh`), **not submitted**: it waits for the last run
against the new library, so the project's solver is timed once at the new library.

## Codes and builds

All three live in `output/point_solver/external/` (no system installs); `scripts/cluster/image_plane/point_solver/external/build.sh` rebuilds them.

| code | version | image search | knob |
|---|---|---|---|
| Lenstool | git main (`output/point_solver/external/src/COMMITS.txt`), driven in-process through its ctypes wrapper | uniform triangle grid over the field (`nombre`²), triangle refinement, keeps a candidate if its refined source lands within 0.02" | `nombre` (doc: "typically 20 or 30") |
| glafic2 | 2.1.15, Python module built against Python 3.13 | grid of `pix_poi` with adaptive refinement to `maxlev` levels near critical curves | `pix_poi/maxlev` (default 3.0/5) |
| lenstronomy | 1.14.3 (pip) | grid of `min_distance` over the field, then iterative refinement to 1e-10 | `min_distance` |

## Translations (checked before anything was run)

Scripts: `scripts/cluster/image_plane/point_solver/external/ext_models.py` (code-neutral model), `ext_lenstool.py`, `ext_glafic.py`,
`ext_lenstronomy.py`; check `scripts/cluster/image_plane/point_solver/external/check_ext.py` → `check_<code>.json`. Source-plane positions of 400 to
1,400 points per case (uniform over the field plus rings 1e-3" to 3" round every centre) against PyAutoGalaxy.

| case (profiles) | Lenstool | glafic | lenstronomy |
|---|---|---|---|
| galaxy (SIE + shear) | 2e-8" | 1e-7" | 1e-7" |
| viz_cluster (12 sph. dPIE + sph. NFW) | 3e-5" within 5 mas of a centre, else 1e-13" | **6e-3"** | 2e-8" |
| pandora (190 sph. dPIE + sph. NFW) | 2e-5" beside a member | **1e-2"** | 1e-7" |
| ell_cluster_unseen (ell. + sph. dPIE, shear) | 3e-13" | 5e-8" | 6e-9" |
| SMACS-like (47 ell. dPIE) | 1e-13" | 7e-10" | 4e-14" |
| real A2744 (192 ell. dPIE) | 1e-13" | 6e-10" | 9e-14" |
| nfwe_cluster (ell. NFW + 56 ell. dPIE + shear) | not supported | **3e-3"** | 4e-5" (CSE approx.) |
| nfwe_real_a2744 (2 ell. NFW + 190 ell. dPIE) | not supported | **1e-2"** | 7e-5" (CSE approx.) |

- Lenstool's dPIE is PyAutoGalaxy's (the library ported it); the only constants that mattered were Lenstool's rounded
  `pia_c2` and that its external shear is also scaled by D_LS/D_S. **Lenstool cannot run our elliptical NFW**: its
  elliptical NFW has an elliptical potential (Golse & Kneib 2002), a different model.
- **glafic's NFW is accurate to only ~4e-4 relative** (Romberg tolerance `TOL_ROMBERG_JHK` 5e-4, even for a spherical
  halo): 3-10 mas on cluster deflections. Its dPIE (`jaffe`), SIE and shear are exact. I did not tighten the tolerance
  (that would change glafic, and its timing).
- lenstronomy has no mass-elliptical dPIE; an exact one is NIE(core) − NIE(cut), two profiles per dPIE. Its only
  elliptical-mass NFW is the CSE approximation (`NFW_ELLIPSE_CSE`).

## Images lost against truth

`scripts/cluster/image_plane/point_solver/external/ext_score.py`, `classify_lost.py` → `score_<code>_<set>.json`, `lost_classified.json`. Counted:
accepted truth images with |mu| > 0.1 inside the field box, matched one-to-one at 0.01" (in brackets: at 0.05").
Truth: lattice oracle (`results/cluster/image_plane/point_solver/truth/`) except real_a2744_ell and nfwe_real_a2744, whose truth is the project's own
uncapped NumPy certified solver (every root has a residual ~1e-14", so these are real images, but that truth is not
independent of the project's solver). `*` = models 0-15 only (run time); nfwe_cluster has oracle truth for 16 problems.

| set | Lenstool `nombre` | glafic `pix_poi/maxlev` | lenstronomy `min_distance` |
|---|---|---|---|
| galaxy | 31: 9/118 (9); 101: 0 | 0.3/5: 1/118 (1); 0.1/5: 0 | 0.05: 0/118; 0.01: 0 |
| viz_cluster | 31: 11/77 (11); 101: 11; 301: 10 | 3.0/5: 2/77 (2); 1.0/6: 0 | 1.0: 11/77 (11); 0.25: 0 |
| pandora | 31: 27/90 (27); 101: 14; 301: 6 | 3.0/5: 30/90 (5); 1.0/6: 28/90 (3) | 1.0: 8/90 (8); 0.25: 1 |
| ell_cluster_unseen | 31: 16/112 (16); 101: 8; 301: 2 | 3.0/5: 2/112 (2); 1.0/6: 0 | 1.0: 9/112 (9); 0.25: 2 |
| SMACS-like | 31: 28/127 (28); 101: 10; 301: 6 | 3.0/5: 0/127; 1.0/6: 0 | 1.0: 6/127 (6); 0.25: 3 |
| real A2744 | 31: 75/330 (74); 101: 37; 301: 19 (18) | 3.0/5: 10/330 (10); 1.0/6: 3 | 1.0: 35/330 (35); 0.25*: 5/97 |
| nfwe_cluster | not supported | 3.0/5: 4/37 (2); 1.0/6: 4/37 (2) | 1.0: 1/37 (1); 0.25: 1 |
| nfwe_real_a2744 | not supported | 3.0/5: 171/260 (18); 1.0/6: 170/260 (18) | 1.0: 14/260 (14); 0.25*: 4/135 |

The project's frozen setting lost none on these sets (phases 7 and 8; flagged solves go to the fallback), so on loss
alone it is ahead of every external code at every setting tried, except glafic on the dPIE-only sets
(SMACS-like, ell_cluster_unseen, viz_cluster at 1.0/6), where glafic also lost none.

What the losses are (`lost_classified.json`):
- Most are grid resolution: they fall as the grid is refined, and they are high-|mu| images beside critical curves
  (3 < |mu|, >1" from any centre) or images 0.1-1" from a member centre.
- Lenstool on viz_cluster loses one image in 10 of 11 models at every grid up to 301 and finds it at 1001: a
  negative-parity image (|mu| 0.4-1) 0.2-0.4" from the zero-core member at (8", 10"), inside the grid cell that
  touches that singular centre. Lenstool's deflection there is correct (checked); it is resolution, not a defect.
- glafic's NFW cases (pandora, nfwe_*): most "losses" at 0.01" are found at 0.05". They are glafic's 3-10 mas NFW
  deflection error, amplified at magnified images, not missed images; 18 on nfwe_real_a2744 remain at 0.05".
- Returned images more than 0.05" from any truth image: glafic 2 (nfwe_cluster), 11 (nfwe_real_a2744), 2 (pandora),
  each with a PyAutoGalaxy source-plane residual of 4-7 mas, i.e. glafic's NFW error again; Lenstool 2 (galaxy at 31,
  A2744 at 101) with residuals of 9.5 and 2.9 mas: unconverged candidates that pass its 0.02" acceptance test.
  lenstronomy none.

## Local timing pilot (NOT quotable)

Laptop, 2026-12-03 ~14:30, load 1.4-2.6, every code pinned to one core (`taskset -c 0`), single-threaded (XLA one
thread for the project's solver). Warm, per source, ms, S = 1 / S = all sources of the timing case
(`timing_local_pilot.json`; the project's solver from `time_phase8.solve`, frozen setting rule + repair).

| case | project solver (lost 0) | Lenstool | glafic | lenstronomy |
|---|---|---|---|---|
| galaxy (60 sources) | 18.0 / 7.5 | 101 (lost 0): 2.7 / 0.55 | 0.1/5 (lost 0): 48 / 49 | 0.05 (lost 0): 59 / 13 |
| SMACS-like (2 sources) | 114 / 98 | 31 (lost 28/127): 14 / 11; 301 (lost 6): 432 / 424 | 3.0/5 (lost 0): 61 / 61; 1.0/6: 4,950 / 6,240 | 1.0 (lost 6): 5,300 / 5,080; 0.25 (lost 3): 2,180 / 3,220 |

Reading (mine, from a pilot): on a galaxy Lenstool at `nombre` 101 is several times faster than the project's solver
and lost nothing; on the 47-member elliptical dPIE model glafic at its default setting is about 1.6 times faster and
lost nothing. Where the external codes are fast on clusters they lose images (Lenstool 31), and where they lose few
they are slower by 4 to 50 times (Lenstool 301, glafic 1.0/6, lenstronomy). The project's solver is the only one that
says when it may have missed an image. The library PointSolver was not timed in the pilot (its spawned child cannot
start from a here-document script); its phase 8 timings stand.

## Still to do

1. RAL timing job `archive/2026/12/point_solver_robust/hpc/ext_timing.sh` (settings `archive/2026/12/point_solver_robust/hpc/ext_timing_settings.sh`): SUBMITTED 2026-12-03 with the last
   run, job 419805 (`ral`, exclusive node); A100 run of the JAX solvers job 419806. Laptop builds shipped with GSL and
   libgomp bundled, glafic rebuilt for Python 3.12, astropy 8.0.2 in `output/point_solver/external/pydeps_first` (RAL venv's astropy broken).
2. glafic on the NFW sets with a tightened Romberg tolerance, as a precision check (not a timing).
3. Deflection-evaluation counts: available for lenstronomy (wrap `ray_shooting`), not for the C codes without
   instrumenting them.
