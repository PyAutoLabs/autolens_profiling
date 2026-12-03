# Phase 6: slot overflow on Lenstool-like cluster models

2026-11-30. Worker: Opus 5.5. Milestones: `results/cluster/image_plane/point_solver/_progress_phase6.md`. Raw results: `results/cluster/image_plane/point_solver/phase6/`. Code (new):
`scripts/cluster/image_plane/point_solver/run_phase6.py`, `archive/2026/12/point_solver_robust/phase6_diag.py`, `archive/2026/12/point_solver_robust/phase6_diag2.py`, `scripts/cluster/image_plane/point_solver/prototype/pie_lammin.py`, `scripts/cluster/image_plane/point_solver/test_phase6.py`,
`scripts/cluster/image_plane/point_solver/cases_phase6.py`, `scripts/cluster/image_plane/point_solver/time_phase6.py`, `scripts/cluster/image_plane/point_solver/phase6_tables.py`, `archive/2026/12/point_solver_robust/env6.sh`, `archive/2026/12/point_solver_robust/run_phase6_*.sh`;
changed: `scripts/cluster/image_plane/point_solver/prototype/solver_certified_jax.py` (new options, all off by default), `scripts/cluster/image_plane/point_solver/run_certified_jax.py` (tokens),
`scripts/cluster/image_plane/point_solver/prototype/solver_certified.py` (part F), `scripts/cluster/image_plane/point_solver/cases.py` (snapshot path override).

**Silent losses: none.** Not in any validation run (first freeze: 28 sets, 5,458 problems; second freeze: 28 sets incl.
the fresh ell_members_p6b, 5,458 problems; 0 images lost at all, flagged or not, against oracle or uncapped NumPy), not
in the planted-image checks (9,295 bright plants incl. 752 inside and 1,004 beside member cores, 1,831 with |mu| in
(0.1, 0.3]; 86 lost, every one in a flagged solve), not in any property test.

**Headline.** The overflow on Lenstool-like models is NOT caused by small cells round tiny cores; it happens at the
coarsest levels (2" cells) next to heavy members. The proven-faint discard and the cored-member emptiness tests are sound
(proof statements and property tests below) but barely move it; 512 slots do. Frozen (second, final) default
`K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co`: 0 search overflow and 2.3-2.5 % flagged on the
SMACS-like sets, unchanged flags elsewhere, but **11.7 % flagged on a fresh member-varied Lenstool set** (20-100 heavy
members), 1.6 % after the two-more-levels fallback; 2.8-3x the phase-5 cost on clusters, 5-6x on the galaxy and Pandora.

**Library provenance.** PyAutoGalaxy bf4d9552 until 16:53. At 16:53 another session pulled the shared checkouts
(PyAutoGalaxy -> c56da9ae; autolens_profiling 72939f36 -> 16dde88a, which removed `_datasets.simple_model`, so the
`simple` and `viz_cluster` sets no longer built). I did not touch them. Every run from 17:00 on used read-only
`git archive` snapshots of bf4d9552 and 72939f36 first on the path (`archive/2026/12/point_solver_robust/env6.sh`; the progress lines say
"bf4d9552 (snapshot; shared checkout c56da9ae)"). Runs that started between 16:53 and 17:00 on c56da9ae: tuning runs of
galaxy, galaxy_subhalo and pandora for the first candidates (repeated later on the snapshot with identical counts) and
the cored-member (`mc`) and pair-C0 property tests (the library only builds the profile objects there; the faint and
`kc` tests were re-run on the snapshot).

## 1. Diagnosis (part A): the stated cause is wrong

Run with K = 1024 / 512 so nothing overflows (`phase6_diag2.py`, `record_levels`), every kept cell classified in this
order: *image* = a true image (uncapped NumPy roots; oracle for Pandora) within R + s of the centroid; *critical* = det A
changes sign among the centroid and 6 points at distance R (split: within 3" of a member centre / elsewhere);
*tiny-core* = within R + 2 s of a cored centre with core < s; *zero-core* = within R + 2 s of a zero-core centre;
*other*. Independently, *member-bound* = the cell would be discarded if the member pieces contributed nothing to eps_T.

**ell_wild_smacs, the 21 problems that overflow at K 128** (kept cells summed over the 21):

| level | side " | kept | image | critical (member) | critical (cluster) | tiny-core | zero-core | other | member-bound |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2.0 | 4728 | 2001 | 1138 | 139 | 1322 | 0 | 128 | 4452 (94 %) |
| 1 | 1.0 | 3641 | 1560 | 1199 | 26 | 789 | 0 | 67 | 3397 |
| 2 | 0.5 | 3031 | 1215 | 1281 | 13 | 481 | 0 | 41 | 2801 |
| 3 | 0.25 | 2639 | 1042 | 712 | 2 | 859 | 0 | 24 | 2412 |
| 4 | 0.125 | 1634 | 855 | 79 | 1 | 685 | 0 | 14 | 1410 |
| 5 | 0.0625 | 674 | 567 | 24 | 0 | 77 | 0 | 6 | 453 |
| 6 | 0.031 | 398 | 366 | 20 | 2 | 4 | 0 | 6 | 184 |
| 7 | 0.016 | 281 | 281 | 0 | 0 | 0 | 0 | 0 | 70 |
| 8 | 0.008 | 239 | 239 | 0 | 0 | 0 | 0 | 0 | 28 |

**Pandora (21 problems, for comparison; peak 64, never overflows):** level 0 kept 691 = image 433, critical 85,
zero-core 173, tiny-core 0; member-bound 253 (37 %); level 4 kept 140, 138 of them image.

What this says:
- The peak is at **level 0 (2" cells) in 23 of 25 problems**, level 1 in 2; the true kept counts are 400 / 312 / 258 /
  224 / 143 down the levels for the worst problem (m33/s0). It is not "cells kept until smaller than the core" (0.028"):
  by the time cells approach the core size the counts are below 128 everywhere.
- 94 % of the level-0 kept cells are kept only because of the members' interpolation bounds. In the two worst problems
  (m33/s0, m56/s0) the median eps_T of kept cells is 3.8-4.6" at s = 2", 4.8-5.1" at s = 0.5" and 3.0-3.5" at
  s = 0.125"; 84-100 % of it comes from the members' small-core pieces +K PIE(ra) (halos 1 %, the truncation pieces 0-15 %).
- The reason is the members themselves: in these draws the synthetic members are heavy (b0 median 2.1-2.7", max
  7.4"; sum over 42 members ~110-130"), i.e. 42 SIE-like lenses with Einstein radii of arcseconds. Near each, at any cell
  larger than ~b, the interpolation error is genuinely ~b (no sound linear-interpolation bound can be much smaller), and
  the cluster's magnification turns that source-plane slack into hundreds of image-plane cells. |K| is ~b0 here (no
  ra ~ rs blow-up). The peak correlates with the O1 halo strength (b0 > 30") and sigma*.
- The partial truth in the brief: cored pieces have no member-centre test. Pandora's members are zero-core, the
  member-centre test removes their neighbourhoods, and it never overflows (its zero-core column shows the cells the
  test could not remove).

## 2. Remedies (part B)

Each is an option of `CertifiedJax`, off by default; config tokens in `run_certified_jax.parse_config`. With none of
them the phase-6 code reproduces phase 5 exactly (5 tuning sets, 245 problems: 0 differences in images, flags and
per-level counts; `results/cluster/image_plane/point_solver/phase6/identity_phase5.json`).

### 2.1 Proven-faint discard in the keep rule (tokens `fk`, `fc`)

Statement (`faint_core_cells`; `_keep6` applies it at every level). Let p be the cored piece nearest the cell
centroid g (the small-core piece +|K| PIE(c_s) of a cored elliptical dPIE, or a cored spherical dPIE
|K| [PIE(c1) - PIE(c2)], c1 < c2), centre c, rho the largest vertex distance from g, D = |g - c| + rho. On the disc
B(g, rho), which contains the cell:
1. D alpha_p(x) is symmetric (a Hessian) with lambda_min >= lam_lo: PIE piece lam_lo = |amp| g(q, D/c)/c, g(q, t) <=
   inf over |y| <= t of lambda_min(D alpha_1(y)), TABULATED (`pie_lammin.py`; 161 q nodes x 1,391 t nodes 0, 1e-3 .. 1e3 x
   361 position angles; exact autodiff Jacobians; safety factors over angle, radius and q as for every table of this
   project; g > 0 everywhere, the potential is convex; g(q, 0) = q/(1+q) as it must be); spherical dPIE, closed form
   lam_lo = |K| [c1/(S1 (S1 + c1)) - 1/(2 c2)], S1 = sqrt(D^2 + c1^2) (each term of the radial and tangential eigenvalues
   is monotone in r).
2. A = B - r D alpha_p with B = I - r D alpha_rest; Weyl: sigma_min(A) >= r lam_lo - ||B(x)||.
3. ||B(x)|| <= ||B0|| + delta, B0 = I - r D alpha_rest(g) (autodiff), delta = r M_rest rho + 1e-8 (M_rest the ball test's
   Lipschitz envelope of D alpha over the other pieces).
4. |det A| >= sigma_min^2 >= sig^2, sig = r lam_lo - ||B0|| - delta. Faint iff sig > 0 and mu_min sig^2 > 1: every point
   has |mu| < mu_min. With mu_min <= mu_threshold the contract (images with |mu| > 0.1) loses nothing; with mu_min = 0
   nothing is faint. The zero-core class of phase 3 is used in the keep rule unchanged.

Property test (`test_phase6.py faint`; Lenstool-like models: elliptical cored host, 6-12 elliptical cored members with
ra 1e-3 .. 0.3" (10 % with ra > rs), 2-5 cored spherical members, optional zero-core member; cells of side 1e-3 .. 2"
round a random cored centre, 30 % containing it; |det A| of the closed-form model at 231 barycentric points + vertices +
40 points down to 1e-7" from the centre): 200 models, 80,000 cells: **0 points with |mu| >= mu_min** at mu_min 0.1 / 0.3 / 1 (faint cells 7,966 / 10,805 / 14,004, of them 5,563 / 7,556 / 9,980 beside elliptical pieces, 25 / 158 / 452 with side > 0.1"; 2.0 M / 2.7 M / 3.5 M points checked); tightest |det A| / (1/mu_min) 1.13 / 1.09 / 1.31; mu_min = 0: 0 of 80,000 faint (`results/cluster/image_plane/point_solver/phase6/property_faint_core.json`; the first run died at model 141 in XLA compilation, see surprises, and was repeated whole).

Effect (ell_wild_smacs, all 120 problems, K 256): 672 cells discarded in 58 problems, **no change** in overflow (6),
unresolved (3) or peak (402). The faint cells sit at fine levels (s <= 0.125") inside or right beside the tiny cores,
where the kept counts are already small. Cost: about 5x per source at K 256 (a Jacobian of the whole model per tested
cell per level; rough, loaded machine). In the FINISH (token `fc`, on the K_newton final cells only) the same class
is cheap and does help: on ell_members_p6 it clears 7 of 13 unresolved problems (section 3.3).

### 2.2 Emptiness tests for cored pieces (tokens `kc`, `mc`)

`kc` (`core_cut_exclude`, radial): a root x has beta = f_rest(x) - r alpha_p(x); f_rest is within eps_rest of the linear
interpolant of F_i = T_i + r alpha_p(v_i). On the cell |alpha_p| is in [lo, hi]: PIE piece lo = 0, hi = |amp|
min(C_A(q), l(q,0) D/c) (the closed-form C0 of `pie_elliptical`); spherical dPIE |alpha| = |K| [r/(S1+c1) - r/(S2+c2)]
with both terms increasing, lo = |K| [d/(S1(d)+c1) - D/(S2(D)+c2)]+, hi = |K| [D/(S1(D)+c1) - d/(S2(d)+c2)]. Excluded
iff [dist(beta, F) - eps_rest, max |F_i - beta| + eps_rest] misses r [lo, hi].

`mc` (member-centre test for cored elliptical pieces, code 3 of `singular_setup(cored=True)`): with the SIE of the same
centre, q, angle and b = |amp|, alpha_p(x) = b SIE_1(x) - b Delta(x) and |Delta(x)| <= delta(q, |x - c|/c), delta(q, t) >=
sup over |y| >= t of |SIE_1(y) - PIE_1(y)| TABULATED (`pie_lammin.build_delta`: 161 q x 2,548 t nodes 0, 1e-3 .. 1e8 x 361
angles, plus a between-sample arc margin 2 max ||D offset|| t dphi/2, reverse cumulative max, radius and q factors;
delta ~ c/r: 0.095 at t = 10, 1e-3 at t = 1e3 for q = 1, tails decreasing). SIE_1(x) lies on the unit SIE deflection
curve, so the phase-2/3 directional test (and its radial pre-test) applies with the threshold raised by r b delta(q,
d/c), d the distance from the cell to c. A cell touching the core has delta ~ 1 and is never excluded.

Pair C0 (token `pc`): a cored elliptical dPIE is +K PIE(c_s) - K PIE(c_b), c_s < c_b. Each component of PIE(c) has the
sign of x' (y') and a magnitude that decreases with c, so |alpha_pair| <= |K| |PIE(c_s)| <= |K| min(C_A(q), l(q,0) D/c_s)
and the pair's interpolation bound is min(e_s + e_b, 2 x that) (spherical: |alpha| <= |K| D/(S1(D) + c1)).

Property tests (all 0 violations required):

| test | size | result |
|---|---|---|
| `kc` planted roots and dense search (`test_phase6.py cut`) | 120 models, 48,000 planted-root cells (30 % of the roots within 1e-6 .. 1 core of the centre when the cell holds it); dense: per cell a random beta, 4,800 excluded cells searched by 900-start Newton | **0** excluded cells holding the planted root; 34,394 of 48,000 random-beta cells excluded, **0** roots found in the 4,800 searched |
| `mc`, radial and directional, eps_rest without / with `pc` (`test_phase6.py mc`) | 120 models, 48,000 planted-root cells each (47,491 nearest a cored elliptical piece) | **0** excluded cells holding the planted root, both paths, both eps_rest; with random betas near the traced cell 39,234 / 39,308 cells excluded (the test is strong when the source is not there) |
| `pc` interpolation bound (`test_phase6.py pair`) | 300 cored dPIEs (elliptical and spherical, ra 1e-3 .. 1", 10 % ra > rs), 120,000 triangles of side 0.1 .. 1000 small cores | **0** triangles with interpolation error > bound + noise; the pair bound is the tighter one in 33,213; max error / bound 0.87 |

Effect on ell_wild_smacs (all 120, overflow / unresolved / flagged / peak kept (median, p90)):

| configuration | overflow | unres. | flagged | peak (median / p90) | cells discarded by the remedy | lost vs NumPy / silent | wall, load |
|---|---|---|---|---|---|---|---|
| K128 (phase 5) | 21 | 3 | 23 (19.2 %) | 402 (45 / 189) | - | 0 / 0 | 19 s, 2.6 |
| K256 | 6 | 3 | 9 (7.5 %) | 402 (45 / 189) | - | 0 / 0 | 15 s, 5.1 |
| K512 | 0 | 3 | 3 (2.5 %) | 402 (45 / 189) | - | 0 / 0 | 30 s, 4.4 |
| K128 + mc pc kc fk fc (cc512 cr1024) | 14 | 3 | 17 (14.2 %) | 309 (32 / 140) | 446 faint, 1,332 kc | 0 / 0 | 40 s, 3.9 |
| K256 + mc pc kc fk fc (cc512 cr1024) | 4 | 3 | 7 (5.8 %) | 309 (32 / 140) | 446 faint, 1,400 kc | 0 / 0 | 59 s, 3.5 |
| K256 + fk fc (remedy 1 alone) | 6 | 3 | 9 (7.5 %) | 402 | 672 faint | 0 / 0 | 31 s, 4.3 |
| K256 + mc (remedy 2, cored member test) | 4 | 3 | 7 (5.8 %) | 345 (37 / 158) | (in the cut) | 0 / 0 | 55 s, 8.2 |
| K256 + pc kc | 5 | 3 | 8 (6.7 %) | 321 (33 / 141) | 3,521 kc | 0 / 0 | 68 s, 10.7 |
| K512 (cc256 cr512) | 0 | 3 | 3 (2.5 %) | 402 | - | 0 / 0 | 19 s, 10.3 |
| **K512 + pc kc (first freeze)** | 0 | 3 | 3 (2.5 %) | 321 (33 / 141) | 3,523 kc | 0 / 0 | 28 s, 9.9 |

Static cost per source (`results/cluster/image_plane/point_solver/phase6/static_cost.json`, 94 pieces, 9 levels): K128 4,352 evaluation-equivalents
(3,072 search + 1,280 Newton), 385 k per-piece bound evaluations; K256 7,424 / 770 k; K512 13,568 / 1.54 M (x3.1 / x4 over
K128); `kc` with 512 slots adds 4,608 cells and 433 k bound evaluations per source (+28 %); `mc` adds directional tests
on up to 512 cells per level (144 point-triangle distances each); `fk` adds a whole-model Jacobian per tested cell
per level. Rough times on one SMACS model, S 2, load 9-11 (relative only): K128 91 ms/src, K256 93, K512 158,
K512 + mc pc (cc128) 109, K256 + mc pc (cc128) 161, K256 + all five (cc512 cr1024) 489.

**Verdict on the remedies.** Remedies 1 and 2 are sound and tested but are not what fixes these models: the slots are
filled at the coarsest levels by cells near heavy members, which neither a faint class (the cells contain the members'
critical curves) nor an emptiness test (the source genuinely lies within ~b of the rest-image) can remove at 2" cell
size. More slots is the remedy; `pc` + `kc` buy 20 % headroom cheaply; `mc` buys 15 % at a higher cost; `fk` buys no
overflow reduction at a high cost. In the finish, the core faint class (`fc`) is cheap and useful.

## 3. Frozen configurations and validation (part C)

### 3.1 First freeze

Written to the progress file at 17:01 before any validation run, chosen on galaxy, galaxy_subhalo, simple, viz_cluster,
pandora, ell_cluster_tune and ell_wild_smacs only: **`K512_s0.01_ck_kn32_cc256_sr4_cr512_mf0.1_p5_pc_kc_fs512`**
(phase 5 + K 512, directional cut slots 256, radial 512, `pc`, `kc` on up to 512 cells per level). Fallback: the same at
s_stop 0.0025", Newton 64. Why: K 512 is the only setting with 0 overflow on ell_wild_smacs (2.5 % flagged, all
unresolved); `pc` + `kc` lower the peak from 402 to 321 for ~30 % more bound work; tuning sets unchanged (flags 0 / 14 /
0 / 0 / 3 as phase 5, ell_cluster_tune 1, 0 lost).

New sets (`cases_phase6.py`, betas frozen at first build in `results/cluster/image_plane/point_solver/truth/sources/phase6/<set>__sources.json`):
`ell_wild_smacs_p6` (seed 9811, 64 models x 2 sources, the ell_wild_smacs generator unchanged) and `ell_members_p6`
(seed 9812, 64 x 2: the SMACS halos; 20-100 elliptical members; member core r_core* = 0 in 20 % of models else log-U(0.005,
0.2)"; member ellipticity U(0, e_max), e_max U(0, 0.7) per model; sigma*, r_cut* as before).

Truth: oracle where it exists; uncapped NumPy (field-box lattice, with the part-F term) on every flagged problem, up to
60 problems where a phase-6 rule acted, 60 random problems, and every problem of earlier NumPy samples; planted images.

First freeze, every set (`results/cluster/image_plane/point_solver/phase6/validation.log`, `val_<set>__<config>.json`; for NumPy-scored sets "spurious" is "extra vs NumPy"):

| set | problems | in-field images (truth) | lost in field | SILENT | spurious | dup | overflow search / Newton / cut | unresolved | proven-faint (finish) | refused | flagged (rate) | peak kept | fallback: flagged -> still flagged, lost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| galaxy | 60 | 118 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 4 | 0 | 0 (0.0 %) | 18 | - |
| galaxy_subhalo | 60 | 172 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 14 | 4 | 0 | 14 (23.3 %) | 26 | 14 -> 8, lost 0 (silent 0) |
| simple | 82 | 240 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 35 | - |
| viz_cluster | 22 | 77 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 25 | - |
| pandora | 21 | 90 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 3 | 0 | 0 | 3 (14.3 %) | 64 | 3 -> 2, lost 0 (silent 0) |
| field_edge | 40 | 132 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 20 | - |
| galaxy_fresh | 150 | 310 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 6 | 0 | 0 (0.0 %) | 17 | - |
| galaxy_subhalo_fresh | 150 | 451 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 24 | 9 | 0 | 24 (16.0 %) | 27 | 24 -> 8, lost 0 (silent 0) |
| high_mag_pandora | 8 | 54 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 0 | 1 (12.5 %) | 80 | 1 -> 0, lost 0 (silent 0) |
| high_mag_viz | 30 | 81 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 47 | - |
| member_size | 120 | 651 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 23 | 1 | 0 | 23 (19.2 %) | 38 | 23 -> 9, lost 0 (silent 0) |
| member_sweep | 147 | 833 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 16 | 0 | 0 | 16 (10.9 %) | 30 | 16 -> 2, lost 0 (silent 0) |
| open_fold_cluster | 216 | 672 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 8 | 0 | 0 | 8 (3.7 %) | 79 | 8 -> 8, lost 0 (silent 0) |
| open_fold_galaxy | 216 | 520 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 18 | 0 | 0 | 18 (8.3 %) | 41 | 18 -> 8, lost 0 (silent 0) |
| simple_fresh | 40 | 122 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 40 | - |
| smooth_control | 60 | 130 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 16 | - |
| two_plane | 30 | 0 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 30 | 30 (100.0 %) | 0 | - |
| viz_cluster_fresh | 20 | 70 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 27 | - |
| ell_cluster_unseen | 64 | 112 (oracle; NumPy 64 pr. / 112 img: lost 0, silent 0, extra 0) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 33 | - |
| ell_open_fold | 216 | 552 (oracle; NumPy 216 pr. / 552 img: lost 0, silent 0, extra 0) | 0 | **0** | 0 | 0 | 0 / 2 / 0 | 14 | 0 | 0 | 14 (6.5 %) | 86 | 14 -> 8, lost 0 (silent 0) |
| wild_galaxy | 1200 | 579 (NumPy, 288 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 28 | 47 | 0 | 28 (2.3 %) | 75 | 28 -> 4, lost 0 (silent 0) |
| wild_cluster | 400 | 664 (NumPy, 214 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 34 | - |
| wild_pandora | 700 | 717 (NumPy, 252 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 35 | 24 | 0 | 35 (5.0 %) | 99 | 35 -> 14, lost 0 (silent 0) |
| wild_galaxy_p4 | 600 | 457 (NumPy, 219 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 16 | 20 | 0 | 16 (2.7 %) | 64 | 16 -> 2, lost 0 (silent 0) |
| wild_cluster_p4 | 200 | 535 (NumPy, 173 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 32 | - |
| wild_pandora_p4 | 350 | 457 (NumPy, 202 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 15 | 12 | 0 | 15 (4.3 %) | 72 | 15 -> 7, lost 0 (silent 0) |
| ell_wild_smacs_p6 | 128 | 327 (NumPy, 96 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 3 | 0 | 0 | 3 (2.3 %) | 294 | 3 -> 0, lost 0 (silent 0) |
| ell_members_p6 | 128 | 485 (NumPy, 90 problems) | 0 | **0** | 0 | - | 0 / 4 / 5 | 13 | 3 | 0 | 19 (14.8 %) | 486 | 19 -> 8, lost 0 (silent 0) |
| **total** | 5458 | 9608 | 0 | **0** | | | 10 | 231 | | 30 | 267 | | |

Planted-image check, first freeze (`run_phase6.py planted`; shares only the deflection code; per problem up to 8 plants:
uniform, near a profile centre, beside the critical curve, INSIDE a random member core, BESIDE it (1-30 cores), beside a
zero-core centre (1e-3 .. 0.3 b), the last three chosen with |mu| in (0.1, 0.3] when possible, "_above" = smallest
|mu| > 0.1 available; an image counts as returned within max(1e-6", 1e-7 (1 + |mu|))):

| set | problems | planted | |mu| > 0.1 in field | of which |mu| in (0.1, 0.3] | lost | SILENT | by kind (bright / lost / silent) |
|---|---|---|---|---|---|---|---|
| ell_members_p6 | 128 | 595 | 593 | 124 | 0 | **0** | uniform 128/0/0; near_centre 127/0/0; near_critical 114/0/0; core_in_above 53/0/0; core_beside_above 48/0/0; core_beside 80/0/0; zero_beside 28/0/0; core_in 15/0/0 |
| ell_wild_smacs | 120 | 528 | 526 | 108 | 0 | **0** | uniform 119/0/0; near_centre 119/0/0; near_critical 115/0/0; core_in 21/0/0; core_beside 83/0/0; core_in_above 32/0/0; core_beside_above 37/0/0 |
| ell_wild_smacs_p6 | 128 | 551 | 548 | 122 | 0 | **0** | uniform 128/0/0; near_centre 125/0/0; near_critical 110/0/0; core_in_above 28/0/0; core_beside_above 38/0/0; core_in 29/0/0; core_beside 90/0/0 |
| wild_cluster | 300 | 1500 | 1500 | 19 | 0 | **0** | uniform 300/0/0; near_centre 300/0/0; near_critical 300/0/0; core_in_above 283/0/0; core_beside_above 299/0/0; core_in 17/0/0; core_beside 1/0/0 |
| wild_cluster_p4 | 200 | 1000 | 1000 | 10 | 0 | **0** | uniform 200/0/0; near_centre 200/0/0; near_critical 200/0/0; core_in_above 191/0/0; core_beside_above 199/0/0; core_in 9/0/0; core_beside 1/0/0 |
| wild_galaxy | 300 | 1200 | 1170 | 408 | 0 | **0** | uniform 300/0/0; near_centre 270/0/0; near_critical 300/0/0; zero_beside 300/0/0 |
| wild_galaxy_p4 | 300 | 1200 | 1164 | 408 | 0 | **0** | uniform 300/0/0; near_centre 264/0/0; near_critical 300/0/0; zero_beside 300/0/0 |
| wild_pandora | 300 | 1140 | 1093 | 244 | 37 | **0** | uniform 300/0/0; near_centre 270/0/0; near_critical 283/0/0; zero_beside 240/37/0 |
| wild_pandora_p4 | 300 | 1159 | 1107 | 261 | 48 | **0** | uniform 300/0/0; near_centre 263/0/0; near_critical 285/0/0; zero_beside 259/48/0 |

Every loss (85, all on Pandora-like wild sets, all faint plants beside zero-core members with |mu| 0.13-0.24) is in a
flagged solve. 8,701 bright plants in all, 1,704 of them with |mu| in (0.1, 0.3]; 678 plants inside a cored member's core
(91 with |mu| in (0.1, 0.3]) and 876 beside one (1-30 cores); 0 silent.

### 3.2 The first freeze fails on ell_members_p6

128 problems, **0 lost, 0 silent** (NumPy on 90 problems incl. all 19 flagged, 485 images), but **19 flagged (14.8 %)**:
Newton overflow 4 (41-45 cells need Newton, 32 slots), cut-slot overflow 5 (models with 68-84 zero-core members: 331-416
directional candidates for 256 slots), unresolved 13 (mostly 55-96 heavy members with cores 0.007-0.015"); search
overflow 0, but peak kept 486 of 512. The fallback clears 11 of the 19, 0 lost. On ell_wild_smacs_p6 (fresh draws of
the tuning generator) it is fine: 3 of 128 flagged (2.3 %, unresolved), fallback clears all 3.

Post-hoc on those 19 problems (tuning on a now-seen set; not a validation): + `fc` 12 flagged; kn64 + cc512 4 cut overflow
left (the radial slots, 512, were also exceeded) and 17 flagged; kn64 + cc512 + `fc` 10. Hence:

### 3.3 Second freeze (phase 6b)

Written at 18:30, chosen on the tuning sets plus the now-seen ell_members_p6:
**`K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co`** = first freeze + Newton on 64 slots + directional
cut slots 512 / radial 1024 + the core faint class in the finish (`fc`) + a full cut-slot set no longer raises the flag
(`co`; sound: a cell the cut test did not reach stays kept and is counted by the search slots). Fallback
`K1024_s0.0025_ck_kn64_cc512_sr4_cr2048_mf0.1_p5_pc_kc_fs1024_fc_co`. Tuning: flags unchanged on the 5 tuning sets,
ell_cluster_tune 1, ell_wild_smacs 3 / 120; ell_members_p6 6 / 128 (4.7 %), peak 451, 0 lost vs NumPy. Validated on every
set again and on a fresh set `ell_members_p6b` (seed 9813, same generator, built after this freeze):

`results/cluster/image_plane/point_solver/phase6/validation_6b.log`:

| set | problems | in-field images (truth) | lost in field | SILENT | spurious | dup | overflow search / Newton / cut | unresolved | proven-faint (finish) | refused | flagged (rate) | peak kept | fallback: flagged -> still flagged, lost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ell_members_p6b | 128 | 391 (NumPy, 92 problems) | 0 | **0** | 0 | - | 2 / 0 / 0 | 13 | 7 | 0 | 15 (11.7 %) | 1168 | 15 -> 2, lost 0 (silent 0) |
| ell_wild_smacs_p6 | 128 | 327 (NumPy, 96 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 3 | 0 | 0 | 3 (2.3 %) | 294 | 3 -> 0, lost 0 (silent 0) |
| ell_cluster_unseen | 64 | 112 (oracle; NumPy 64 pr. / 112 img: lost 0, silent 0, extra 0) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 33 | - |
| ell_open_fold | 216 | 552 (oracle; NumPy 216 pr. / 552 img: lost 0, silent 0, extra 0) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 14 | 0 | 0 | 14 (6.5 %) | 86 | 14 -> 8, lost 0 (silent 0) |
| wild_galaxy | 1200 | 579 (NumPy, 288 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 28 | 47 | 0 | 28 (2.3 %) | 75 | 28 -> 4, lost 0 (silent 0) |
| wild_cluster | 400 | 664 (NumPy, 214 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 34 | - |
| wild_pandora | 700 | 717 (NumPy, 252 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 35 | 24 | 0 | 35 (5.0 %) | 99 | 35 -> 14, lost 0 (silent 0) |
| wild_galaxy_p4 | 600 | 457 (NumPy, 219 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 16 | 20 | 0 | 16 (2.7 %) | 64 | 16 -> 2, lost 0 (silent 0) |
| wild_cluster_p4 | 200 | 535 (NumPy, 173 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 32 | - |
| wild_pandora_p4 | 350 | 457 (NumPy, 202 problems) | 0 | **0** | 0 | - | 0 / 0 / 0 | 15 | 12 | 0 | 15 (4.3 %) | 72 | 15 -> 7, lost 0 (silent 0) |
| galaxy | 60 | 118 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 4 | 0 | 0 (0.0 %) | 18 | - |
| galaxy_subhalo | 60 | 172 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 14 | 4 | 0 | 14 (23.3 %) | 26 | 14 -> 8, lost 0 (silent 0) |
| simple | 82 | 240 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 35 | - |
| viz_cluster | 22 | 77 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 25 | - |
| pandora | 21 | 90 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 3 | 0 | 0 | 3 (14.3 %) | 64 | 3 -> 2, lost 0 (silent 0) |
| field_edge | 40 | 132 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 20 | - |
| galaxy_fresh | 150 | 310 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 6 | 0 | 0 (0.0 %) | 17 | - |
| galaxy_subhalo_fresh | 150 | 451 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 24 | 9 | 0 | 24 (16.0 %) | 27 | 24 -> 8, lost 0 (silent 0) |
| high_mag_pandora | 8 | 54 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 0 | 1 (12.5 %) | 80 | 1 -> 0, lost 0 (silent 0) |
| high_mag_viz | 30 | 81 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 47 | - |
| member_size | 120 | 651 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 23 | 1 | 0 | 23 (19.2 %) | 38 | 23 -> 9, lost 0 (silent 0) |
| member_sweep | 147 | 833 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 16 | 0 | 0 | 16 (10.9 %) | 30 | 16 -> 2, lost 0 (silent 0) |
| open_fold_cluster | 216 | 672 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 8 | 0 | 0 | 8 (3.7 %) | 79 | 8 -> 8, lost 0 (silent 0) |
| open_fold_galaxy | 216 | 520 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 18 | 0 | 0 | 18 (8.3 %) | 41 | 18 -> 8, lost 0 (silent 0) |
| simple_fresh | 40 | 122 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 40 | - |
| smooth_control | 60 | 130 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 16 | - |
| two_plane | 30 | 0 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 30 | 30 (100.0 %) | 0 | - |
| viz_cluster_fresh | 20 | 70 (oracle) | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 0 (0.0 %) | 27 | - |
| **total** | 5458 | 9514 | 0 | **0** | | | 2 | 231 | | 30 | 263 | | |

On every set but the fresh one the second freeze gives the same flags as the first (the core faint class finds nothing
to clear outside the Lenstool-like sets, and no cut-slot set overflowed). **On the fresh ell_members_p6b it flags 11.7 %**
(2 search overflows from one model with 84 members of core 0.197" and sigma* 435, peak 1,168; 13 unresolved, 11 of them
in models with >= 60 members), 0 lost; the fallback (K 1024, two more levels) clears 13 of the 15.

Planted check of the second freeze on ell_members_p6b: 128 problems, 594 plants with |mu| > 0.1 in the field (127 with
|mu| in (0.1, 0.3]; 74 inside member cores, 128 beside one, 28 beside zero-core members), 1 lost (a zero-core-beside
plant, in a flagged solve), **0 silent**; 132 plant solves flagged.

## 4. What the library solver does on these lenses (part D)

The library-equivalent triangle solver (run_validation's `tri_prod` 1.0" / `tri_fine` 0.25"; the library's elliptical
dPIE as it is), scored one-to-one at 0.01" against the oracle (problems with oracle truth):

| set | oracle images | lost at 1.0" (problems) | lost at 0.25" (problems) | |mu| of lost images | NaN-related |
|---|---|---|---|---|---|
| ell_cluster_unseen | 112 | 6 (3) | 2 (1) | 1.7-78 (median 3.2) / 75-78 | 0 |
| ell_wild_smacs (oracle part, 40 problems) | 130 | 7 (5) | 2 (1) | 0.41-25 (median 1.0) / 25 | 0 |
| ell_open_fold | 552 | 56 (28) | 30 (15) | 13-531 (median 103) / 45-531 | 0 |

No spurious images, no duplicates. NaN-related: no lost image has a non-finite library deflection anywhere on a 21 x 21
grid of +-0.5" around it, so none of these losses is the library NaN defect (the NaN points are isolated and the
lattice does not hit them). On the SMACS-like models 5 of the 7 production-scale losses are FAINT member-perturbed images
(|mu| 0.41-1.5, 0.3-1.3" from a member centre); the other 2 are a close pair 0.23" apart (|mu| 25). The certified solver
loses none of them (it returns all 127 in-field oracle images of that subset in every configuration).

## 5. Timings (part E)

One block, 2026-11-30 19:55-20:20 (`scripts/cluster/image_plane/point_solver/time_phase6.py`, the pattern of time_phase4; `results/cluster/image_plane/point_solver/phase6/timing_phase6.json`
and `timing.log`), fp64 CPU, warm, 5 warm-ups + median of 20 synchronised calls, library on the bf4d9552 snapshot.
**Loads: before every item 1.2-1.9 (rule < 2 met), after 1.2-3.6 (rule < 4 met).** Frozen = the second freeze
(`K512_..._kn64_cc512_..._cr1024_..._pc_kc_fs512_fc_co`); phase 5 = `K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5`.
Per source, ms, one source / all S sources of the model:

| case (S) | certified, frozen (phase 6) | certified, phase 5 | library 1.0" (galaxy 0.2") | library 0.25" (galaxy 0.05") |
|---|---|---|---|---|
| galaxy (60) | 30.5 / 17.7 | 8.7 / 2.95 | 1.07 / 0.34 | 2.38 / 0.93 |
| viz_cluster (2) | 32.5 / 23.6 | 10.5 / 8.1 | 5.8 / 3.5 | 32.0 / 23.0 |
| Pandora, 191 dPIEs (7) | 165 / 129 | 76 / 25.8 | 29.3 / 24.6 | 277 / 63.6 |
| ell_cluster_unseen m00, 16 profiles (2) | 79.7 / 53.7 | 22.9 / 18.5 | 6.9 / 4.3 | 45.6 / 24.5 |
| SMACS-like m33, 47 elliptical dPIEs (2) | 83.6 / 60.1 | 33.8 / 21.7 | 65.5 / 38.1 | 294 / 238 |

Compile (first call): frozen 3.3-12.5 s, phase 5 1.8-7.2 s, library 1.7-7.6 s (galaxy, viz, unseen) and 34-107 s
(Pandora, SMACS).

Ratios with all sources: the frozen configuration costs 2.8-3.0x phase 5 on the cluster cases and 5-6x on the galaxy
and Pandora (K 512 slots times 191 profiles of bounds; the galaxy never uses more than 26). Against the library: 1.6x the
production solver and 0.25x the fine one on the SMACS-like model (the library's cost grows with the 94 pieces it traces at
every lattice vertex), 1.0x the fine solver on viz_cluster, 2.0x on Pandora, 2.2x on the elliptical cluster; 50x the
production solver on the galaxy. The galaxy and Pandora penalties are the cost of one K for every scale; K by scale
(galaxy 128) would remove the galaxy one.

## 6. Part F: the input-rounding term in the NumPy reference

`solver_certified.CertConfig(input_noise=True)` (now the default; False = phase 5): the ball test's point noise at x0 and
the FD-Jacobian noise include r sum_p L_up_p(|x0 - c_p| - shrink) 8 eps (|x0| + |c_p| + shrink) for the bounds.py
families (`LensBoundSet.input_noise`; the elliptical pieces already carried it). On the five tuning sets, without vs
with: galaxy 60 problems / 123 certified roots, galaxy_subhalo 60 / 180, simple 82 / 240, viz_cluster 22 / 77, Pandora
21 / 93: **0 differences** in root sets (max shift 0.0), in unresolved counts and in the number of certified balls
(`results/cluster/image_plane/point_solver/phase6/partf_*.json`). (Run on bf4d9552 before the library moved.)

## 7. Surprises

1. The stated cause was wrong (section 1): coarse cells near heavy members, not small cells near tiny cores.
2. The synthetic SMACS member prior is heavy: sigma* U(50, 500) km/s for all 40 members at L* gives b0 up to ~10";
   the overflowing draws have member b0 median 2-3". Real Lenstool potfiles rarely put sigma* near 500 km/s.
3. The shared library checkouts moved under the run at 16:53 (see provenance); `simple` and `viz_cluster` cannot be
   built from the current autolens_profiling main (`_datasets.simple_model` removed in 16dde88a).
4. Two runs died in XLA compilation (segfault in libgcc_s; abort): sets whose every model has a different structure
   compile once per model, and the executables exhausted the process's memory maps (vm.max_map_count 65530; "LLVM
   compilation error: Cannot allocate memory"). Fixed in the harness with jax.clear_caches() every 12 models. A fitting
   run (one structure) does not hit this; a pipeline over many model structures in one process would.
5. Plants beside zero-core centres with |mu| 0.1-0.3 flag often (wild_galaxy: 301 of 1,170 plant solves flagged, all
   images returned): faint images next to an isothermal centre are where the ball test fails; the flag is correct but
   the rate on such sources is high.

## 8. Not done or not proven

- **No static default meets "rarely flags" on the member-varied Lenstool family.** Second freeze on the fresh
  ell_members_p6b: 11.7 % flagged (2 search overflow, 13 unresolved), 0 lost; its fallback (K 1024, two more levels)
  brings that to 1.6 %. What I would ship as the cluster default: the second freeze plus an automatic re-solve of flagged
  problems with the fallback configuration (only flagged problems pay), and report the flag only if the fallback still
  flags. That two-stage default has NOT been frozen and validated as such on a fresh set; the fallback numbers above are
  its evidence.
- The faint-in-keep remedy (`fk`) is implemented and property-tested but not adopted (no effect on the overflow, ~5x
  cost); `mc` likewise (small effect, cost). Both stay as options.
- Oracle truth for the new sets: none (laptop budget); NumPy on 90-96 problems per new set (every flagged problem, up
  to 60 where a phase-6 rule acted, 60 random) plus planted images.
- The tables (lambda_min, |SIE - PIE|) are sampled with safety factors, as every table of this project; no interval
  arithmetic.
- The galaxy-scale cost of K 512: the frozen configuration is one name for every set, so galaxy problems also carry
  512 slots although their peak is 26; choosing K by scale (galaxy 128, cluster 512) is the obvious split, not done.
- The member generator of ell_wild_smacs (sigma* U(50, 500) for 40 members) is heavier than typical Lenstool
  catalogues; I did not build a "realistic member" set (sigma* ~ 150-250 km/s), which would likely pass easily.
- Elliptical NFW: still not supported.
