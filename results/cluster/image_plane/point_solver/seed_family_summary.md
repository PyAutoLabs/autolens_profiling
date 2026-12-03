# Seed, polish, account: Fast and Adaptive tiers (prototype results, 2026-11-28)

Code: `scripts/cluster/image_plane/point_solver/prototype/solver_seed.py` (the solver family), `scripts/cluster/image_plane/point_solver/run_seed.py` (stages A, A2, B, C, final, and
the per-root diagnosis), `scripts/cluster/image_plane/point_solver/score_generic.py` (one-to-one Hungarian scoring, shared),
`scripts/cluster/image_plane/point_solver/seed_report.py` and `scripts/cluster/image_plane/point_solver/seed_summary.py` (tables), `scripts/cluster/image_plane/point_solver/triangle_check.py`
(library-equivalent triangle scored the same way, for Pandora, whose baseline was not in `results/cluster/image_plane/point_solver/scores`).
Raw rows: `results/cluster/image_plane/point_solver/seed_runs/*.jsonl` (one line per config), `results/cluster/image_plane/point_solver/seed_runs/final__*.json`, full
per-problem scores `results/cluster/image_plane/point_solver/scores/<case>__S_*.json`.

## Test sets and how far they go

| case | problems | lens models | oracle roots with abs(mu) > 0.1 |
|---|---|---|---|
| galaxy | 60 | 1 | 118 |
| galaxy_subhalo | 60 | 60 | 172 |
| simple | 82 (truth + 20 prior + 20 stress draws, 2 sources) | 41 | 240 |
| viz_cluster | 22 (truth + 10 prior draws, 2 sources) | 11 | 77 |
| pandora | 21 (7 families + 14 random sources) | 1 | 90 |

697 roots in total. Zero misses over 697 correlated images bounds the miss rate only below about
3/697 = 4e-3 per image (rule of three), not the plan's 1e-3. **The settings below were selected on these same
five sets.** The only out-of-sample check is the three lattice offsets: (0,0), (0.5,0.5) and (0.31,0.73) in
units of h. They are not validation on new models. Truth is the cached oracle; nothing was recomputed.

Cost unit: JAX-equivalent deflection evaluations. A value costs 1 and a value plus Jacobian costs 3 (forward
mode); the NumPy prototype uses central differences (5) but reports the JAX figure. Seeds are paid once per lens
model and shared by its sources (exact rescaling for one lens plane, checked at a probe point). Newton is fixed
iteration: every candidate slot is counted for every iteration (static-shape cost), even if it converged
earlier.

## What the stages showed

- **Stage A** (K = 500, 40 iterations; rules i/ii/iii x rings x critical seeds x 3 spacings; `A__*.jsonl`,
  Pandora pruned in `A2__pandora*`). Without rings, every rule loses images on galaxy_subhalo (14-66/172),
  simple (1-6/240), viz_cluster (1-26/77) and Pandora (1-17/90). Rule (i), the library's containment test, is
  the worst: galaxy 10/8/3 lost at h = 0.4/0.2/0.1 (8 at h = 0.2 is the library A0_s0.2 number exactly).
  **Rings around profile centres remove almost every miss**: with 4x8 rings at h = 2" every rule gives 0
  lost on simple, viz_cluster and Pandora. Critical-curve seeds help only without rings (1-12 fewer misses)
  and cost 3x the lattice; they are not needed once rings are on. Pandora rule (iii) was not completed
  (too slow at K = 500, 40 iterations: about 30 candidates x 191 profiles).
- **Ring placement matters.** The first ring layout (geometric radii from 0.1 s out to max(2 s, h)) lost 2-4
  galaxy_subhalo images at h <= 0.2. More rings did not fix it monotonically (4x12 lost more than 3x8). The
  misses are image triplets 0.02-0.03" from a 0.02" zero-core subhalo, with basins smaller than the ring
  spacing. Fixed with **bridged rings**: n_r rings in [fmin s, 2 s], then rings at radius ratio 2 out to 1.5 h.
- **Stage B / C** (cost). The cheapest zero-miss settings use rule (i) on the lattice (no lattice Jacobian, so
  1 evaluation per lattice point) plus bridged 3x8 rings with rule (ii) at c = 1. Five iterations lose 1-2
  roots (galaxy_subhalo, simple at h = 4); 8 iterations are the minimum with zero misses; 10 is proposed for
  margin. K = 20 also gave zero misses but overflowed by up to 185 candidates on the clusters, so those runs
  were lucky. K = 100 never overflowed at h = 2 (max 62 candidates on Pandora). A lattice-difference Jacobian
  (rule ii "L") is unreliable at coarse h (viz h = 4: 21/77 lost). c = 2 costs 2-4x more Newton work for no gain.
- **Lucky alignments seen (not used):** viz_cluster h = 4 rule (ii) without rings gave 0/77 while h = 2 gave
  8/77; Pandora with rings gave 0/90 at h = 2 and 4 but 1/90 at h = 1. Losses are not monotonic in h.

## Proposed settings

| | Fast | Adaptive |
|---|---|---|
| lattice | h = 0.8" (galaxy, 7" field) | h = 0.8" galaxy, 2.0" clusters (100-120" fields) |
| lattice candidates | rule (ii): linearised root within 1 x h (Jacobian at lattice, 3 evals/pt) | rule (i): triangle containment, affine root as seed (1 eval/pt) |
| rings | none | bridged 3x8 around every non-shear profile: 3 rings in [0.25 s, 2 s] + ratio-2 rings to 1.5 h; rule (ii), c = 1 |
| cap K, Newton iterations | 20, 10 | 100, 10 |
| accept / dedup / mu cut | abs(r) < 1e-8", correction < 1e-7"; 1e-6"; abs(mu) > 0.1 | same |
| call sites (compile proxy) | 2 with fori_loop (table, Newton) | 3 (table, initial eval of triangle seeds, Newton); 12 unrolled |

Scale s per profile: `einstein_radius`; else dPIE `b0` capped at `rs`; else a core radius; else the fallback
s = h (used for the NFW halo). Profiles with s > 10 h are left to the lattice (BCG-scale halos at small h).

### Results at three lattice offsets (lost / roots)

| case | Fast | Adaptive | seed evals/model (Adaptive) | Newton evals/src (Adaptive) | per source, one source per model (Adaptive) | triangle, library-equivalent (lost, evals/problem) |
|---|---|---|---|---|---|---|
| galaxy | 0, 0, **1**/118 | 0, 0, 0/118 | 153 | 366-369 | ~520 (Fast: 243 + 224 = 467) | s0.05: 0/118, 54,218; s0.2: 8/118, 2,968 |
| galaxy_subhalo | 39, 38, 37/172 | 0, 0, 0/172 | 318 | 670-678 | ~990 | best s0.05 D1: 13/172, 54,665 |
| simple | not run | 0, 0, 0/240 | 4,738 | 358-360 | 5,100 (2 sources/model: 2,727 each) | s0.5: 0/240, 76,303; s1: 1/240, 19,667 |
| viz_cluster | not run | 0, 0, 0/77 | 4,722 | 448-455 | 5,170 (2,809 each with 2 sources) | s0.1 D1: 0/77, 2,832,459; s1: 11/77, 19,937 |
| pandora | not run | 0, 0, 0/90 | 29,185 | 991-994 | 5,163 with 7 sources/model; 2,384 over all 21 | s1 (own run, `triangle_check__pandora.json`): 9/90, 28,450 |

Spurious, unmatched_real and duplicates are 0 in every final run (both settings, all offsets).
Overflow never fired. Parity sum: 2/60 (galaxy), 3/60 (galaxy_subhalo) and 2/21 (Pandora) problems differ
from the oracle's sum over all accepted roots, all with no lost root. Each differs by 1. In the galaxy src057
case inspected, the oracle lists a demagnified saddle (mu = -0.012) 0.02" from the singular isothermal centre,
which the solver does not seek. The other cases were not traced. Pandora point_6 has unstable truth. **The
parity alarm needs the plan's singular-centre correction before it can flag single lost images.**

Against the triangle solver, at equal or better loss:
- galaxy: Fast/Adaptive ~470-520 evaluations per source vs 54k (s0.05), **~100x** fewer.
- galaxy_subhalo: Adaptive 0 lost at ~1k vs the triangle's best 13 lost at 55k.
- simple: 0 lost at ~2.7-5.1k vs 76k (s0.5), **15-28x**.
- viz_cluster: 0 lost at ~2.8-5.2k vs 2.8M (s0.1 D1), **~550-1000x**.
- Pandora: 0 lost at ~2.4-5.2k vs 9 lost at 28k (s1).

Ring seeds dominate the Pandora table: 8,488 ring points across 190 members, against 3,721 lattice points.
Cost grows with the number of profiles. Triangle numbers are NumPy counts with no Jacobian at step 0, so they are
comparable with the JAX-equivalent figures for the lattice part.

**Fast vs Adaptive.** Lattice-only Fast cannot see a subhalo smaller than the lattice: 37-39/172 lost (diagnosis
below). Adaptive at h = 0.8" on galaxy-scale lenses costs only ~1.1x Fast on `galaxy` and has no misses on
either set. So the honest proposal is that Fast and Adaptive differ only in the ring switch. Fast is safe only for
smooth single lenses, and even there it loses 1/118 at one offset.

## Every remaining lost root

Adaptive: none, at any offset, in any case.

Fast, galaxy, offset (0.31, 0.73), 1 root: `galaxy/src021` (-0.213, -0.003), mu -0.16, 0.21" from the
isothermal centre. A demagnified inner image. 3 of 29 lattice points within 3h converge to it, but all have
linearised displacement 1.17 h > c h, so **the selection rule excluded them**. Lattice-alignment dependent:
found at the other two offsets.

Fast, galaxy_subhalo: 39 / 38 / 37 roots at the three offsets. Median distance to the subhalo centre 0.06"
(max 0.18"), median abs(mu) ~0.95. Diagnoses at offset (0,0) / (0.5,0.5) / (0.31,0.73):
- no seed within 3 spacings converges (basin smaller than the 0.8" spacing; the subhalo is invisible to
  the lattice): 18 / 12 / 17;
- reached only with 200 iterations (Newton from a lattice seed crawls through the subhalo's field): 11 / 17 / 13;
- a nearby seed converges but the selection rule excluded it: 7 / 7 / 6;
- iteration limit at round-off: within 1e-5" of the root after 10 iterations but abs(r) 2e-8 to 1e-5" > 1e-8":
  3 / 2 / 1.

The one-line diagnosis of each of these 114 roots is in the appendix.

## unmatched_real (roots the oracle may have missed)

None in any final run. The 23 seen in an early Pandora test came from a problem/truth mismatch: random
betas differ between k = 1 and k = 2, and the truth file held 14 problems while it was still being written.
`run_seed.py` now skips any problem whose beta differs from its truth record. In stages A-C, `unmatched_real`
was 0 in every row.

## Caveats

- Settings were tuned and reported on the same sets (see top). The three-offset test is the only robustness check.
- No targeted sets yet (member swept across a cell, caustic-adjacent sources, field-edge images, two planes).
  The rings assume one lens plane for seed sharing; the rescale check raises otherwise.
- FD Jacobian (step 1e-5") in NumPy; the acceptance test is the plan's. Newton freezes points at round-off for
  NumPy speed only; the reported cost is the fixed-iteration cost.
- Stage C config names for rule (i) omitted `c` (two rows share a name; the stored `config` field is right).
  Fixed in `SeedConfig.label` afterwards.
- Wall times were noisy (up to 9 Python jobs on the machine) and are not used.

## Appendix: generated tables (`python scripts/seed_summary.py`)

### Proposed settings, every case, three lattice offsets

Cost in JAX-equivalent deflection evaluations (value 1, value + Jacobian 3). seed/model is paid once per lens model; amort/src = seed/model x models / sources + Newton/src.

| case | setting | offset | lost/roots | spurious | unmatched_real | dup | parity bad | seed pts/model | seed evals/model | Newton pt-iters/src | Newton evals/src | amort evals/src | cand mean (max) | overflow max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| galaxy | Adaptive | 0,0 | 0/118 | 0 | 0 | 0 | 2/60 | 105 | 153 | 120 | 369 | 372 | 12.0 (24) | 0 |
| galaxy | Adaptive | 0.31,0.73 | 0/118 | 0 | 0 | 0 | 2/60 | 105 | 153 | 119 | 366 | 368 | 11.9 (23) | 0 |
| galaxy | Adaptive | 0.5,0.5 | 0/118 | 0 | 0 | 0 | 2/60 | 105 | 153 | 119 | 365 | 368 | 11.9 (22) | 0 |
| galaxy | Fast | 0,0 | 0/118 | 0 | 0 | 0 | 0/60 | 81 | 243 | 75 | 224 | 228 | 7.5 (18) | 0 |
| galaxy | Fast | 0.31,0.73 | 1/118 | 0 | 0 | 0 | 4/60 | 81 | 243 | 73 | 220 | 224 | 7.3 (16) | 0 |
| galaxy | Fast | 0.5,0.5 | 0/118 | 0 | 0 | 0 | 3/60 | 81 | 243 | 70 | 209 | 213 | 7.0 (16) | 0 |
| galaxy_subhalo | Adaptive | 0,0 | 0/172 | 0 | 0 | 0 | 3/60 | 160 | 318 | 223 | 678 | 996 | 22.3 (37) | 0 |
| galaxy_subhalo | Adaptive | 0.31,0.73 | 0/172 | 0 | 0 | 0 | 3/60 | 160 | 318 | 221 | 670 | 988 | 22.1 (37) | 0 |
| galaxy_subhalo | Adaptive | 0.5,0.5 | 0/172 | 0 | 0 | 0 | 3/60 | 160 | 318 | 222 | 674 | 992 | 22.2 (39) | 0 |
| galaxy_subhalo | Fast | 0,0 | 39/172 | 0 | 0 | 0 | 31/60 | 81 | 243 | 81 | 244 | 487 | 8.1 (20) | 0 |
| galaxy_subhalo | Fast | 0.31,0.73 | 37/172 | 0 | 0 | 0 | 30/60 | 81 | 243 | 78 | 235 | 478 | 7.8 (17) | 0 |
| galaxy_subhalo | Fast | 0.5,0.5 | 38/172 | 0 | 0 | 0 | 30/60 | 81 | 243 | 73 | 220 | 463 | 7.3 (16) | 0 |
| simple | Adaptive | 0,0 | 0/240 | 0 | 0 | 0 | 0/82 | 3313 | 4738 | 116 | 358 | 2726 | 11.6 (27) | 0 |
| simple | Adaptive | 0.31,0.73 | 0/240 | 0 | 0 | 0 | 0/82 | 3313 | 4738 | 117 | 360 | 2729 | 11.7 (29) | 0 |
| simple | Adaptive | 0.5,0.5 | 0/240 | 0 | 0 | 0 | 0/82 | 3313 | 4738 | 117 | 358 | 2727 | 11.7 (26) | 0 |
| viz_cluster | Adaptive | 0,0 | 0/77 | 0 | 0 | 0 | 0/22 | 3308 | 4722 | 145 | 448 | 2809 | 14.5 (29) | 0 |
| viz_cluster | Adaptive | 0.31,0.73 | 0/77 | 0 | 0 | 0 | 0/22 | 3308 | 4722 | 148 | 455 | 2816 | 14.8 (29) | 0 |
| viz_cluster | Adaptive | 0.5,0.5 | 0/77 | 0 | 0 | 0 | 0/22 | 3308 | 4722 | 147 | 452 | 2813 | 14.7 (29) | 0 |
| pandora | Adaptive | 0,0 | 0/90 | 0 | 0 | 0 | 2/21 | 12209 | 29185 | 326 | 994 | 2384 | 32.6 (62) | 0 |
| pandora | Adaptive | 0.31,0.73 | 0/90 | 0 | 0 | 0 | 2/21 | 12209 | 29185 | 325 | 991 | 2381 | 32.5 (62) | 0 |
| pandora | Adaptive | 0.5,0.5 | 0/90 | 0 | 0 | 0 | 2/21 | 12209 | 29185 | 326 | 994 | 2384 | 32.6 (62) | 0 |

### Triangle baseline (library-equivalent A0, nd1, r0; NumPy evaluation counts per problem)

| case | config | lost/roots | spurious | dup | evals/problem (step0 + later + finish) |
|---|---|---|---|---|---|
| galaxy | A0_s0.05_nd1_r0_D0 | 0/118 | 0 | 0 | 54218 |
| galaxy | A0_s0.05_nd1_r0_D1 | 0/118 | 0 | 0 | 54522 |
| galaxy | A0_s0.1_nd1_r0_D0 | 2/118 | 0 | 0 | 14290 |
| galaxy | A0_s0.1_nd1_r0_D1 | 2/118 | 0 | 0 | 14588 |
| galaxy | A0_s0.2_nd1_r0_D0 | 8/118 | 0 | 0 | 2968 |
| galaxy | A0_s0.2_nd1_r0_D1 | 8/118 | 0 | 0 | 3257 |
| galaxy_subhalo | A0_s0.05_nd1_r0_D0 | 18/172 | 0 | 1 | 54347 |
| galaxy_subhalo | A0_s0.05_nd1_r0_D1 | 13/172 | 0 | 1 | 54665 |
| galaxy_subhalo | A0_s0.1_nd1_r0_D0 | 32/172 | 0 | 0 | 14374 |
| galaxy_subhalo | A0_s0.1_nd1_r0_D1 | 27/172 | 0 | 0 | 14673 |
| galaxy_subhalo | A0_s0.2_nd1_r0_D0 | 43/172 | 0 | 0 | 3051 |
| galaxy_subhalo | A0_s0.2_nd1_r0_D1 | 36/172 | 0 | 0 | 3344 |
| simple | A0_s0.1_nd1_r0_D0 | 0/240 | 0 | 0 | 2831868 |
| simple | A0_s0.1_nd1_r0_D1 | 0/240 | 0 | 0 | 2831936 |
| simple | A0_s0.25_nd1_r0_D0 | 0/240 | 0 | 0 | 307235 |
| simple | A0_s0.25_nd1_r0_D1 | 0/240 | 0 | 0 | 307303 |
| simple | A0_s0.5_nd1_r0_D0 | 0/240 | 0 | 0 | 76303 |
| simple | A0_s0.5_nd1_r0_D1 | 0/240 | 0 | 0 | 76372 |
| simple | A0_s1_nd1_r0_D0 | 1/240 | 0 | 0 | 19667 |
| simple | A0_s1_nd1_r0_D1 | 1/240 | 0 | 0 | 19736 |
| viz_cluster | A0_s0.1_nd1_r0_D0 | 1/77 | 0 | 0 | 2832252 |
| viz_cluster | A0_s0.1_nd1_r0_D1 | 0/77 | 0 | 0 | 2832459 |
| viz_cluster | A0_s0.25_nd1_r0_D0 | 5/77 | 0 | 0 | 307548 |
| viz_cluster | A0_s0.25_nd1_r0_D1 | 5/77 | 0 | 0 | 307760 |
| viz_cluster | A0_s0.5_nd1_r0_D0 | 11/77 | 0 | 0 | 76546 |
| viz_cluster | A0_s0.5_nd1_r0_D1 | 11/77 | 0 | 0 | 76702 |
| viz_cluster | A0_s1_nd1_r0_D0 | 11/77 | 0 | 0 | 19937 |
| viz_cluster | A0_s1_nd1_r0_D1 | 11/77 | 0 | 0 | 20093 |

### Every remaining lost root

- galaxy, Fast, offset 0.31,0.73: galaxy/src021 (-0.213, -0.003), mu -0.16, 0.213" from a profile centre, other root 3.118" away: selection rule excluded the 3 nearby seed(s) that converge to it (nearest seed 0.329", spacing 0.800"; 3/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src000 (-1.016, 1.784), mu -0.62, 0.032" from a profile centre, other root 0.140" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.327", spacing 0.800"; 1/25 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src001 (0.100, -0.858), mu -0.38, 0.049" from a profile centre, other root 0.173" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.467", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src002 (0.505, 1.410), mu -0.17, 0.013" from a profile centre, other root 0.169" away: iterations (reached only with 200 iterations) (nearest seed 0.110", spacing 0.800"; 0/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src005 (-0.359, -3.262), mu -0.17, 0.007" from a profile centre, other root 0.129" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.245", spacing 0.800"; 0/19 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src006 (1.211, 0.410), mu -1.13, 0.072" from a profile centre, other root 0.075" away: iterations (reached only with 200 iterations) (nearest seed 0.127", spacing 0.800"; 0/27 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src009 (2.215, -0.600), mu -0.53, 0.035" from a profile centre, other root 0.267" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.321", spacing 0.800"; 0/22 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src010 (1.710, -1.137), mu -0.97, 0.065" from a profile centre, other root 0.180" away: iterations (reached only with 200 iterations) (nearest seed 0.392", spacing 0.800"; 1/25 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src010 (1.545, -1.067), mu -2.17, 0.120" from a profile centre, other root 0.180" away: iterations (reached only with 200 iterations) (nearest seed 0.247", spacing 0.800"; 1/24 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src013 (2.674, -0.894), mu -2.24, 0.080" from a profile centre, other root 0.137" away: reached by candidate 5 but not accepted (|r|=7.6e-08, d=1.5e-07) (nearest seed 0.306", spacing 0.800"; 4/20 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src013 (2.807, -0.927), mu -1.20, 0.058" from a profile centre, other root 0.137" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.196", spacing 0.800"; 0/19 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src014 (-0.930, 1.486), mu -0.97, 0.072" from a profile centre, other root 0.196" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.252", spacing 0.800"; 1/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src014 (-1.063, 1.631), mu -2.69, 0.133" from a profile centre, other root 0.196" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.333", spacing 0.800"; 1/24 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src016 (1.100, 0.353), mu -1.02, 0.172" from a profile centre, other root 2.926" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.249", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src017 (0.084, -0.182), mu -0.61, 0.023" from a profile centre, other root 0.012" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.402", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src017 (0.089, -0.193), mu 1.19, 0.020" from a profile centre, other root 0.009" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.403", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src018 (-1.352, 1.061), mu -0.93, 0.065" from a profile centre, other root 0.168" away: reached by candidate 10 but not accepted (|r|=2.3e-08, d=2.2e-08) (nearest seed 0.347", spacing 0.800"; 2/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src018 (-1.214, 0.966), mu -1.44, 0.103" from a profile centre, other root 0.168" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.352", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src027 (0.671, 2.234), mu -0.22, 0.006" from a profile centre, other root 0.149" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.217", spacing 0.800"; 0/21 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src030 (-0.665, 1.826), mu -27.38, 0.152" from a profile centre, other root 0.051" away: iterations (reached only with 200 iterations) (nearest seed 0.456", spacing 0.800"; 1/25 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src031 (-2.884, -0.249), mu 5.09, 0.042" from a profile centre, other root 0.031" away: iterations (reached only with 200 iterations) (nearest seed 0.191", spacing 0.800"; 7/20 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src032 (-1.235, -0.301), mu -1.27, 0.149" from a profile centre, other root 3.098" away: selection rule excluded the 5 nearby seed(s) that converge to it (nearest seed 0.135", spacing 0.800"; 5/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src035 (0.719, -2.394), mu -0.48, 0.029" from a profile centre, other root 0.205" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.377", spacing 0.800"; 1/25 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src036 (-0.065, 1.261), mu -0.40, 0.018" from a profile centre, other root 0.094" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.238", spacing 0.800"; 0/27 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src037 (0.050, 3.175), mu -2.70, 0.102" from a profile centre, other root 0.170" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.445", spacing 0.800"; 0/16 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src037 (0.031, 2.987), mu -1.77, 0.088" from a profile centre, other root 0.180" away: selection rule excluded the 5 nearby seed(s) that converge to it (nearest seed 0.342", spacing 0.800"; 5/16 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src039 (-2.192, 2.725), mu -2.49, 0.086" from a profile centre, other root 0.163" away: reached by candidate 2 but not accepted (|r|=2.9e-06, d=5.5e-06) (nearest seed 0.340", spacing 0.800"; 1/17 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src040 (1.660, -0.854), mu -0.87, 0.026" from a profile centre, other root 0.076" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.435", spacing 0.800"; 0/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src042 (-0.578, -0.944), mu -0.66, 0.077" from a profile centre, other root 0.143" away: iterations (reached only with 200 iterations) (nearest seed 0.319", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src045 (2.625, 1.252), mu -0.96, 0.014" from a profile centre, other root 0.223" away: iterations (reached only with 200 iterations) (nearest seed 0.279", spacing 0.800"; 1/19 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src046 (-0.636, 1.726), mu -1.24, 0.081" from a profile centre, other root 0.184" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.503", spacing 0.800"; 0/27 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src046 (-0.701, 1.899), mu -1.98, 0.104" from a profile centre, other root 0.184" away: iterations (reached only with 200 iterations) (nearest seed 0.447", spacing 0.800"; 1/24 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src047 (-0.277, 0.731), mu -0.57, 0.052" from a profile centre, other root 0.113" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.232", spacing 0.800"; 1/27 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src049 (-2.647, 0.052), mu -7.52, 0.129" from a profile centre, other root 0.096" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.356", spacing 0.800"; 0/24 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src052 (-1.211, 0.221), mu -1.48, 0.088" from a profile centre, other root 3.175" away: iterations (reached only with 200 iterations) (nearest seed 0.300", spacing 0.800"; 2/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src054 (-1.049, -0.356), mu -0.52, 0.030" from a profile centre, other root 0.076" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.076", spacing 0.800"; 0/27 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src055 (0.565, 2.385), mu -0.78, 0.035" from a profile centre, other root 0.111" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.293", spacing 0.800"; 0/20 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src055 (0.589, 2.494), mu -3.02, 0.077" from a profile centre, other root 0.111" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.404", spacing 0.800"; 0/20 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src056 (1.176, 0.547), mu -0.99, 0.039" from a profile centre, other root 0.051" away: iterations (reached only with 200 iterations) (nearest seed 0.133", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0,0: galaxy_subhalo/src057 (1.957, 2.090), mu -0.12, 0.012" from a profile centre, other root 0.266" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.143", spacing 0.800"; 0/20 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src000 (-1.016, 1.784), mu -0.62, 0.032" from a profile centre, other root 0.140" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.192", spacing 0.800"; 1/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src000 (-0.968, 1.653), mu -3.71, 0.111" from a profile centre, other root 0.140" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.258", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src001 (0.100, -0.858), mu -0.38, 0.049" from a profile centre, other root 0.173" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.375", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src002 (0.505, 1.410), mu -0.17, 0.013" from a profile centre, other root 0.169" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.407", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src005 (-0.359, -3.262), mu -0.17, 0.007" from a profile centre, other root 0.129" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.463", spacing 0.800"; 0/16 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src010 (1.710, -1.137), mu -0.97, 0.065" from a profile centre, other root 0.180" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.242", spacing 0.800"; 0/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src010 (1.545, -1.067), mu -2.17, 0.120" from a profile centre, other root 0.180" away: selection rule excluded the 2 nearby seed(s) that converge to it (nearest seed 0.249", spacing 0.800"; 2/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src013 (2.807, -0.927), mu -1.20, 0.058" from a profile centre, other root 0.137" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.517", spacing 0.800"; 0/22 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src014 (-0.930, 1.486), mu -0.97, 0.072" from a profile centre, other root 0.196" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.405", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src014 (-1.063, 1.631), mu -2.69, 0.133" from a profile centre, other root 0.196" away: iterations (reached only with 200 iterations) (nearest seed 0.329", spacing 0.800"; 1/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src017 (0.084, -0.182), mu -0.61, 0.023" from a profile centre, other root 0.012" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.361", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src017 (0.089, -0.193), mu 1.19, 0.020" from a profile centre, other root 0.009" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.353", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src018 (-1.352, 1.061), mu -0.93, 0.065" from a profile centre, other root 0.168" away: iterations (reached only with 200 iterations) (nearest seed 0.301", spacing 0.800"; 1/27 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src021 (-0.281, -0.012), mu -0.20, 0.168" from a profile centre, other root 3.197" away: selection rule excluded the 3 nearby seed(s) that converge to it (nearest seed 0.374", spacing 0.800"; 3/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src022 (0.475, 1.026), mu -1.03, 0.179" from a profile centre, other root 3.094" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.279", spacing 0.800"; 0/27 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src025 (0.137, -0.024), mu -0.10, 0.139" from a profile centre, other root 3.211" away: selection rule excluded the 3 nearby seed(s) that converge to it (nearest seed 0.362", spacing 0.800"; 3/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src027 (0.671, 2.234), mu -0.22, 0.006" from a profile centre, other root 0.149" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.359", spacing 0.800"; 0/25 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src028 (1.140, -0.432), mu -0.71, 0.057" from a profile centre, other root 0.134" away: iterations (reached only with 200 iterations) (nearest seed 0.401", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src031 (-2.861, -0.210), mu -1.00, 0.017" from a profile centre, other root 0.042" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.496", spacing 0.800"; 1/21 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src031 (-2.901, -0.223), mu -3.10, 0.029" from a profile centre, other root 0.031" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.457", spacing 0.800"; 0/20 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src035 (0.719, -2.394), mu -0.48, 0.029" from a profile centre, other root 0.205" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.279", spacing 0.800"; 0/19 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src037 (0.050, 3.175), mu -2.70, 0.102" from a profile centre, other root 0.170" away: reached by candidate 1 but not accepted (|r|=1.0e-07, d=2.5e-07) (nearest seed 0.326", spacing 0.800"; 2/20 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src039 (-2.065, 2.601), mu -2.85, 0.091" from a profile centre, other root 0.153" away: iterations (reached only with 200 iterations) (nearest seed 0.396", spacing 0.800"; 5/21 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src039 (-2.192, 2.725), mu -2.49, 0.086" from a profile centre, other root 0.163" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.263", spacing 0.800"; 1/19 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src039 (-2.031, 2.750), mu 4.13, 0.132" from a profile centre, other root 0.153" away: iterations (reached only with 200 iterations) (nearest seed 0.385", spacing 0.800"; 3/19 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src040 (1.660, -0.854), mu -0.87, 0.026" from a profile centre, other root 0.076" away: iterations (reached only with 200 iterations) (nearest seed 0.356", spacing 0.800"; 0/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src042 (-0.578, -0.944), mu -0.66, 0.077" from a profile centre, other root 0.143" away: iterations (reached only with 200 iterations) (nearest seed 0.462", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src045 (2.625, 1.252), mu -0.96, 0.014" from a profile centre, other root 0.223" away: iterations (reached only with 200 iterations) (nearest seed 0.324", spacing 0.800"; 1/21 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src046 (-0.636, 1.726), mu -1.24, 0.081" from a profile centre, other root 0.184" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.268", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src048 (0.940, 0.914), mu -0.62, 0.045" from a profile centre, other root 0.109" away: iterations (reached only with 200 iterations) (nearest seed 0.256", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src049 (-2.647, 0.052), mu -7.52, 0.129" from a profile centre, other root 0.096" away: iterations (reached only with 200 iterations) (nearest seed 0.303", spacing 0.800"; 1/22 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src054 (-1.049, -0.356), mu -0.52, 0.030" from a profile centre, other root 0.076" away: iterations (reached only with 200 iterations) (nearest seed 0.254", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src055 (0.565, 2.385), mu -0.78, 0.035" from a profile centre, other root 0.111" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.350", spacing 0.800"; 0/25 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src055 (0.589, 2.494), mu -3.02, 0.077" from a profile centre, other root 0.111" away: iterations (reached only with 200 iterations) (nearest seed 0.248", spacing 0.800"; 1/24 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src056 (1.219, 0.574), mu -0.50, 0.014" from a profile centre, other root 0.051" away: iterations (reached only with 200 iterations) (nearest seed 0.439", spacing 0.800"; 0/30 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src057 (1.957, 2.090), mu -0.12, 0.012" from a profile centre, other root 0.266" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.442", spacing 0.800"; 0/23 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.31,0.73: galaxy_subhalo/src059 (1.167, -3.004), mu -4.98, 0.061" from a profile centre, other root 0.218" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.391", spacing 0.800"; 0/16 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src000 (-1.016, 1.784), mu -0.62, 0.032" from a profile centre, other root 0.140" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.327", spacing 0.800"; 1/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src000 (-0.968, 1.653), mu -3.71, 0.111" from a profile centre, other root 0.140" away: iterations (reached only with 200 iterations) (nearest seed 0.272", spacing 0.800"; 0/27 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src005 (-0.359, -3.262), mu -0.17, 0.007" from a profile centre, other root 0.129" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.378", spacing 0.800"; 0/16 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src007 (-0.114, 0.560), mu -0.56, 0.152" from a profile centre, other root 3.326" away: reached by candidate 2 but not accepted (|r|=3.1e-07, d=2.9e-07) (nearest seed 0.402", spacing 0.800"; 2/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src009 (2.215, -0.600), mu -0.53, 0.035" from a profile centre, other root 0.267" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.302", spacing 0.800"; 0/25 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src010 (1.710, -1.137), mu -0.97, 0.065" from a profile centre, other root 0.180" away: selection rule excluded the 3 nearby seed(s) that converge to it (nearest seed 0.363", spacing 0.800"; 3/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src010 (1.545, -1.067), mu -2.17, 0.120" from a profile centre, other root 0.180" away: iterations (reached only with 200 iterations) (nearest seed 0.398", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src013 (2.807, -0.927), mu -1.20, 0.058" from a profile centre, other root 0.137" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.382", spacing 0.800"; 0/21 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src014 (-0.930, 1.486), mu -0.97, 0.072" from a profile centre, other root 0.196" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.314", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src014 (-1.063, 1.631), mu -2.69, 0.133" from a profile centre, other root 0.196" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.369", spacing 0.800"; 1/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src017 (0.084, -0.182), mu -0.61, 0.023" from a profile centre, other root 0.012" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.282", spacing 0.800"; 0/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src017 (0.089, -0.193), mu 1.19, 0.020" from a profile centre, other root 0.009" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.293", spacing 0.800"; 0/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src018 (-1.352, 1.061), mu -0.93, 0.065" from a profile centre, other root 0.168" away: iterations (reached only with 200 iterations) (nearest seed 0.219", spacing 0.800"; 2/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src018 (-1.214, 0.966), mu -1.44, 0.103" from a profile centre, other root 0.168" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.294", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src019 (-0.115, -0.245), mu -0.17, 0.131" from a profile centre, other root 3.108" away: selection rule excluded the 2 nearby seed(s) that converge to it (nearest seed 0.406", spacing 0.800"; 2/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src025 (0.137, -0.024), mu -0.10, 0.139" from a profile centre, other root 3.211" away: reached by candidate 4 but not accepted (|r|=9.9e-06, d=1.3e-06) (nearest seed 0.130", spacing 0.800"; 3/27 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src027 (0.671, 2.234), mu -0.22, 0.006" from a profile centre, other root 0.149" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.351", spacing 0.800"; 0/25 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src028 (1.140, -0.432), mu -0.71, 0.057" from a profile centre, other root 0.134" away: iterations (reached only with 200 iterations) (nearest seed 0.360", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src030 (-0.665, 1.826), mu -27.38, 0.152" from a profile centre, other root 0.051" away: iterations (reached only with 200 iterations) (nearest seed 0.131", spacing 0.800"; 0/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src031 (-2.861, -0.210), mu -1.00, 0.017" from a profile centre, other root 0.042" away: iterations (reached only with 200 iterations) (nearest seed 0.392", spacing 0.800"; 3/19 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src031 (-2.901, -0.223), mu -3.10, 0.029" from a profile centre, other root 0.031" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.379", spacing 0.800"; 0/19 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src035 (0.719, -2.394), mu -0.48, 0.029" from a profile centre, other root 0.205" away: iterations (reached only with 200 iterations) (nearest seed 0.204", spacing 0.800"; 0/22 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src036 (-0.065, 1.261), mu -0.40, 0.018" from a profile centre, other root 0.094" away: iterations (reached only with 200 iterations) (nearest seed 0.397", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src039 (-2.192, 2.725), mu -2.49, 0.086" from a profile centre, other root 0.163" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.250", spacing 0.800"; 1/18 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src040 (1.716, -0.905), mu -3.78, 0.061" from a profile centre, other root 0.069" away: selection rule excluded the 1 nearby seed(s) that converge to it (nearest seed 0.206", spacing 0.800"; 1/26 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src040 (1.660, -0.854), mu -0.87, 0.026" from a profile centre, other root 0.076" away: iterations (reached only with 200 iterations) (nearest seed 0.160", spacing 0.800"; 0/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src042 (-0.578, -0.944), mu -0.66, 0.077" from a profile centre, other root 0.143" away: iterations (reached only with 200 iterations) (nearest seed 0.273", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src042 (-0.657, -1.063), mu -0.70, 0.070" from a profile centre, other root 0.143" away: iterations (reached only with 200 iterations) (nearest seed 0.366", spacing 0.800"; 1/28 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src045 (2.625, 1.252), mu -0.96, 0.014" from a profile centre, other root 0.223" away: iterations (reached only with 200 iterations) (nearest seed 0.374", spacing 0.800"; 2/22 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src046 (-0.701, 1.899), mu -1.98, 0.104" from a profile centre, other root 0.184" away: selection rule excluded the 2 nearby seed(s) that converge to it (nearest seed 0.199", spacing 0.800"; 2/23 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src047 (-0.238, 0.625), mu -0.53, 0.067" from a profile centre, other root 0.113" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.436", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src054 (-1.049, -0.356), mu -0.52, 0.030" from a profile centre, other root 0.076" away: iterations (reached only with 200 iterations) (nearest seed 0.490", spacing 0.800"; 0/30 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src055 (0.565, 2.385), mu -0.78, 0.035" from a profile centre, other root 0.111" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.354", spacing 0.800"; 0/24 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src055 (0.589, 2.494), mu -3.02, 0.077" from a profile centre, other root 0.111" away: iterations (reached only with 200 iterations) (nearest seed 0.312", spacing 0.800"; 1/22 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src056 (1.219, 0.574), mu -0.50, 0.014" from a profile centre, other root 0.051" away: iterations (reached only with 200 iterations) (nearest seed 0.456", spacing 0.800"; 0/30 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src056 (1.176, 0.547), mu -0.99, 0.039" from a profile centre, other root 0.051" away: iterations (reached only with 200 iterations) (nearest seed 0.448", spacing 0.800"; 0/29 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src057 (1.957, 2.090), mu -0.12, 0.012" from a profile centre, other root 0.266" away: seed spacing: no seed within 3 spacings converges to it (basin smaller than the spacing) (nearest seed 0.467", spacing 0.800"; 0/23 seeds within 3 spacings converge to it)
- galaxy_subhalo, Fast, offset 0.5,0.5: galaxy_subhalo/src059 (1.167, -3.004), mu -4.98, 0.061" from a profile centre, other root 0.218" away: iterations (reached only with 200 iterations) (nearest seed 0.283", spacing 0.800"; 1/19 seeds within 3 spacings converge to it)

### unmatched_real (real roots the oracle did not list)

