# Certified image finder in JAX (static shapes): results

2026-11-28. Code: `scripts/cluster/image_plane/point_solver/prototype/solver_certified_jax.py` (solver, bounds, backends), `scripts/cluster/image_plane/point_solver/test_bounds_jax.py`
(property and backend tests), `scripts/cluster/image_plane/point_solver/run_certified_jax.py` (sweeps, kept-set check, inflation, static cost,
gradient), `scripts/cluster/image_plane/point_solver/time_certified_jax.py` (timings). Per-problem output: `results/cluster/image_plane/point_solver/certified_jax/<set>__JAXB_K*_s*.json`.
All tables: `results/cluster/image_plane/point_solver/certified_jax/tables.md`. Property test: `results/cluster/image_plane/point_solver/certified_jax_property.json`. Logs:
`results/cluster/image_plane/point_solver/certified_jax_logs/`. Static tables: `results/cluster/image_plane/point_solver/certified_jax_tables.npz`.

> **2026-11-29: Phase 2 below supersedes parts of this phase-1 text.** The finish now has the ball test and the
> member-centre cut test; marked numbers [P2: ...] are invalidated or replaced. Phase-1 correctness tables (stages 1-2)
> used the pre-fix finish and are kept as a record only.

## Headline

- [P2: true of the pre-fix finish on these runs, but that finish was later shown to lose a root silently (galaxy_subhalo/src017, s_stop 0.03", with the cut test in the keep rule); phase-2 re-runs: 0 silent] **Zero silent losses on every set, for every (K, s_stop) tried.** That covers 18 sets: 1,472 problems,
  of which 1,442 are accepted (30 two-plane problems refused), with 4,746 oracle roots (|mu| > 0.1) in the
  accepted problems. At s_stop <= 0.03" no root inside the field is lost at all, flagged or not, for
  K = 64 to 512. The only losses are the 8 field_edge roots outside the field box, which are outside
  every solver's contract. At s_stop = 0.1" there are 5 losses (3 galaxy_subhalo, 2 galaxy_subhalo_fresh), all in
  problems that raised `n_unresolved`.
- [P2: replaced by K = 128, s_stop 0.01", cut test in the keep rule, Newton on 32 slots; see Phase 2] **Recommended: K = 256, s_stop = 0.01".** No overflow on any set: the peak number of passing
  triangles was 137, on high_mag_pandora. It is lossless, and only 12 of 1,442 problems have an
  unresolved cell away from a singular centre. K = 128 is also lossless, but overflows on 1 problem
  (high_mag_pandora). s_stop = 0.03" is also lossless, with 39 problems carrying non-singular unresolved
  cells. 0.01" costs 1-2 more levels.
- **The port is exact.** With bounds.py's own numbers (`bound_mode="np"`), the JAX kept set equals the
  NumPy solver's kept set at every level in 18 of 18 sampled problems (galaxy, galaxy_subhalo, simple,
  viz_cluster, pandora, member_size; s_stop 0.001", up to 12 levels).
- **The JAX bounds pass the property test**: 0 violations in 15,000 random triangles, 4,518 of them
  containing the profile centre. They do not inflate kept counts on real sets. The ratio of the sum of
  kept triangles, JAX bounds over bounds.py bounds, is 0.75 to 1.00.
- [P2: with the cut test and ball test it fires in 127 / 1,442 (8.8 %)] **The flag `n_unresolved > 0` fires in 51 % of problems (732 / 1,442) at the recommended setting.**
  In all but 12 of them, the only unresolved cells sit next to a zero-core (singular) centre: an SIE, SIS
  or zero-core dPIE whose centre is a lattice vertex, or the wedge of cells next to it. The NumPy solver
  settles these cells with its cut test; this finish has no equivalent. As defined in the brief, the flag
  is therefore uninformative on lenses with zero-core profiles. See "Flags".

## Design as built

- Level 0: the library's step-0 lattice (static). Its unique vertices are deflected once per model, and
  eps_T is computed once per model, unscaled. Per source: eps_T = r_j E0 + delta_fp_j and keep, then
  `lax.top_k` on dist/eps_T into K slots. Non-finite or NaN eps keeps the triangle. Overflow keeps the K
  best and sets the flag.
- Levels 1..n-1 run in one `lax.scan`. Each level traces 3K midpoints per source, splits into 4K children,
  computes the bounds for the 4K children and compacts 4K -> K.
- Finish: 12 damped Newton iterations (`fori_loop`, `jacfwd`, step clipped to 2 max(s_stop, 1e-4))
  from every slot's centroid. A root is accepted when |F| < 1e-8", the final correction is < 1e-7", and
  the root is within 2 cell sides. De-duplication uses a K x K mask at 1e-6". The |mu| > 0.1 cut comes
  last.
- Model as an argument, vmap over sources. Backend B takes stacked per-family parameters. Backend A
  takes the tracer's numeric pytree leaves as the argument; its treedef and string leaves are static.
  Pandora's JSON tracer has string ids, so it could not be passed whole. The distance ratio r_j is a
  per-source input.
- Gradient: the search and the Newton iterations run on `stop_gradient(model)`. The output is
  x* - J^-1 F(x*; model) with x* and J stop-gradiented: an explicit implicit-function step, not an
  unrolled Newton.

## Bounds in JAX and loosening relative to bounds.py

| family | JAX bound | property test: violations / triangles (containing centre) | eps_jax / eps_bounds.py: median, p90, max | bound / true: median (min) |
|---|---|---|---|---|
| IsothermalSph | closed form, same as bounds.py | 0 / 3000 (918) | 1, 1, 1 | 1.71 (1.05) |
| Isothermal (SIE), q 0.2-0.999 | static q-table (2001 log nodes, 0.02-1) of C_M, C_L, C_A from exact autodiff derivatives; per-interval max x exp(adjacent log ratio) x 1.01 | 0 / 3000 (914) | 0.992, 0.993, 0.993 | 1.97 (1.06) |
| dPIE ra = 0 | bounds.py's zero-core table (universal in r/rs), same numbers | 0 / 3000 (897) | 1, 1, 1 | 1.73 (1.06) |
| dPIE ra > 0 | K [PIE(ra) + PIE(rs)] bounds (triangle inequality). Each cored isothermal is in closed form: A = a(D) (monotone); L_up = 1/(S(d)+c) (monotone); M unimodal with its peak at x* = 0.6478 (verified on 240,001 log nodes) | 0 / 3000 (908) | 0.988, 1.23, **19.7** | 5.4 (1.28) |
| NFW (inner slope 1) | bounds.py's universal table, same numbers | 0 / 3000 (881) | 1, 1, 1 | 3.37 (1.35) |
| ExternalShear | 0 | (not sampled: linear) | - | - |

Triangles are random equilateral with random orientation, side 1e-4 to 3 profile scales, and 30 % of
them contain the centre. The true error is the maximum over 325 barycentric samples. A violation is a
true error above eps + 1e-13 x amplitude. Profiles are random: 6 per family.

**Kept-triangle inflation** (sum of kept over levels, JAX bounds against bounds.py bounds, 8 problems per
set, s_stop 0.01", K = 4096 so nothing truncates): galaxy 0.994, galaxy_subhalo 0.998, simple 0.996,
viz_cluster 1.000, pandora 1.000, member_size 0.925, open_fold_galaxy 0.751. Peaks are equal or lower.
The cored-dPIE bound is tighter near the core, because it needs no table safety factor, and looser only
far beyond rs (where the cancellation between the two terms is lost). The far field never decided a
keep on these sets.

**Noise terms.** [P4: replaced by centre-free terms for PyAutoGalaxy bf4d9552 (no SIE 1e-16 term, no NFW jump / 1/min(x,1) growth, dPIE 32 eps K + 8 eps A_max, no minimum-vertex-distance replacement, same formulas for A and B); the old ones stay behind `centre_workarounds=True`; see Phase 4] These are bounds.py's formulas, ported:
- dPIE: 16 eps K (Sa+Ss)/r + 8 eps A_max.
- SIS: 8 eps b.
- SIE: 2 C_A 1e-16/(q^2 r^2) + 16 eps C_A.
- NFW: 64 eps amp (|ln x/2| + 2)/min(x, 1), plus the zero-guard jump below 1e-6 rs.

They are evaluated at |dist - R|, and at the exact minimum vertex distance below 1e-6"; for NFW the
maximum with the noise at D is also taken. delta_fp is as in solver_certified.py.

- Backend A (library) uses the uncapped formulas. [P4: no longer: A and B share one noise model since the library fix] It does not repair noisy points: a vertex next to a
  dPIE or NFW centre simply keeps its triangle.
- Backend B uses its own cancellation-free formulas, so its noise is capped at 1e-9 for dPIE and NFW,
  exactly as bounds.py's "repaired" noise. Checked against mpmath (300 radii per profile, 1e-9 to 100
  scales): library error <= the library noise term everywhere; B error <= min(noise, 1e-9) everywhere,
  with at most 4 % of the allowance used.

**Backends.** [P4: against bf4d9552 B matches the library to 1.4e-13" at r > 1e-3 scales and to 1.7e-15" (SIE) / 8e-14" (NFW, relative 2e-15) at r = 0 and 1e-12" to 1e-3"] B matches the library to 1.3e-10" at r > 1e-3 profile scales (60 profiles, all
families, including every profile of the case models). On the case tracers A (under jit, as a pytree)
matches NumPy to 4.6e-12". A and B give identical kept counts and flags on 7 sampled problems, with
image positions equal to 2e-11".

## Correctness per set

### Stage 1: K = 512, s_stop scanned (totals over the 18 sets)

| s_stop | lost (of 4,746) | of which outside the field | silent | silent, strict flag | spurious | duplicates | overflow | n_unres > 0 | non-singular n_unres > 0 |
|---|---|---|---|---|---|---|---|---|---|
| 0.1" | 13 | 8 | 0 | **5** | 0 | 0 | 0 | 841 | 134 |
| 0.03" | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 759 | 39 |
| 0.01" | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 732 | 12 |
| 0.001" | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 728 | 3 |

### Stage 2: s_stop = 0.01", K scanned (totals)

| K | lost in field | silent | overflow problems | n_unres > 0 | non-singular |
|---|---|---|---|---|---|
| 512 | 0 | 0 | 0 | 732 | 12 |
| 256 | 0 | 0 | 0 | 732 | 12 |
| 128 | 0 | 0 | 1 (high_mag_pandora, peak 137) | 732 | 12 |
| 64 | 0 | 0 | 18 (pandora 8, high_mag_pandora 8, open_fold_cluster 2) | 732 | 12 |

Overflowing problems at K = 64 and 128 still lost nothing: the K smallest dist/eps contained every root.

### Per set at the recommended K = 256, s_stop = 0.01"

| set | problems | refused | roots | lost | lost outside field | SILENT | silent (strict) | spurious | dup | overflow | n_unres>0 | non-singular | peak pass | parity mismatch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| galaxy | 60 | 0 | 118 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 60 | 0 | 33 | 0 |
| galaxy_subhalo | 60 | 0 | 172 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 60 | 1 | 45 | 0 |
| simple | 82 | 0 | 240 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 38 | 0 |
| viz_cluster | 22 | 0 | 77 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 | 0 | 36 | 0 |
| pandora | 21 | 0 | 90 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 21 | 0 | 100 | 1 |
| field_edge | 40 | 0 | 152 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 6 |
| galaxy_fresh | 150 | 0 | 310 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 150 | 0 | 32 | 0 |
| galaxy_subhalo_fresh | 150 | 0 | 454 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 150 | 0 | 44 | 0 |
| high_mag_pandora | 8 | 0 | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 137 | 0 |
| high_mag_viz | 30 | 0 | 81 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 0 | 47 | 0 |
| member_size | 120 | 0 | 651 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 60 | 7 | 39 | 0 |
| member_sweep | 147 | 0 | 833 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 147 | 0 | 31 | 0 |
| open_fold_cluster | 216 | 0 | 672 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 79 | 0 |
| open_fold_galaxy | 216 | 0 | 520 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 41 | 0 |
| simple_fresh | 40 | 0 | 122 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 44 | 0 |
| smooth_control | 60 | 0 | 130 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 0 |
| two_plane | 30 | **30** (two planes) | - | - | - | - | - | - | - | - | - | - | - | - |
| viz_cluster_fresh | 20 | 0 | 70 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 | 35 | 0 |

**Flag rates at the recommended setting** (1,442 accepted problems):
- refused: 30 / 1,472 (two_plane only);
- overflow: 0;
- n_unresolved > 0: 732 (50.8 %);
- non-singular unresolved: 12 (0.83 %).

The parity-sum mismatches are the field_edge problems with roots outside the field, and one Pandora
problem. That Pandora problem is presumably pandora/point_6, the root the oracle did not accept (see
certified_summary.md); I did not check it.

### Flags

`n_unresolved` counts valid final cells whose Newton did not converge, or converged more than 2 sides
away. Most such cells contain or touch a zero-core centre: a lattice vertex on the galaxy SIE centre,
viz/Pandora dPIE members, or subhaloes. The C0 term 2b never shrinks there, so those cells are kept at
every level and Newton cannot converge inside them. Next to the centre there is also a wedge of cells
whose size scales with s_stop.

The output therefore also carries `n_unresolved_singular`: unresolved cells within max(2 s_stop, 0.1 b)
of a zero-core centre (b the Einstein radius, or b0). The 0.1 b comes from |mu| ~ r/b next to an
isothermal centre: a heuristic, not a proof. The "strict" flag ignores those cells. It loses nothing
for s_stop <= 0.03". It fails at s_stop = 0.1", where the 2 s_stop zone (0.2") swallowed 3 real
galaxy_subhalo roots 0.006-0.02" from a subhalo centre, one of them with |mu| = 1.19.

## Cost

### Static cost (s_stop 0.01", per source unless stated; evaluation-equivalents count a jacfwd as 3)

| case | P | K | levels | per model: points traced / bound evals | per source: search points | Newton eval-equiv | bound evals | total eval-equiv | NumPy Certified evals/problem |
|---|---|---|---|---|---|---|---|---|---|
| galaxy | 2 | 128 | 7 | 663 / 1,470 | 2,304 | 5,120 | 6,144 | 7,424 | 1,348 |
| galaxy | 2 | 512 | 7 | 663 / 1,470 | 9,216 | 20,480 | 24,576 | 29,696 | |
| viz_cluster | 13 | 128 | 9 | 4,646 / 75,933 | 3,072 | 5,120 | 53,248 | 8,192 | 6,056 |
| viz_cluster | 13 | 512 | 9 | 4,646 / 75,933 | 12,288 | 20,480 | 212,992 | 32,768 | |
| pandora | 191 | 128 | 9 | 6,776 / 1,613,759 | 3,072 | 5,120 | 782,336 | 8,192 | 9,694 |
| pandora | 191 | 512 | 9 | 6,776 / 1,613,759 | 12,288 | 20,480 | 3,129,344 | 32,768 | |

Per model with S sources: points traced = level-0 vertices + S x total. At K = 256 every per-source
number is twice the K = 128 row. Static shapes cost real evaluations. Every slot is split and traced,
and every slot gets 12 Newton iterations, whether it is valid or not, while only 10-45 slots are valid
at the plateau. Newton is about 2/3 of the per-source cost. Only the per-model lattice cost is shared
across sources.

Largest per-level array under vmap is (S, 4K, P) floats:
- galaxy K 512: 2.1 MB at S = 64.
- viz_cluster K 512: 13.6 MB at S = 64.
- Pandora K 128: 0.78, 6.3 and 50 MB at S = 1, 8 and 64.
- Pandora K 512: 3.1, 25 and 200 MB at S = 1, 8 and 64.

Deflection call sites in the compiled function: 5 (level 0, scan body, Newton body, final Jacobian,
implicit step). Profile-kernel instances: backend B 10 (5 x 2 families) on every case. Backend A 10 on
galaxy, 65 on viz_cluster and **955** on Pandora. jaxpr equations: B 2.3k (galaxy) and 4.0k
(clusters); A 6.1k, 17.9k and **189k** (Pandora). Tracing takes 50 s for A on Pandora and 3 s for B.

### Timings [P2: these are without the cut test and with Newton on all K slots; phase-2 timings below] (machine quiet 22:33-22:57, 1-minute load 2.2-4.0 recorded per block; 5 warm-ups, median of 20 synchronised calls; s_stop 0.01")

The load includes the timing process's own threads.

| case | solver | K / scale | load | compile s | 1 source, ms | all sources (S), ms | per source at S, ms |
|---|---|---|---|---|---|---|---|
| galaxy | JAX B | 128 | 3.1 | 1.8 | 1.71 | 66.9 (60) | 1.12 |
| galaxy | JAX A | 128 | 2.9 | 3.5 | 2.04 | 73.0 (60) | 1.22 |
| galaxy | JAX B | 512 | 3.2 | 2.0 | 8.42 | 222 (60) | 3.70 |
| galaxy | JAX A | 512 | 3.7 | 3.1 | 8.72 | 247 (60) | 4.12 |
| galaxy | library PointSolver | 0.2" | 3.7 | 5.9 | 2.06 | - | - |
| viz_cluster (13 profiles) | JAX B | 128 | 2.9 | 4.2 | 12.2 | 18.6 (2) | 9.3 |
| viz_cluster | JAX A | 128 | 2.6 | 9.8 | 13.2 | 20.2 (2) | 10.1 |
| viz_cluster | JAX B | 512 | 4.0 | 5.9 | 44.6 | 50.2 (2) | 25.1 |
| viz_cluster | JAX A | 512 | 3.5 | 11.3 | 33.7 | 65.5 (2) | 32.8 |
| viz_cluster | library PointSolver | 1.0" | 2.9 | 12.5 | 9.09 | - | - |
| pandora (191) | JAX B | 128 | 2.5 / 2.2 | 4.2 | 112 / 103 | 284 / 355 (7) | 41 / 51 |
| pandora | JAX B | 512 | 3.2 | 3.8 | 217 | 925 (7) | 132 |
| pandora | JAX A | 128 | 2.9 | **> 900 (not finished; killed at the 15-min cap)** | - | - | - |
| pandora | library PointSolver | 1.0" | 2.3 | 155 | 21.9 | - | - |

The two Pandora B K = 128 values are two separate runs. The Pandora B K = 512 numbers come from the run
log (`time_certified_jax.py` crashed in the A block after printing them, so they are not in timing.json).
The library on Pandora was timed with the tracer closed over (string leaves), as `grid_lib.time_jax`
falls back to.

Reading: at K = 128 the prototype costs about the same as the library's production solver on the galaxy
and viz cluster per source. On Pandora it costs about 2-5 times the library's 22 ms (41-112 ms per
source), and the library loses roots at that scale (9 / 90 on Pandora at 1.0", certified_summary.md).
**Backend B compiles in 2-6 s on every case, Pandora included; backend A compiles in > 15 min on
Pandora.** The per-profile Python loop costs nothing at 2 profiles, about 2.5x compile time at 13, and
makes the compile impractical at 191. Run time is similar where both compiled.

### Gradient smoke test (galaxy, K 128, s_stop 0.01", d image / d einstein_radius)

| backend | image | jax.grad (y, x) | central FD h = 1e-5 (y, x) | relative difference |
|---|---|---|---|---|
| B | (-0.94058, 1.74893) | (-0.6056746131, 0.8804608350) | (-0.6056746132, 0.8804608350) | 1.0e-10, 2.2e-11 |
| A | same | (-0.6056746131, 0.8804608350) | (-0.6056746131, 0.8804608350) | 5.8e-12, 2.2e-11 |

The gradient comes from the explicit implicit-function step, not an unrolled Newton: everything before
it is stop-gradiented.

## Not proven or not measured

1. [P2: fixed; the finish now resolves a cell only if the ball test certifies it unique-or-empty, or the cut test proves it empty. The pre-fix finish lost galaxy_subhalo/src017 silently at s_stop 0.03".] **The finish is not a certificate.** The NumPy solver's Krawczyk balls and cut test are not ported.
   Newton from the centroids plus "within 2 sides" accepts roots but proves neither uniqueness nor
   emptiness. `n_unresolved` fires in half the problems, almost all of them because of singular-centre
   cells. The strict variant rests on a |mu| ~ r/b heuristic and fails at s_stop = 0.1".
2. The tables (NFW, zero-core dPIE, SIE q-table, the cored-isothermal peak) are dense-grid envelopes
   with safety factors, as in bounds.py. They are not closed-form proofs. The SIE table is refused below
   q = 0.02 (inf: everything kept, overflow).
3. The property test used 6 random profiles per family (3,000 triangles per family). No targeted
   adversarial triangles were tried beyond centre-containing ones, and the noise model was checked
   along one direction per profile.
4. Correctness sweeps used backend B. Backend A was compared with B on 7 problems only (identical), and
   was not run on every set.
5. Pandora backend A: compile time unknown (> 15 min), so no run-time timing.
6. No A100 or GPU timing; CPU only, and the laptop was shared (load 2-4 during timing).
7. Random-model reuse of one compilation was verified within each set (all models of one structure
   share it). Thousands of random models were not run.
8. Kept-set equality was checked on 18 problems, not on every set.
9. Bound evaluations are reported separately from deflection evaluations. Their wall cost dominates on
   Pandora: 1.6M per model plus 0.8M per source at K = 128.
10. The brief's "15-member cluster" does not exist in these sets. viz_cluster (12 dPIE members + NFW, 13
    profiles) was used.

---

## Phase 2 (2026-11-29): member-centre test, certified finish, wild prior draws

Code: `scripts/cluster/image_plane/point_solver/prototype/solver_certified_jax.py` (cut test `cut_exclude`, ball test in `_finish`), `run_certified_jax.py sweep`,
`run_wild.py` (jax / numpy / compare / fallback), `classify_flags.py`, `report_phase2.py`, `test_cut_jax.py`,
`time_certified_jax.py`. Tables: `results/cluster/image_plane/point_solver/certified_jax/phase2_tables.md` / `.json`. Per-problem output:
`results/cluster/image_plane/point_solver/certified_jax/<set>__JAXB_<cfg>.json`, `results/cluster/image_plane/point_solver/certified_jax/wild/`. Flag classes:
`results/cluster/image_plane/point_solver/certified_jax/*__flags__K128_s0.01_ck_kn32.json`, `results/cluster/image_plane/point_solver/certified_jax/wild/*__flags__K256_s0.01_ck_kn32.json`.
Config names: `ck` = member-centre cut test in the keep rule (every level) and the finish, `cf` = finish only,
`kn32` = Newton on 32 slots (more than 32 cells to resolve raises the overflow flag).

### What changed in the code, and when

- 23:28 (previous worker): the zero-core cut test (SIS, SIE, dPIE ra = 0) ported into the keep rule / finish; Newton
  compacted to `K_newton` slots.
- 00:45 (previous worker), after a SILENT LOSS at 00:48 (galaxy_subhalo/src017, s_stop 0.03", ck: Newton from one
  root's cell converged to the neighbouring root 0.009" away and the cell counted as resolved): the NumPy ball test
  (Krawczyk / Kantorovich) was ported into the finish. A final cell is now resolved only if it is certified-unique
  (ball around the Newton point holds exactly one root of the exact model and covers the cell) or certified-empty
  (cut test). Every result before 00:49 on the 29th is stale.
- 09:45 (this phase): `ball_test=True` constructor option (default, unchanged behaviour); `False` (config suffix `nb`)
  restores the pre-fix finish, ONLY to time the ball test. 09:53: `static_cost` gained ball-test and cut-test counts
  (dictionary entries only; no change to the solve). The wild_galaxy runs of 00:55-01:04 therefore remain valid and
  were not re-run.

### 1. src017: lost at s_stop 0.03", but flagged

Re-run of galaxy_subhalo at K256_s0.03_ck_kn32 with the fixed code: src017's root (|mu| 1.19, 0.020" from a
subhalo centre, 0.009" from its neighbour) is still not returned, but the problem is FLAGGED (n_unresolved = 5). All
5 unresolved cells are within the singular zone, so the "strict" flag of phase 1 misses it (strict-silent 2 at
s_stop 0.03": src017 and src027). Same at K = 32-256. At s_stop 0.01" src017 is FOUND in every config (and flagged,
9 unresolved cells, outside the singular zone). **The strict flag is unsafe and should be dropped; use the plain flag.**

### 2. The 18-set grid with the fixed finish (1,442 accepted problems, 4,746 roots with |mu| > 0.1)

| config | lost in field | SILENT | silent, strict flag | overflow | Newton overflow | n_unres>0 | non-singular | peak kept | median per-problem peak |
|---|---|---|---|---|---|---|---|---|---|
| K256_s0.01_ck_kn32 | 0 | **0** | 0 | 0 | 0 | 127 | 59 | 80 | 12 |
| K256_s0.01_cf_kn32 | 0 | **0** | 0 | 0 | 0 | 127 | 59 | 137 | 18 |
| K128_s0.01_ck_kn32 | 0 | **0** | 0 | 0 | 0 | 127 | 59 | 80 | 12 |
| K64_s0.01_ck_kn32 | 0 | **0** | 0 | 4 | 0 | 127 | 59 | 80 | 12 |
| K32_s0.01_ck_kn32 | 1 (flagged, overflow) | **0** | 0 | 37 | 0 | 127 | 59 | 80 | 12 |
| K256_s0.03_ck_kn32 | 2 (flagged) | **0** | 2 | 6 | 6 | 324 | 171 | 80 | 12 |
| K128_s0.03_ck_kn32 | 2 (flagged) | **0** | 2 | 6 | 6 | 324 | 171 | 80 | 12 |
| K64_s0.03_ck_kn32 | 2 (flagged) | **0** | 2 | 8 | 6 | 324 | 171 | 80 | 12 |
| K32_s0.03_ck_kn32 | 3 (flagged) | **0** | 2 | 37 | 0 | 324 | 171 | 80 | 12 |

Zero spurious and zero duplicate images in all 162 set x config runs. The 8 field_edge roots outside the field are
lost in every config (outside the contract, as in phase 1); two_plane is refused (30 problems). The losses: the two
galaxy_subhalo roots above at s_stop 0.03" (both flagged by n_unresolved), and high_mag_pandora/s03 (|mu| 1.53) at
K = 32 (flagged by overflow). Per set at the recommended K128_s0.01_ck_kn32:

| set | accepted | roots | lost in field | SILENT | overflow | n_unres>0 | peak kept | median peak | max cells needing Newton |
|---|---|---|---|---|---|---|---|---|---|
| galaxy | 60 | 118 | 0 | 0 | 0 | 4 | 18 | 6 | 10 |
| galaxy_subhalo | 60 | 172 | 0 | 0 | 0 | 16 | 26 | 12 | 16 |
| simple | 82 | 240 | 0 | 0 | 0 | 0 | 38 | 12 | 5 |
| viz_cluster | 22 | 77 | 0 | 0 | 0 | 0 | 25 | 17 | 6 |
| pandora | 21 | 90 | 0 | 0 | 0 | 3 | 64 | 29 | 13 |
| field_edge | 40 | 152 | 0 (8 outside field) | 0 | 0 | 0 | 16 | 7 | 6 |
| galaxy_fresh | 150 | 310 | 0 | 0 | 0 | 6 | 17 | 6 | 11 |
| galaxy_subhalo_fresh | 150 | 454 | 0 | 0 | 0 | 32 | 27 | 12 | 12 |
| high_mag_pandora | 8 | 54 | 0 | 0 | 0 | 1 | 80 | 42 | 12 |
| high_mag_viz | 30 | 81 | 0 | 0 | 0 | 0 | 47 | 16 | 6 |
| member_size | 120 | 651 | 0 | 0 | 0 | 23 | 38 | 19 | 27 |
| member_sweep | 147 | 833 | 0 | 0 | 0 | 16 | 30 | 18 | 10 |
| open_fold_cluster | 216 | 672 | 0 | 0 | 0 | 8 | 79 | 9 | 20 |
| open_fold_galaxy | 216 | 520 | 0 | 0 | 0 | 18 | 41 | 11 | 16 |
| simple_fresh | 40 | 122 | 0 | 0 | 0 | 0 | 44 | 12 | 5 |
| smooth_control | 60 | 130 | 0 | 0 | 0 | 0 | 16 | 2 | 5 |
| two_plane | 0 (30 refused) | - | - | - | - | - | - | - | - |
| viz_cluster_fresh | 20 | 70 | 0 | 0 | 0 | 0 | 27 | 16 | 5 |
| **total** | 1,442 | 4,746 | **0** | **0** | **0** | **127 (8.8 %)** | 80 | 12 | 27 |

K = 256 gives identical rows. All nine configs per set are in `phase2_tables.md`. The loads during the grid were
6-25 (other sessions on the laptop), so its wall times are not timings.

### 3. Wild prior draws with the fixed finish (no tuning on these sets)

| set | K | overflow | n_unres>0 | peak kept median / p95 / p99 / max | max cells needing Newton |
|---|---|---|---|---|---|
| wild_galaxy (1,200) | 64 | 1 (0.1 %) | 72 (6.0 %) | 7 / 19 / 26 / 75 | 23 |
| wild_galaxy | 128 / 256 / 512 | 0 | 72 (6.0 %) | same | 23 |
| wild_cluster (400) | 64 / 128 / 256 / 512 | 0 | 0 | 13 / 26 / 32 / 34 | 5 |
| wild_pandora (700) | 64 | 8 (1.1 %) | 46 (6.6 %) | 11 / 43 / 68 / 99 | 18 |
| wild_pandora | 128 / 256 / 512 | 0 | 46 (6.6 %) | same | 18 |

Before the fix the unresolved counts were 15, 0 and 17 (those runs are in `wild/old_noball/`, stale).

### 4. Silent-loss check against the uncapped NumPy Certified solver

NumPy `solve_certified` (mode full, precision 0.001", no cap) on every problem flagged at ANY K plus a seeded random
subsample (seed 42), compared at 1e-3", roots with |mu| > 0.1 inside the field:

| set | problems compared (flagged + random) | NumPy roots | JAX lost, K = 64 / 128 / 256 / 512 | SILENT | JAX extra | NumPy unresolved |
|---|---|---|---|---|---|---|
| wild_galaxy | 225 (73 + 152) | 432 | 0 / 0 / 0 / 0 | **0** | 0 | 0 |
| wild_cluster | 150 (0 + 150) | 472 | 0 / 0 / 0 / 0 | **0** | 0 | 0 |
| wild_pandora | 205 (55 + 150) | 588 | 0 / 0 / 0 / 0 | **0** | 0 | 2 problems |

No root is lost even in the flagged problems: at s_stop 0.01" every flag on the wild sets is a failure to certify, not
a missed image.

### 5. What the flags are

Classes per unresolved cell (`classify_flags.py`; d = distance to the nearest zero-core centre, b its Einstein radius
or b0, final cell side s = 0.00625" galaxy / 0.0078" cluster): `singular_centre` (d <= R + s: the cell contains or
touches the centre), `near_centre_cut` (d <= 0.3 b: next to the centre, where a source near that profile's cut has
its central / member image, |mu| ~ d / b), `near_ring` (near-ring draw), `caustic_pair` (|mu| >= 10 at the cell or
two roots in reach), `other`. A problem takes the first class among its cells. "Bright" = a reference root with
|mu| > 0.1 inside the unresolved cells.

| class | wild_galaxy | wild_pandora | wild total | of which bright root in cells | faint root only (|mu| <= 0.1) | no root | 18 sets (K128) | 18 sets: bright / faint / none | verdict |
|---|---|---|---|---|---|---|---|---|---|
| singular_centre | 11 | 20 | 31 | 0 | 19 | 12 | 57 | 12 / 10 / 35 | conservative (largely) |
| near_centre_cut (galaxy: SIE cut; cluster: member cut circle) | 53 | 26 | 79 | 19 | 60 | 0 | 32 | 16 / 16 / 0 | mixed: warranted when the central image has |mu| > 0.1 (19 wild, 16 grid), else conservative |
| near_ring | 0 | 0 | 0 | - | - | - | 0 | - | the 10 flagged ring draws are all flagged at the lens centre (9 near_centre_cut, 1 singular_centre), not on the ring |
| caustic_pair | 8 | 0 | 8 | 8 | 0 | 0 | 27 | 27 / 0 / 0 | warranted (close bright pairs, |mu| 30-700) |
| other | 0 | 0 | 0 | - | - | - | 9 | 9 / 0 / 0 | warranted (bright image 0.3-0.65 b from a subhalo / member) |
| overflow (K = 64 only) | 1 | 8 | 9 | - | - | - | - | - | warranted by construction; none at K >= 128 |
| unclassified | | | | | | | 2 | | open_fold_galaxy problems the loader no longer rebuilds (see "Surprises") [P3: the loader rebuilds all 216 again] |

wild_cluster raised no flag. In no flagged problem did JAX miss a bright root (s_stop 0.01"); at s_stop 0.03" the
flag protected 2 real losses (section 1). Reading: the flag is a real risk where a bright image sits in a cell the
per-cell finish cannot certify (close pairs, images in a steep local field, central images just above |mu| = 0.1); it
is conservative for cells on a zero-core centre, which never held a bright root here. The rise from 15 to 72 on
wild_galaxy is almost entirely the near-centre class: the central image of a source near the SIE cut (|mu| median
0.045) sits 0.01-0.1 b from the centre, where Newton converges but K_B ~ C_M / d^2 is too large for the ball test at
this cell size. The pre-fix finish accepted those cells without proof.

### 6. Fallbacks for flagged problems (re-solve with Newton on 64 slots)

| set | flagged at K256_s0.01_ck_kn32 | clear at K = 1024 | clear with 2 more levels (K 256, s_stop 0.0025") | lost vs NumPy after fallback |
|---|---|---|---|---|
| wild_galaxy | 72 | 0 | 40 (near_centre 32, caustic 6, singular 2) | 0 |
| wild_pandora | 46 | 0 | 26 (near_centre 22, singular 4) | 0 |

K = 1024 cannot help: none of these flags is an overflow. The overflow problems (K = 64: 1 galaxy, 8 Pandora) have no
overflow at K >= 128. Two more levels clear 66 / 118 (56 %); what remains is mostly cells on a zero-core centre and
near-centre cells. Not run: fallbacks on the 127 flagged grid problems.

### 7. The member-centre cut test: what it proves

For a final or intermediate triangle T, the zero-core profile p whose centre is nearest to T's centroid is tested
(one profile per cell). A root x in T of the EXACT model needs beta = f_rest(x) - r alpha_p(x) with
f_rest = x - r sum_{q != p} alpha_q. Over T, f_rest lies within eps_rest = r sum_{q != p} (eps_q + noise_q) +
delta_fp + rounding of the linear interpolant of its vertex values F_i = T_i + r alpha_p(v_i) (eps_q: the same
proven C2/C1/C0 envelopes as the keep rule). The cell is proven empty (any |mu|) if:
- SIS: |alpha_p| = b exactly, and [dist(beta, F) - eps_rest, max_i |F_i - beta| + eps_rest] misses r b;
- dPIE with ra = 0 (`dPIEMassB0Sph`, `dPIEMassSph`): |alpha_p| in [a(D), a(d)] (a decreasing, a(0) = b0), same
  interval test;
- SIE (`Isothermal`): alpha_p is degree-0 homogeneous, so alpha_p(x) lies on the curve alpha_p(phi); the curve is
  sampled at 720 angles, and the cell is excluded if beta + r alpha_p(phi_k) stays further than eps_rest + r (C_L pi /
  720 + SIE noise) from the triangle F.
Not covered: NFW (no deflection singularity), cored dPIE (regular), shear, any other family; multiple planes. A vertex
exactly on c_p uses f_rest = c_p - r R_p with R_p the other profiles' deflection at c_p.

Property test, re-run with the current code (`test_cut_jax.py --models 60 --cells 500`, random cluster host + 2
zero-core dPIE + SIS + SIE + cored dPIE + shear, r_j U(0.5, 1)): planted roots in 30,000 cells (SIS 14.8k, SIE 15.1k
and dPIE 30.1k cells over both tests): 3 cells excluded holding a root of the IMPLEMENTED model, 0 holding a root of the
exact model. The 3 are SIE roots at 1.08, 1.15 and 1.26e-7" from the centre, created by the library's 1e-16
regulariser (|mu| ~ 1e-7) [P4: 0 after the removals]. Dense search: 0 roots in 5,639 excluded cells. **The previous worker's result is confirmed.**

### 8. Cost of the fixed finish

Static cost per source (s_stop 0.01", Newton on 32 slots; eval-equivalents count a jacfwd as 3):

| case | K | search points | Newton eval-equiv | Newton share | total eval-equiv | search bound evals | ball-test bound evals | cut-test cells | SIE cut-curve point-triangle distances |
|---|---|---|---|---|---|---|---|---|---|
| galaxy (P 2) | 128 | 2,304 | 1,280 | 36 % | 3,584 | 6,144 | 64 | 3,807 | 2.7 M |
| galaxy | 256 | 4,608 | 1,280 | 22 % | 5,888 | 12,288 | 64 | 6,879 | 5.0 M |
| viz_cluster (P 13) | 128 | 3,072 | 1,280 | 29 % | 4,352 | 53,248 | 416 | 9,937 | 0 (no SIE) |
| viz_cluster | 256 | 6,144 | 1,280 | 17 % | 7,424 | 106,496 | 416 | 14,033 | 0 |
| pandora (P 191) | 128 | 3,072 | 1,280 | 29 % | 4,352 | 782,336 | 6,112 | 12,545 | 0 |
| pandora | 256 | 6,144 | 1,280 | 17 % | 7,424 | 1,564,672 | 6,112 | 16,641 | 0 |

(`static_cost_phase2.json`; its curve column counts every cell, but only SIE lenses evaluate the curve.) The ball
test adds K_newton x P bound evaluations, under 1 % of the search's bound work. The cut test is evaluated on every
cell at every level, and for an SIE it measures 720 curve points against each cell.

Warm time per source, backend B, fp64 CPU, 5 warm-ups + median of 20 calls, 12:31-12:42 (1-minute load before each
block 0.8-3.96, all below 4; it includes the timing process's own threads; after-block loads up to 7.3 are noted):

| case | config | 1 source, ms (load) | all S sources, per source, ms (load) | compile s |
|---|---|---|---|---|
| galaxy | K128 kn32, no cut, ball | 1.20 (0.8) | 0.70, S 60 (0.8) | 1.5 |
| galaxy | K128 kn32, no cut, no ball | 0.91 (0.8) | 0.70 (0.8) | 1.2 |
| galaxy | K128 ck kn32, ball | **44.1** (0.9) | **57.0** (0.9; 5.3 after) | 2.1 |
| galaxy | K128 ck kn32, no ball | 44.9 (3.9) | 57.0 (3.6; 6.5 after) | 2.2 |
| galaxy | K256 ck kn32 | 77.2 (4.0) | 101 (4.0; 7.3 after) | 2.1 |
| galaxy | K256 kn32, no cut | 1.70 (3.7) | 1.05 (3.7) | 1.3 |
| viz_cluster | K128 kn32, no cut / no ball | 8.69 / 8.67 (3.6 / 3.4) | 7.16 / 7.23, S 2 | 2.7 |
| viz_cluster | K128 ck kn32 / no ball | 13.5 / 12.9 (3.2 / 3.1) | 11.1 / 11.1 | 3.0 |
| viz_cluster | K256 ck kn32 / no cut | 19.2 / 12.2 (2.9 / 2.5) | 14.6 / 10.0 | 3.1 |
| pandora | K128 kn32, no cut / no ball | 80.6 / 83.2 (2.4 / 2.7) | 26.7 / 28.5, S 7 | 3.1 |
| pandora | K128 ck kn32 / no ball | 90.4 / 82.2 (3.7 / 3.9) | 31.6 / 29.1 (load after 4.1-4.6) | 3.8 |
| pandora | K256 ck kn32 / no cut | 96.1 / 88.6 (3.8 / 3.9) | 59.0 / 43.3 (after 4.4-4.7) | 5.0 |

Phase-1 reference (`timing.json`, K128, no cut, Newton on all 128 slots): galaxy 1.71 / 1.12, viz 12.2 / 9.3, Pandora
112 / 41 ms. **The ball test adds nothing measurable on galaxy and viz (S > 1) and about 10 % on Pandora (90 vs 82
ms).** The cut test is the cost: x37-80 on the galaxy (SIE: 44-57 ms against 0.7-1.2 ms), +55 % on viz_cluster,
+12-18 % on Pandora. Without the cut test, Newton on 32 slots makes every case faster than phase 1. Earlier timings
of this session under load 3.8-4.0 before / 9-16 after (`timing_p2.log`, `timing_p2b.log`) agree in pattern and are
not quoted.

### 9. Recommendation

**K = 128, s_stop = 0.01", cut test in the keep rule (`ck`), Newton on 32 slots; a flagged problem is re-solved with
two more levels (K 256, Newton 64), an overflowed one at K = 512.** Reasons:
- Lossless and with 0 silent losses on the 18 sets (1,442 problems) and on the 580 NumPy-checked wild problems; 0
  spurious, 0 duplicates.
- No overflow on any of 1,442 + 2,300 problems at K = 128: peak kept 80 (grid) and 99 (wild_pandora); with the cut
  test only in the finish (`cf`) the peak is 137 and K = 128 would overflow. K = 256 gives identical results at
  1.3-2x the cost.
- Newton on 32 slots: at most 27 cells needed it (member_size; wild 23). Margin is thin; overflow is flagged, not
  silent.
- s_stop 0.03" loses 2 roots (flagged) and flags 324 problems against 127; 0.01" loses none.
- Flag rates at this setting: 18 sets 8.8 %; wild galaxy 6.0 %, wild 13-profile cluster 0 %, wild Pandora 6.6 %;
  overflow 0. About half clear with the 2-level fallback.
- [P3: fixed by compaction + a hierarchical SIE curve test with identical results on the tuning sets; Phase 3 section 2] Cost caveat: as implemented, the SIE cut test makes the galaxy 40-80x slower. The cut need only run on cells near
  a zero-core centre (the NumPy solver tests cells within R + 4 s of a centre); this was not built or measured here,
  and must be validated on the tuning sets before use.

### Removable once the PyAutoGalaxy mass-profile centre fix lands [P4: all removed in phase 4, each with evidence; old behaviour behind `centre_workarounds=True` / token `wa`]

Conditional on what the fix changes (filed in Mind, `draft/bug/autogalaxy/pyautogalaxy_mass_profile_centres_deflections_ar.md`):
- SIE 1e-16 regulariser: the noise term 2 C_A 1e-16 / (q^2 r^2) (keep rule, cut-test curve error); the
  implemented-model-only roots at ~1e-7" in the property test. The ball test's point noise (`_noise_pt`, profiles x
  1e-9 + delta_fp) does not include this term today; it matters only within ~2e-3" of an SIE centre, where kappa >= 1
  already rejects the ball, but it is a gap in the proof until the regulariser goes.
- NFW zero guard below 1e-6 rs: the jump term amp a_u(1e-6), and the near-centre growth
  64 eps amp (|ln x/2| + 2) / min(x, 1) if the fix makes the centre precise.
- dPIE 0/0 at the exact centre: the non-finite-vertex keep, the on-centre branch of `cut_exclude`
  (f_rest = c_p - r R_p) and `singular_setup`'s R_p; the cancellation noise 16 eps K (Sa+Ss)/r + 8 eps A_max only if the
  fix uses a cancellation-free form.
- The exact-minimum-vertex-distance replacement below 1e-6" and the "uncapped" library noise of backend A: backend A
  could then use the same capped noise as backend B, and backend B's stable local formulas (cancellation-free dPIE,
  NFW without guard and with the small-x h(x)) become redundant if the library adopts equivalent forms.

### Surprises and problems

- **The cut test, not the ball test, is the cost.** It was added at 23:28 and never timed; on the galaxy it makes the
  solver 40-80x slower.
- **The strict flag misses real losses** after the fix (s_stop 0.03"); only the plain flag is safe.
- [P3: cause found: not run-to-run nondeterminism but the shared PyAutoGalaxy checkout moving at 10:19 / 11:21; loaders now take betas from the truth files and raise on a mismatch; see Phase 3 section 1] **Problem generation is not bit-reproducible:** at 12:2x `run_validation.load_problems` dropped 24 open_fold_galaxy
  and 143 open_fold_cluster problems (beta differs from the truth file by > 1e-9), while the grid sweeps of 09:45-10:10
  loaded all 216 of each. The grid results are therefore complete, but any re-run may silently test fewer problems.
  The caustic finder behind `cases_targeted.open_fold_problems` is the likely source; not investigated.
- The laptop load was 6-25 for most of the session (other sessions), so only the 12:31-12:42 block gives timings.

### Not done or not proven

1. Fallbacks were run on the wild sets only, not on the 127 flagged grid problems.
2. The cut test is applied with the nearest zero-core profile only; a cell between two close centres is tested
   against one of them (sound, possibly weak).
3. The ball test uses the jax-mode envelopes (tables with safety factors), as in phase 1; [P4: gap closed, regulariser removed] see the SIE-regulariser gap
   above.
4. Timings: CPU only, one quiet block; backend A not re-timed; the library baseline not re-timed.

## Phase 3 (2026-11-29): reproducibility, cheap cut test, proven-faint cells, frozen validation

Worker: Opus 5.5. Full tables: `results/cluster/image_plane/point_solver/certified_jax/phase3_tables.md` (+ `.json`). Milestones:
`results/cluster/image_plane/point_solver/_progress_certified_jax.md` from 12:58. **No silent loss anywhere in phase 3**: 18 grid sets (1,442 problems,
4,746 roots), 3 wild sets against uncapped NumPy (595 problems), every fallback.

Library provenance. PyAutoGalaxy (shared checkout, not touched by me) moved during the day: 5a2968f7 (truth files,
phase 1 / 2 grid), 36a3760a (pulled 10:19), 458c332c (11:21), bf4d9552 (14:46, the end of the mass-profile centre
work). Part A diagnosis ran on 5a2968f7 / 36a3760a / 458c332c (git-archive snapshots in the scratchpad). The
exploratory part-B sweeps of 12:55-13:06 ran on 458c332c and are superseded. **Every number in sections 2-6 below
(tuning-set identity, property tests, frozen validation, NumPy reference, fallbacks, timings) was computed on
bf4d9552.** Truth files stay valid under bf4d9552: re-converging every accepted truth root (|mu| > 0.1) of the five
tuning sets with Newton on the current library moves it by at most 2.9e-11" (simple; galaxy 5e-15", subhalo 1.7e-14",
viz 5.3e-13", Pandora 4.4e-12"; `truth_vs_library_phase3.json`), 8 orders below the 0.01" matching tolerance. The
library's SIE regulariser is gone in bf4d9552 (library `Isothermal` equals the closed form to the bit from 1e-9" to
1e-3"; 5a2968f7 differed by 0.43 at 1e-8"). [P4: removed in phase 4] Nothing in the solver was removed: backend B keeps its own 1e-16 SIE term
and every noise term (as instructed).

### 1. Part A: the harness fault

**Cause.** Not import order, threads or a cache: the shared PyAutoGalaxy checkout changed under the project between
the 09:45-10:10 sweeps and 12:20 (pull at 10:19 of #769 phase 2: dPIE deflection rewritten in a cancellation-free
form, ExternalShear made polynomial; pull at 11:21 of #771). `cases_targeted.find_caustics` evaluates det A by finite
differences on a 2,500^2 grid and refines with a finite-difference Newton, which amplifies the round-off change:
open_fold_galaxy betas move by up to 8.6e-9" (24 / 216 above 1e-9"), open_fold_cluster by up to 1.9e-7" (143 / 216).
Evidence: with the 5a2968f7 snapshot first on `PYTHONPATH` all 18 sets regenerate the truth betas with max difference
exactly 0 (also single-threaded OMP / BLAS / XLA, and with `jax_enable_x64` imported first); with 36a3760a,
458c332c or bf4d9552 the 24 / 143 mismatches reproduce exactly. Every entry point already had x64 on (autoarray sets
it). Other sets drift by at most 6.2e-10" (Pandora; below the old 1e-9" cut but only 1.6x under it), wild sets by at
most 6.2e-11".
**Fix.** The truth file is the problem definition. `truth.freeze_sources` (used by `run_validation.load_problems` and
`run_certified_jax.load_set`; the tuning-set path had no beta check at all) replaces each regenerated beta by the
truth beta and raises `ProblemSetMismatch` if any regenerated problem lacks truth, any truth entry is not
regenerated, or any regenerated beta is more than 1e-6" from the truth one; it prints the drift. Wild sets: frozen
betas in `results/cluster/image_plane/point_solver/truth/sources/wild/<set>__sources.json` (from 5a2968f7, the phase-2 library), used by
`cases_wild.get_wild`, same refusal rule. Truth files untouched, no regeneration needed. All 216 + 216 open-fold
problems load again; negative tests (a beta moved by 1e-5", a truth entry removed) raise. Diagnostic:
`archive/2026/12/point_solver_robust/check_repro.py`.

### 2. Part B: the cut test made cheap

Two compactions plus a cheaper SIE evaluation (`CertifiedJax(cut_C, cut_Cr, sie_refine)`, config tokens `ccC`, `crN`,
`srM`; `_cut`, `cut_exclude(skip_sie, sie_refine)`):
1. Radial tests (SIS, zero-core dPIE) only on the kept cells, gathered into C_r static slots (frozen: 256).
2. SIE-coded cells first get a radial pre-test with |alpha_p| in [a_min - err, a_max + err] (a_min, a_max: extreme
   moduli of the 720 curve samples). Every sample lies in that annulus, so a radial exclusion implies the
   720-sample directional exclusion: it only skips work.
3. The directional SIE test runs only on the SIE-coded kept cells the pre-test did not exclude, nearest first, at most
   C in C static slots (frozen: 32). More than C_r kept cells or more than C SIE candidates sets `cut_overflow`, folded
   into `overflow`; untested cells stay kept, which is sound.
4. Hierarchical curve test (`sie_refine` 4). **Proof of the margin.** h(phi) = dist(beta + r alpha_p(phi), F). On the
   circle of radius b, |d alpha_p / d phi| <= C_L (the same C_L as the phase-2 sampling error C_L pi / 720), and the
   distance to a fixed triangle is 1-Lipschitz, so h is r C_L-Lipschitz in phi. The 720 samples are cut into 24 blocks
   of 30; every sample in a block is within pi / 24 of the block's centre sample. A block with
   h_c - r C_L pi / 24 > thr (thr = eps_rest + r sie_err, the phase-2 threshold) therefore has all 30 samples above
   thr. The 4 unsafe blocks with the smallest h_c are evaluated sample by sample. The cell is excluded iff every block
   is safe or fully evaluated above thr, and at most 4 blocks are unsafe; otherwise it is not excluded. This is the
   phase-2 predicate on the same 720 samples, never stronger, identical whenever at most 4 blocks are unsafe; cost
   24 + 4 x 30 = 144 distances instead of 720.
Settings: C = 32 because the most SIE candidates left after the pre-test on any tuning problem is 20 (C = 16
overflows on 3 galaxy and 2 subhalo problems); C_r = 256 because the largest pre-cut kept count on the tuning sets is
99 (Pandora), and C_r = K = 128 leaves a thin margin (identical results, measured below).
**Identity on the tuning sets (bf4d9552):** `K128_s0.01_ck_kn32_cc32_sr4_cr256` and `..._cc32_sr4` against `ck`: same
returned images (one-to-one at 1e-9"), same overflow and n_unresolved in every problem of all 5 sets, 0 cut overflow.
`ck` itself on bf4d9552 equals the phase-2 `ck` (flags per problem).
**Property test** (`test_cut_jax.py --phase3`, the shipped path: radial pre-test OR hierarchical test): 300 models x
500 cells: 150,000 planted-root cells, 0 exclusions with the exact-model root; [P4: 0 after the phase-4 removals] 17 with an implemented-model-only root
(all SIE, r <= 1.65e-7" from the centre, made by backend B's own 1e-16 regulariser, so they still appear on
bf4d9552); dense search 0 roots in 27,656 excluded cells; 0 cells excluded by the new path and not by the 720-sample
test, 2 the other way (more than 4 unsafe blocks). Same result on 60 x 500 (3 / 0 / 0 in 5,638).

Static cost per source (`static_cost_phase3.json`; search and Newton unchanged: galaxy 3,584 eval-equiv, viz and
Pandora 4,352):

| case | config | cut-test cells | SIE curve point-triangle distances | proven-faint cells |
|---|---|---|---|---|
| galaxy (P 2) | ck | 3,807 | 2.74 M | - |
| galaxy | frozen | 1,792 | 32,256 (85x fewer) | 32 |
| viz_cluster (P 13) | ck / frozen | 9,937 / 2,304 | 0 (no SIE) | 32 |
| Pandora (P 191) | ck / frozen | 12,545 / 2,304 | 0 (no SIE) | 32 |

Warm time per source, [P4: superseded by the quiet 2026-11-30 block in Phase 4] backend B, fp64 CPU, 5 warm-ups + median of 20, 16:03-16:10, 1-minute load before each block
2.9-4.0 but after-block loads up to 9.6 (other sessions); absolute numbers are about 1.5-2x the phase-2 12:31 block,
so compare within the table only:

| case | config | 1 source, ms | all S sources, per source, ms | compile s |
|---|---|---|---|---|
| galaxy | no cut | 1.73 | 1.70 (S 60) | 2.7 |
| galaxy | ck (phase 2) | 79.9 | 95.6 | 4.1-5.9 |
| galaxy | cc32 sr4 cr256 | 5.32 | 3.05 | 4.6 |
| galaxy | cc32 sr4 (C_r = 128) | 7.74 | 4.21 | 6.5 |
| galaxy | **frozen** (+ faint) | **5.19** | **3.11** | 5.8-10.9 |
| viz_cluster | no cut / ck / frozen | 17.4 / 18.0 / 15.4 | 13.7 / 14.7 / 18.8 (S 2) | 7-8 |
| Pandora | no cut / ck / frozen | 120 / 123 / 125 | 37.6 / 51.0 / 45.6 (S 7) | 6-9 |

The galaxy cut overhead drops from x47-56 to x1.8-3 over no cut. It is not back to the no-cut figure: about 1.4 ms
per source at S = 60 remains (the second compaction and the 144-point test on up to 32 slots at each of 7 levels).
The C_r = 128 row being slower than C_r = 256 is noise. On viz and Pandora the differences are inside the noise of
this block. An earlier block at 13:04 (load 3.0-4.0; a superseded variant, C = 64, all-cell radial tests) gave galaxy
0.98 / 0.70 ms without the cut, 44 / 56 with ck, 8.9 / 2.75 with the variant.

### 3. Part C: proven-faint cells

`faint_cells` (`solver_certified_jax.py`), option `mu_faint` (token `mfU`). It runs on the K_newton final cells; an
unresolved cell that is proven faint does not count in `n_unresolved` (counted in `n_faint`; `n_unresolved_raw` keeps
the old count).
**Statement.** Let p be the zero-core profile nearest the cell's centroid g (centre c), rho the largest vertex distance
from g, d = max(|g - c| - rho, 0), D = |g - c| + rho, n(x) = (x - c)/|x - c|, t its normal.
(i) D alpha_p(x) = lam(x) t t^T + mu_p(x) n n^T on the cell, with: SIS lam = b/|x - c| >= b/D, mu_p = 0. SIE: alpha_p is
degree-0 homogeneous about c and D alpha_p is symmetric, so D alpha_p (x - c) = 0 and D alpha_p = 2 kappa t t^T with
kappa = b q / ((1 + q) psi), psi = sqrt(q^2 x'^2 + y'^2) <= |x - c|: lam >= 2 b q / ((1 + q) D), mu_p = 0. Zero-core dPIE:
a(r) = b0 (1 - r/(S + rs)), S = sqrt(r^2 + rs^2), a/r decreasing, so lam >= a(D)/D, and |mu_p| = |a'| =
b0 rs / (S (S + rs)) <= its value at d.
(ii) A = B - r lam t t^T with B = I - r D alpha_rest - r mu_p n n^T, and for 2x2 matrices
det(B - s t t^T) = det B - s n^T B n, so |det A| >= r lam_min |n^T B n| - |det B|.
(iii) B0 = I - r D alpha_rest(g) (autodiff of the backend-B formulas of the other profiles, smooth on the cell;
symmetrised, the asymmetry added to delta). ||B(x) - B0|| <= delta = r (M_rest rho + max |mu_p|) + asymmetry + 1e-8,
with M_rest the sum of the other profiles' M_up envelopes on B(g, rho) (the Lipschitz constant of D alpha, the ball
test's envelope).
(iv) |n^T B n| >= N_lo - delta, N_lo = max(|n0^T B0 n0| - 2 h w, min |eig B0| if B0 is definite), with w =
arcsin(rho / |g - c|) (pi/2 if the disc reaches c) and h half the eigenvalue spread of B0. |det B| <= |det B0| +
2 ||B0|| delta + delta^2.
Faint iff N_lo - delta > 0 and mu_min (r lam_min (N_lo - delta) - |det B0| - 2 ||B0|| delta - delta^2) > 1. Then every
point of the cell (so every root) has |mu| < mu_min in the exact model. The centre itself is not a point of the lens
map. With mu_min = 0 the class is empty by construction. Assumption, the same one the ball test makes: the autodiff
Jacobian of the smooth rest at g equals the exact one to well within 1e-8.
**Property test** (`test_faint_jax.py`, 200 models: half cluster-like as in `test_cut_jax`, half SIE + shear with an
optional SIS subhalo; 400 cells per model, side 1e-3 to 0.05", 30 % containing the centre; for every faint cell,
|det A| of the exact model at 231 barycentric points + vertices + 40 points down to 1e-7" from the centre):

| mu_min | cells faint | points checked | exact-model points with \|mu\| >= mu_min | implemented-model exceptions | smallest \|det A\| / (1/mu_min) |
|---|---|---|---|---|---|
| 0 | 0 / 80,000 | - | - | - | - |
| 0.1 | 37,573 / 80,000 | 9.37 M | **0** | 3 | 1.006 |
| 0.3 | 49,493 / 80,000 | 12.2 M | **0** | 1 | 1.007 |
| 1.0 | 58,573 / 80,000 | 14.4 M | **0** | 0 | 1.011 |

The implemented-model exceptions [P4: 0 / 0 / 0 after the removals] are SIE points 4-7e-6" from the centre, where backend B's 1e-16 regulariser
flattens det A (exact |det A| 4.5e4-2e5). The bound is tight: the closest checked point is 0.6 % above threshold.
**Effect** (frozen setting, mu_min 0.1): unresolved problems on the 18 grid sets 127 -> 107 (8.8 % -> 7.4 %); wild
galaxy unresolved 72 -> 28; wild Pandora 46 -> 35; tuning sets 23 -> 17. The class is weak where most phase-2 flags
remain: Pandora and member sets (Pandora 3 -> 3, member_size 23 -> 23, member_sweep 16 -> 16). There the rest of the
cluster makes B0 nearly singular or large next to the member, and the remaining cells hold central images above
|mu| = 0.1 or close pairs, which the class must not and does not clear. Every problem the class unflagged on the wild
sets was in the NumPy comparison (all phase-2 flagged problems are in the sample): nothing lost.

### 4. Part D: frozen validation

Frozen at 15:0x on the tuning sets only, before any unseen or wild run: **`K128_s0.01_ck_kn32_cc32_sr4_cr256_mf0.1`**
(K 128, s_stop 0.01", cut in the keep rule, Newton on 32 slots, radial cut on at most 256 kept cells, SIE directional
test on at most 32 candidates, 24 x 30 curve blocks refining 4, proven-faint at mu_min 0.1). Plain flag only.

| set group | problems | lost in field | **SILENT** | spurious | dup. | overflow | unresolved | proven-faint problems | peak kept |
|---|---|---|---|---|---|---|---|---|---|
| 5 tuning sets | 245 | 0 | **0** | 0 | 0 | 0 | 17 | 8 | 64 |
| 13 unseen sets | 1,197 (+30 two-plane refused) | 0 (8 outside the field, field_edge) | **0** | 0 | 0 | 0 | 90 | 16 | 80 |
| wild_galaxy | 1,200 | 0 of 484 NumPy roots in 240 compared | **0** | 0 extra | - | 21 (all cut overflow) | 28 | 47 | 75 |
| wild_cluster | 400 | 0 of 472 in 150 | **0** | 0 | - | 0 | 0 | 0 | 34 |
| wild_pandora | 700 | 0 of 588 in 205 | **0** | 0 | - | 0 | 35 | 24 | 99 |

Per set in `phase3_tables.md`. Wild NumPy reference: uncapped `solve_certified` (mode full, 0.001") re-run on
bf4d9552 on the phase-2 sample (every phase-2-flagged problem + the seed-42 random subsample) plus every problem the
frozen config flags (15 new, all wild_galaxy cut overflows), matched at 1e-3". Flag rates: grid 107 / 1,442 = 7.4 %
(phase 2: 8.8 %), wild galaxy 45 / 1,200 = 3.8 % (6.0 %), wild cluster 0 %, wild Pandora 35 / 700 = 5.0 % (6.6 %).
Unseen-set unresolved counts: member_sweep 16, member_size 23, open_fold_galaxy 18, open_fold_cluster 8,
galaxy_subhalo_fresh 24 (phase 2: 32), high_mag_pandora 1, galaxy_fresh 0 (phase 2: 6).

**The C = 32 limit is too small for wild galaxies:** 21 wild_galaxy problems raise cut overflow (sound, but a new flag
source; 17 have no other flag). The tuning sets never needed more than 20. Post-freeze diagnostic, not part of the
validation: with C = 64 the cut overflow falls to 1 and wild_galaxy flags to 29 (2.4 %).

### 5. Fallback: two more levels on everything still flagged

K 256, s_stop 0.0025", Newton on 64 slots, other options as frozen:

| set | flagged | clear | lost after |
|---|---|---|---|
| grid, 8 sets with flags | 107 | 62 (galaxy_subhalo 6/14, pandora 1/3, galaxy_subhalo_fresh 16/24, high_mag_pandora 1/1, member_size 14/23, member_sweep 14/16, open_fold_galaxy 10/18, open_fold_cluster 0/8) | 0 vs truth, 0 silent |
| wild_galaxy | 45 | 23 | 0 vs NumPy (45 / 45 compared), 0 extra |
| wild_pandora | 35 | 21 | 0 vs NumPy (35 / 35), 0 extra |

After the fallback 45 grid problems (3.1 %) and 36 wild problems remain flagged. open_fold_cluster's 8 are close bright
caustic pairs (phase-2 class `caustic_pair`); two more levels do not separate them.

### 6. Recommendation

`K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1`: the frozen setting with **C = 64** SIE slots, then the +2-level fallback
for flagged problems. Reasons: lossless with 0 silent losses on every grid and wild set; identical to phase-2 `ck`
results on the tuning sets apart from the faint class; galaxy cost x2-3 over no cut instead of x50; the faint class is
proven, property-tested (0 of 36 M points) and cuts flags by a fifth to a half on galaxy-scale lenses. C = 64 changes
only the overflow limit (never which cells are excluded below it), but it was chosen after seeing the wild galaxy
overflows, so it **must be re-validated** before acceptance [P4: validated on fresh draws; see Phase 4]. Cluster lenses get nothing from the faint class; their
remaining flags need either a sharper per-cell certificate or the fallback.

### 7. Surprises

- The harness fault was the library moving under the project, not nondeterminism. Every run that regenerates
  problems from the shared checkout depends on whoever last pulled.
- The radial pre-test, not the block refinement, did most of the work: after it at most 20 SIE cells per level need
  the directional test.
- The faint bound is tight (0.6 % margin on the worst checked point), and works for galaxies but hardly ever next to
  cluster members.
- On unseen wild galaxies the new overflow limit, not the cut test itself, produced new flags (21), a cost of
  tuning a static size on five sets.
- The laptop load was 17-28 for most of the afternoon (other sessions), so only the 16:03-16:10 block is usable for
  timing, and it is noisy.

### 8. Not done or not proven

1. Galaxy time is not back to the no-cut figure (3.1 vs 1.7 ms per source at S = 60 in the same noisy block). Not
   profiled further: an angular restriction of the SIE curve to the cell's angle span would be cheaper and stronger,
   but would change results; not built.
2. C = 64 is not validated (post-freeze diagnostic only). [P4: validated on fresh draws in Phase 4]
3. The faint bound relies on autodiff Jacobians of the smooth rest at one point (as the ball test does) and on the
   jax-mode envelopes; no interval arithmetic.
4. Only the nearest zero-core profile is tried per cell, for both the cut test and the faint class.
5. Timings: CPU only, one noisy block; [P4: quiet block with the library solver in Phase 4] backend A and the library solver not re-timed; no A100.
6. state.md not updated (left to the coordinator); no PyAutoPulse write-up yet.
7. The 2 NumPy-unresolved wild Pandora problems are unexamined (as in phase 2).

## Phase 4 (2026-11-29/30): workarounds removed, 64 ellipsoid slots validated on fresh draws, quiet timings

Worker: Opus 5.5. Every number below on PyAutoGalaxy bf4d9552 (checked at the start of every run block). Full tables:
`results/cluster/image_plane/point_solver/certified_jax/phase4_tables.md` (+ `.json`). Milestones: `results/cluster/image_plane/point_solver/_progress_certified_jax.md` from 16:19 on the
29th. **No silent loss anywhere in phase 4**: 18 grid sets (1,442 problems, 4,746 roots), six wild sets against the
uncapped NumPy solver (1,076 problems, 2,748 roots), every fallback.

Code: `solver_certified_jax.py` gains `CertifiedJax(centre_workarounds=False)` (config token `wa` = True), implemented as
a module switch `CENTRE_WORKAROUNDS` read at trace time (the constructor sets it at the start of each trace of its
solve; test scripts take `--workarounds`). Default = new behaviour. New: `scripts/cluster/image_plane/point_solver/test_centre_p4.py` (Part A evidence),
`scripts/cluster/image_plane/point_solver/run_phase4.py` (NumPy sample, comparisons, tables), `scripts/cluster/image_plane/point_solver/time_phase4.py` (timings);
`cases_wild.py` gains the fresh sets; the three property tests gain `--suffix` / `--workarounds`. The NumPy solver
(`solver_certified.py`, `bounds.py`) still carries its own copies of the workaround terms; it was left unchanged, as
instructed, and its numpy3 results of phase 3 (same code, same library) were reused.

### 1. Part A: the workarounds, one at a time

What the library does now was read from the source at bf4d9552 (`total/isothermal.py`, `total/dual_pseudo_isothermal_mass.py`,
`dark/nfw.py`, `dark/abstract.py:nfw_h_over_x_from`, `geometry_profiles._safe_radial_grid_from`) and measured by
`test_centre_p4.py`: 30 profiles (6 each of SIS, SIE with q 0.2-0.999 and one at 1 - 1e-5, zero-core dPIE, cored dPIE,
NFW; centres near the origin and up to 40" away), 3 directions, r = 0 and 40 radii from 1e-12" to 1e-3" plus 60 radii
from 1e-3 to 1e3 profile scales; library NumPy path, library JAX path (under jit), backend B new and old, against the
closed form in mpmath (80 digits) at the floating-point input point. `results/cluster/image_plane/point_solver/certified_jax/centre_p4.json`.
NFWMCRLudlowSph runs NFWSph's deflection code (it inherits it); it was covered by the NFWSph rows and by
`test_bounds_jax` (case profiles).

| workaround | library at bf4d9552 (NumPy and JAX) | test | decision |
|---|---|---|---|
| SIE 1e-16 regulariser in backend B's `_sie_frame` (and so in the cut-test curve, the faint test's B0, Newton) | no softening; deflection exactly 0 at the centre by a double-where (finite gradient) | library error vs mpmath <= 9.3e-16" at 0 < r <= 1e-3" (rel 1e-15); old B error 0.99" at 1e-8", 2.0" at 1e-12" | **removed**: B now copies the library form; B - library <= 1.7e-15" everywhere incl. r = 0 |
| SIE noise term 2 C_A 1e-16 / (q^2 r^2) (keep rule, `sie_err` of the cut test) | (no regulariser) | max library and B error / (16 eps C_A) = 0.30 over all radii | **removed**; 16 eps C_A kept |
| SIS / zero-core dPIE NaN at the exact centre in backend B (and the cut test's own alpha_p) | 0 at the centre (double-where), gradient finite | value 0 (NumPy and JAX), gradient finite; old B NaN | **removed**: B and `cut_exclude` return 0 there |
| non-finite-vertex keep (`~fin` in the keep rule) | - | B no longer produces NaN at any centre | **kept as a generic guard** (inert; costs nothing) |
| on-centre branch of `cut_exclude` (f_rest = c_p - r R_p) and `singular_setup`'s R_p | - | with alpha_p(c_p) = 0, F = T + r alpha_p = f_rest(c_p) exactly | **removed** (R_p still computed, unused) |
| dPIE cancellation noise 16 eps K (Sa + Ss) / r + 8 eps A_max | factor 1/(sqrt(R^2+a^2)+a) - 1/(sqrt(R^2+s^2)+s): no 0/0, no near-centre cancellation | library error vs mpmath <= 9.2e-16" near the centre; error / new noise <= 0.055 (library), 0.047 (B) | **replaced** by 32 eps K + 8 eps A_max (no 1/r) |
| NFW zero-guard jump amp a_u(1e-6) below 1e-6 r_s | `nfw_h_over_x_from`: cancellation-free below x = 0.5, exactly 0 at x = 0, no guard | library error <= 1.8e-18" at r <= 1e-3"; 0 at r = 0 | **removed** |
| NFW near-centre growth 1/min(x, 1) in 64 eps amp (\|ln x/2\| + 2)/min(x,1) | as above | error / 64 eps amp (\|ln x/2\| + 2) <= 0.064 (library), 0.059 (B) | **removed** (the \|ln\| factor kept) |
| exact-minimum-vertex-distance replacement below 1e-6" | - | no noise term diverges at a centre any more | **removed** |
| uncapped library noise of backend A vs capped B noise | library and B agree to round-off (below) | both satisfy the same new formulas | **removed**: one noise model for A and B, no cap |
| backend B's own stable formulas (cancellation-free dPIE, NFW small-x h) | the library now uses mathematically identical forms | B - library: SIS 5e-16", SIE 1.7e-15", dPIE zero-core 1.4e-15", cored dPIE 7.4e-15" (rel up to 1e-13 only far beyond r_s, where the library's difference of reciprocals cancels), NFW 8.2e-14" (rel 2e-15); library JAX - NumPy <= 1.1e-13" | **kept** (B is the project's kernel; it is now the library's formula to round-off) |

Also checked: library JAX gradient and B gradient finite at every centre; the old noise formulas were valid
(error / old noise <= 0.29) but loose. `test_bounds_jax --suffix _p4`: B vs library at r > 1e-3 scales 1.4e-13"
(phase 1 vs the old library: 1.3e-10"), per class IsothermalSph 4e-16, Isothermal 1.8e-15, dPIE 1.3e-15, NFWSph 3.4e-14,
NFWMCRLudlowSph 1.4e-13, shear 1.1e-14; backend A vs NumPy <= 7.1e-14". The ball test's point noise (profiles x 1e-9 +
delta_fp) bounds the new noise terms by orders of magnitude, so the phase-2 "SIE regulariser gap" in its proof is closed.
The SIE q-tables were not rebuilt (built with the regulariser at r = 1, a 5e-17 relative effect under their 1.01 factor).

**Reproducibility.** `centre_workarounds=True` (`_wa_p4repro`) reproduces the phase-3 `_p3e` runs of the five tuning
sets bit for bit: images at tolerance 0, flags, kept and cut counts at every level, n_faint, in every problem.

**Property tests after the removals** (`*_p4.json`, same seeds and sizes as phase 3):

| test | phase 3 | phase 4 |
|---|---|---|
| `test_bounds_jax` (15,000 triangles, 30 % containing a centre) | 0 violations | **0** violations (eps unchanged; noise is not in this test) |
| `test_cut_jax --phase3` (300 models x 500, 150,000 planted cells) | exact-model 0, implemented-only 17, dense 0 roots in 27,656 excluded | exact-model **0**, implemented-only **0**, dense 0 roots in 27,656 excluded; 0 cells excluded by the compacted path and not by the 720-sample test, 2 the other way (as phase 3) |
| `test_faint_jax` (200 x 400; mu_min 0.1 / 0.3 / 1 / 0) | exact 0 / 0 / 0, implemented 3 / 1 / 0, empty at 0 | exact **0 / 0 / 0**, implemented **0 / 0 / 0**, empty at 0; same cells faint (37,573 / 49,493 / 58,573), tightest point 1.006 x threshold |

The implemented-model-only exceptions are gone, as they should be now that the implemented model equals the exact one.

**Effect of the removals alone** (phase-3 setting, 32 slots, `_p4rm`): on all 18 grid sets 0 image differences (max
shift 1.6e-14") and 0 flag changes in 1,442 problems; on the tuning sets the kept and cut counts are identical at every
level; on the three existing wild sets identical images, flags, n_unresolved and n_faint in all 2,300 problems. Cost:
no measurable change (supplementary timing below). The workarounds were dead weight at this precision: their noise was
~1e-13 against bounds of ~1e-3.

### 2. Part B: configuration and fresh draws

Fixed at 16:39 on the 29th, before any fresh set was run: **`K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p4`** = phase-3
frozen `K128_s0.01_ck_kn32_cc32_sr4_cr256_mf0.1` with 64 SIE directional-test slots and every Part-A removal (`_p4` is a
file label only). Unchanged afterwards. Fresh sets (`cases_wild.py`, same priors and generators, new seeds; source
positions frozen in `results/cluster/image_plane/point_solver/truth/sources/wild/<set>__sources.json`): `wild_galaxy_p4` (seed 8601, 250 + 50 near-ring
models x 2 = 600 problems), `wild_cluster_p4` (8701, 100 x 2 = 200), `wild_pandora_p4` (8801, 50 x 7 = 350).

### 3. Part C: validation of that configuration

**Grid, 18 sets** (per set in `phase4_tables.md`): 1,442 accepted problems, 4,746 roots: lost in field 0 (8 outside
the field, field_edge), **silent 0**, spurious 0, duplicates 0, overflow 0 (search 0 / Newton 0 / cut 0), unresolved
107 (7.4 %), proven-faint problems 24, peak kept 80. **Per problem against the phase-3 frozen run: images match
one-to-one (max shift 1.6e-14"), and no problem's flag changed in either direction** (n_unresolved and overflow equal
in all 1,442). 64 slots changes nothing on the grid because no grid problem needed more than 32.

**Wild sets** (NumPy: uncapped `solve_certified`, mode full, 0.001"; matching 1e-3"; |mu| > 0.1 inside the field;
existing sets: the phase-2/3 sample plus every problem the configuration flags, all already solved in phase 3; fresh
sets: every flagged problem plus a seed-42 random 150 of the rest):

| set | problems | overflow search / Newton / cut | unresolved | flagged | NumPy-compared (roots) | lost | **SILENT** | extra | phase 3 flagged |
|---|---|---|---|---|---|---|---|---|---|
| wild_galaxy | 1,200 | 0 / 0 / 1 | 28 | 29 (2.4 %) | 240 (484) | 0 | **0** | 0 | 45 (3.8 %) |
| wild_cluster | 400 | 0 / 0 / 0 | 0 | 0 | 150 (472) | 0 | **0** | 0 | 0 |
| wild_pandora | 700 | 0 / 0 / 0 | 35 | 35 (5.0 %) | 205 (588) | 0 | **0** | 0 | 35 |
| wild_galaxy_p4 (fresh) | 600 | 0 / 0 / 0 | 16 | 16 (2.7 %) | 166 (356) | 0 | **0** | 0 | - |
| wild_cluster_p4 (fresh) | 200 | 0 / 0 / 0 | 0 | 0 | 150 (462) | 0 | **0** | 0 | - |
| wild_pandora_p4 (fresh) | 350 | 0 / 0 / 0 | 15 | 15 (4.3 %) | 165 (386) | 0 | **0** | 0 | - |

The fresh 13-profile cluster comparison in full: 150 problems (no JAX flags, so all random), 462 NumPy roots, JAX lost 0,
silent 0, extra 0, NumPy itself unresolved in 0. NumPy is unresolved in 2 existing Pandora problems (as in phases 2-3)
and in none of the fresh ones. On wild_galaxy the 64 slots clear 16 of the 21 phase-3 cut overflows' flags (the other 4
are also unresolved) and leave one cut overflow (`wild_galaxy/ring538/src1`, a near-ring lens, flagged, nothing lost);
images and n_unresolved are unchanged in all 1,200. On the 600 fresh galaxy problems the 64 slots never overflowed.
**64 slots are validated on fresh draws** in the sense of this brief: 0 cut overflows in 600 fresh galaxy problems, 0
silent losses in 1,076 compared wild problems.

### 4. Fallback: two more levels (K 256, s_stop 0.0025", Newton 64) on everything still flagged

| set | flagged | clear | lost after | silent after | extra |
|---|---|---|---|---|---|
| grid (8 sets with flags) | 107 | 62 (same per set as phase 3) | 0 vs truth | 0 | 0 |
| wild_galaxy | 29 | 24 | 0 of 75 NumPy roots | 0 | 0 |
| wild_pandora | 35 | 21 | 0 of 148 | 0 | 0 |
| wild_galaxy_p4 | 16 | 14 | 0 of 33 | 0 | 0 |
| wild_pandora_p4 | 15 | 8 | 0 of 54 | 0 | 0 |

Still flagged after the fallback: 45 grid problems (3.1 %; open_fold_cluster's 8 caustic pairs never clear), 5 + 14
existing wild, 2 + 7 fresh wild.

### 5. Part D: timings

One block, 2026-11-30 10:41-10:49, laptop quiet (1-minute load before each item 0.11-1.97, after 0.18-2.70; 20 s of
waiting for load < 2), fp64 CPU, warm, 5 warm-ups + median of 20 synchronised calls, per source (ms). "No member-centre
test" = `K128_s0.01_kn32_mf0.1_p4` (same K, stop, Newton slots and faint class). Library: `al.PointSolver(use_jax=True)`,
precision 0.001", |mu| > 0.1, the grid_lib.time_jax harness of phase 1; for S > 1 the single-source solve vmapped
over the sources in one jit. Full rows with p10 / p90 and loads in `phase4_tables.md`, `timing_phase4.json`.

| case (S all) | final, S 1 / S all | no member-centre test | library production (0.2" / 1.0") | library fine (0.05" / 0.25") | compile s: final / no test / lib prod / lib fine |
|---|---|---|---|---|---|
| galaxy (60) | **8.65 / 2.94** | 1.30 / 0.65 | 0.99 / 0.32 | 3.25 / 0.85 | 3.2-3.3 / 2.0-2.5 / 2.0-2.3 / 1.7-2.7 |
| viz_cluster (2) | **12.5 / 8.8** | 8.5 / 4.8 | 5.8 / 4.5 | 24.1 / 21.8 | 4.0-5.2 / 2.9-3.6 / 4.6-8.0 / 6.3-7.4 |
| Pandora (7) | **95.5 / 34.3** | 64.4 / 26.6 | 34.2 / 19.8 | 250 / 48.7 | 5.0-8.3 / 2.7-3.6 / 47-54 / 32-77 |

The library compiled on Pandora at both scales (47-77 s), well inside the 10-minute limit. The library's production-scale
numbers are for a solver that loses images on these lenses (phase 1); the fine-scale ones are the honest comparison:
the certified solver is about 3.5x the fine library on the galaxy (S = 60), and 2.5x faster than it on viz_cluster and
1.4x faster on Pandora (S = all), 2.6x faster on Pandora with one source.

Supplementary block 10:50 (load 1.1-2.6; `timing_phase4_supplement.json`), 32 slots: removals `_p4rm` vs legacy `_wa`:
galaxy 4.43 / 2.14 vs 3.92 / 2.19 ms, viz 10.6 / 7.5 vs 9.3 / 8.9 ms (S 1 / S all): **the removals change no cost
beyond noise** (and no static count). **64 slots do cost on the galaxy**: 2.94 against 2.14 ms per source at S = 60
(x1.4), 8.65 against 4.43 at S = 1 (x2) (adjacent quiet blocks); static SIE curve work doubles (64,512 against 32,256
point-triangle distances per source).

### 6. Did removing the workarounds change flag rates or cost?

No. Same images, flags, kept and cut counts on every grid problem and every existing wild problem; no measurable time
difference. Every flag-rate change in phase 4 comes from the 64 slots (wild_galaxy 3.8 % -> 2.4 %).

### 7. Surprises

- The removals are invisible in every outcome: the old noise terms were ~1e-13 against ~1e-3 bounds. Their value was
  only in the property tests, where the 17 + 4 implemented-model exceptions now vanish.
- The member-centre test still costs x4.5 per source on the galaxy at S = 60 in a quiet block (x6.7 with one source),
  not the x1.8 the noisy phase-3 block suggested; about a third of today's overhead is the move from 32 to 64 slots.
- The one remaining cut overflow on the old wild set is a near-ring lens (ring538/src1); the fresh set has none.
- The library on Pandora compiled in under 80 s (phase 1: 155 s).

### 8. Not done or not proven

1. The NumPy reference solver keeps its own workaround terms (by instruction); it agrees with the JAX solver on every
   compared problem, but its noise model was not updated or re-tested.
2. 64 slots are "validated" by 0 overflows on 600 fresh galaxy draws and 0 silent losses; that is not a bound on the
   overflow rate (one overflow in 1,800 galaxy draws so far). The overflow stays a flag, so it is never silent.
3. The member-centre test's galaxy cost was not reduced (the angular restriction of the SIE curve is still unbuilt).
4. Wall-time only on this laptop's CPU, two quiet blocks; no backend A timing, no A100.
5. The proven-faint bound still has no independent review; the SIE q-tables were not rebuilt without the regulariser.
6. `wiki/project/state.md` not edited (as instructed).
