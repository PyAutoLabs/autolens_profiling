# Certified point solver in the profiling cells (autolens_profiling#545) ledger

**Status:** option merged (#546); canonical switch PR open: cluster/image_plane is canonically certified since 2026-12-06, point_source_image/image_plane stays triangle
**Verdict:** the certified solver finds every image (cluster: 5/5 where the triangle solver finds 4/5) at about 3x the steady-state JIT cost of the triangle solver on CPU and A100 (cluster A100 6.6 vs 2.2 ms; RAL CPU 26-29 vs 8-11 ms); caching cuts eager and compile time (cluster A100 eager 2.4 s to 0.83 s triangle, 425 to 201 ms certified) but leaves steady-state JIT unchanged
**Next:** human /prm of the canonical-switch PR; re-measure the cluster image-plane rows at the next release (until then the certified default rows are stale: CertifiedPointSolver is in no release, so they carry the source-checkout pin); refresh the RAL canonical dataset/cluster/simple (stale vs the gallery fixture)

What do the point-source and cluster image-plane likelihoods cost with `al.CertifiedPointSolver` (PyAutoLens#910) in
place of the triangle `PointSolver`, on PyAutoLens `origin/main` and on the point-fit caching branch (PyAutoLens#911)?

Campaign page: [cluster_pointsolver.md](cluster_pointsolver.md) (epic `cluster-pointsolver-speed`, part B question 5
of the reviewed plan, approved by the human 2026-12-06). Certified solver evidence:
[point_solver_robust_ledger.md](point_solver_robust_ledger.md). Mind task `certified-solver-profiling`.

## What changed in the cells

- `--point-solver {triangle,certified}` on the shared CLI (`_profile_cli.py`); `triangle` stays the default, so every
  committed canonical row and every existing submit is unchanged.
- A certified row is the cell's `certified` model variant: `_certsolver` is appended to its legacy name and
  `build_migration_map.MODEL_VARIANT_TOKENS` places it under `<setup_id>/<host_class>/certified/`, which the catalogue
  keys separately from the triangle row. (`certified` itself is not the token: older imaging stems carry the word.)
- `scripts/misc/likelihood_breakdown/point_solvers.py` builds either solver. The certified field box is the triangle
  grid's extent (`CertifiedPointSolver.for_grid`), with the same `magnification_threshold`; every other setting is the
  library default (start scale 0.4" for the 20" point field, 2.0" for the 100" cluster field; stop scale 0.01";
  slot rule R7; repair on). Each row records them in a `point_solver` block with the PyAutoLens commit.
- The certified eager path runs a jitted JAX solve, so the eager references are warmed once before timing.
- The point breakdown times the certified solve as one prefix (its lattice search and Newton finish are not triangle
  steps); the triangle step metadata and magnification-filter prefix are left out of a certified row.

### Cells the certified solver cannot run

| Cell | Why |
|---|---|
| any `--use-mixed-precision` row | the solver's contract is fp64; the cell refuses |
| any run with `jax_enable_x64` off | same |
| a tracer with mass in more than one plane in front of a source | one lens plane only (the cluster cell has one lens plane at z = 0.5 and two source planes, which is supported) |
| `point_source_source`, `cluster/source_plane` | source-plane likelihoods solve nothing (the cluster source-plane runtime refuses the flag) |

The triangle regression constant of the point runtime is not applied to a certified row (the certified solver finds
the images more precisely: log L 7.2228 vs 7.1966); its parity witness against the eager certified fit stands.

## Laptop pilot (relative numbers)

One core (this harness pins to one CPU), JAX CPU fp64, PyAutoLens `0e405271` (origin/main), 2026-12-06. Relative only.

| Cell | Solver | Eager | JIT single | vmap per call | Fused breakdown | log L | images found |
|---|---|---|---|---|---|---|---|
| point_source_image | triangle | 374 ms | 4.73 ms | 2.26 ms | 2.83 ms | 7.1966 | 4 / 4 |
| point_source_image | certified | 76 ms | 33.1 ms | 17.3 ms | 24.6 ms | 7.2228 | 4 / 4 |
| cluster | triangle | 3,920 ms | 12.1 ms | 8.46 ms | 9.37 ms | -152,787.8 | 4 / 5, 2 / 2 |
| cluster | certified | 904 ms | 48.5 ms | 40.1 ms | 44.9 ms | +29.30 | 5 / 5, 2 / 2 |

JIT compile (point runtime): triangle 8.9 s, certified 18.3 s; cluster runtime solved arm: triangle 57.3 s,
certified 54.0 s.

The cluster row is the headline: at the prior-median instance the standard triangle solver (100 x 100 @ 1.0",
decision D1) finds 4 of `point_0`'s 5 images, so the solved likelihood is -152,788; the certified solver finds all 5
(+29.30). The triangle rows Pulse holds for this cell time a likelihood that loses an image.

## RAL rows

Private library checkouts on RAL (`profiling/PyAuto_cps_main`, `profiling/PyAuto_cps_caching`), each row's
`library_revisions` checked against the checkout HEADs. Run 2026-12-06. Jobs: CPU main 421028 (array; 421017 legs 4-7
failed first on a stale RAL `dataset/cluster/simple`, replaced by the reviewed laptop fixture, then resubmitted in full),
CPU caching 421036, A100 main 421018, A100 caching 421044. All COMPLETED. The RAL CPU array tasks shared nodes, so treat
CPU rows as noisy. Laptop rows (one core) are relative. Images: images found per family (cluster `point_0`, `point_1`).
Committed rows (`results/.../certified/`) are the main-library RAL rows; caching rows are kept in the PR body and here.

| Cell | Host | Solver | Library | PyAutoLens | Eager (ms) | JIT median (ms) | vmap / call (ms) | Fused breakdown (ms) | JIT compile (s) | log L | Images | Job |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cluster | hpc_a100 | triangle | main | 0e405271 | 2,426.8 | 2.18 | 0.18 | 3.77 | 58.4 | -152,787.8206 | 4/5, 2/2 | 421018 |
| cluster | hpc_a100 | triangle | caching | 1aa331e0 | 834.5 | 2.03 | 0.19 | 2.89 | 35.6 | -152,787.8206 | 4/5, 2/2 | 421044 |
| cluster | hpc_a100 | certified | main | 0e405271 | 424.9 | 6.58 | 0.51 | 7.12 | 40.4 | 29.3045 | 5/5, 2/2 | 421018 |
| cluster | hpc_a100 | certified | caching | 1aa331e0 | 200.6 | 6.61 | 0.51 | 7.19 | 31.6 | 29.3045 | 5/5, 2/2 | 421044 |
| cluster | hpc_ral_cpu | triangle | main | 0e405271 | 3,784.0 | 10.99 | 10.65 | 10.02 | 144.0 | -152,787.8206 | 4/5, 2/2 | 421033 |
| cluster | hpc_ral_cpu | triangle | caching | 1aa331e0 | 730.4 | 7.83 | 4.24 | 12.97 | 30.6 | -152,787.8206 | 4/5, 2/2 | 421041 |
| cluster | hpc_ral_cpu | certified | main | 0e405271 | 465.6 | 29.27 | 22.73 | 25.94 | 67.5 | 29.3045 | 5/5, 2/2 | 421034 |
| cluster | hpc_ral_cpu | certified | caching | 1aa331e0 | 158.6 | 25.85 | 20.49 | 29.16 | 21.2 | 29.3045 | 5/5, 2/2 | 421042 |
| cluster | local_laptop | triangle | laptop_main | 0e405271 | 3,920.3 | 12.99 | 8.46 | 9.37 | 57.3 | -152,787.8206 | 4/5, 2/2 | – |
| cluster | local_laptop | triangle | laptop_caching | 1aa331e0 | 877.1 | 9.25 | 7.54 | 7.11 | 17.6 | -152,787.8206 | 4/5, 2/2 | – |
| cluster | local_laptop | certified | laptop_main | 0e405271 | 903.7 | 45.99 | 40.09 | 44.89 | 54.0 | 29.3045 | 5/5, 2/2 | – |
| cluster | local_laptop | certified | laptop_caching | 1aa331e0 | 292.9 | 36.68 | 28.06 | 33.83 | 16.3 | 29.3045 | 5/5, 2/2 | – |
| point | hpc_a100 | triangle | main | 0e405271 | 227.1 | 0.88 | 0.03 | 1.26 | 6.1 | 7.1966 | 4/4 | 421018 |
| point | hpc_a100 | triangle | caching | 1aa331e0 | 107.4 | 0.90 | 0.03 | 1.18 | 5.2 | 7.1966 | 4/4 | 421044 |
| point | hpc_a100 | certified | main | 0e405271 | 24.76 | 2.56 | 0.08 | 2.79 | 14.9 | 7.2228 | 4/4 | 421018 |
| point | hpc_a100 | certified | caching | 1aa331e0 | 13.54 | 2.59 | 0.07 | 2.75 | 14.5 | 7.2228 | 4/4 | 421044 |
| point | hpc_ral_cpu | triangle | main | 0e405271 | 398.5 | 3.80 | 1.98 | 2.28 | 7.3 | 7.1966 | 4/4 | 421029 |
| point | hpc_ral_cpu | triangle | caching | 1aa331e0 | 107.6 | 2.20 | 1.70 | 2.65 | 6.3 | 7.1966 | 4/4 | 421037 |
| point | hpc_ral_cpu | certified | main | 0e405271 | 53.08 | 22.21 | 16.33 | 21.22 | 17.2 | 7.2228 | 4/4 | 421030 |
| point | hpc_ral_cpu | certified | caching | 1aa331e0 | 30.97 | 27.27 | 19.13 | 26.34 | 17.0 | 7.2228 | 4/4 | 421038 |
| point | local_laptop | triangle | laptop_main | 0e405271 | 374.2 | 3.95 | 2.26 | 2.83 | 7.1 | 7.1966 | 4/4 | – |
| point | local_laptop | triangle | laptop_caching | 1aa331e0 | 95.42 | 2.66 | 1.96 | 3.04 | 4.6 | 7.1966 | 4/4 | – |
| point | local_laptop | certified | laptop_main | 0e405271 | 75.75 | 28.53 | 17.33 | 24.63 | 16.8 | 7.2228 | 4/4 | – |
| point | local_laptop | certified | laptop_caching | 1aa331e0 | 27.64 | 21.65 | 15.48 | 21.48 | 10.4 | 7.2228 | 4/4 | – |

- Certified vs triangle (main): JIT median ~3x (A100 cluster 6.58 vs 2.18 ms; point 2.56 vs 0.88 ms). The eager single
  call is much cheaper (cluster 425 vs 2,427 ms on A100), and so is the cluster compile (40 vs 58 s A100; 68 vs 144 s CPU).
- Caching (PyAutoLens#912) vs main: eager falls 2-5x for both solvers and compile falls (cluster CPU triangle 144 to 31 s).
  Steady-state JIT / vmap stay within noise, except RAL CPU cluster triangle vmap 10.7 to 4.2 ms (noisy host).

## Log

### 2026-12-06 — flag, pilots, RAL submits

Flag and cells implemented (`ccd8beca`, fix `953c0a1e`); laptop pilots of all eight legs pass. RAL: private library
checkout `profiling/PyAuto_cps_main` at the origin/main SHAs, worktree
`profiling/autolens_profiling_wt/certified-solver-profiling`; submits
`hpc/batch_cpu/submit_certified_solver_ab_main_ral_cpu_fp64` (8-leg `ral` array) and
`hpc/batch_gpu/submit_certified_solver_ab_main_a100_fp64` (one A100 job).

### 2026-12-06: caching rows, review, PR

Library-set-specific submits (`submit_certified_solver_ab_{main,caching}_*`) replaced the single pair. Caching rows
done (421036, 421044). Independent review: FINDINGS (a cell with no point solver would write a mislabelled
`_certsolver` row). Fixed in `2176ceec`: `resolve_output_paths(..., solves_points=True)` is opt-in. Re-review CLEAN.

### 2026-12-06: canonical solver per cell (the human: "do what ensures we dont lose images")

Image census at the canonical settings, PyAutoLens `0e405271`, the committed gallery fixture: triangle vs
`CertifiedPointSolver` vs the independent lens-equation oracle (`_oracle.solve`, box +-60" / h 0.1" for the
cluster, +-12" / h 0.02" for the point cell, counted inside the solver field with |mu| >= 0.1).

| Cell | Source | Observed | Triangle | Certified | Oracle | Canonical now |
|---|---|---|---|---|---|---|
| point_source_image/image_plane (runtime + breakdown) | point_0 | 4 | 4 | 4 | 4 | triangle (unchanged) |
| cluster/image_plane runtime (solved beta*) | point_0 | 5 | **4** | 5 | 5 | **certified** |
| cluster/image_plane runtime (solved beta*) | point_1 | 2 | 2 | 2 | 2 | |
| cluster/image_plane breakdown (back-traced centroid) | point_0 | 5 | **4** | 5 | 5 | **certified** |
| cluster/image_plane breakdown (back-traced centroid) | point_1 | 2 | 2 | 2 | 2 | |

The triangle misses the same image in both cluster cells: (10.36, 8.15), magnification -0.89, inside the field and
far above the 0.1 threshold (the nearest triangle image is 2.8" away). The NumPy and JAX triangle paths agree (4).

- `catalogue/solver_changes.json` declares the change (date, from, to, reason, ruling). It sets each cell's
  `--point-solver` default (`point_solvers.canonical`), a dated `point_solver_change` / `point_solver_variant`
  limitation on the cell's catalogue records, and a dated note on its dashboard trend series.
- Cluster rows: the committed certified rows (RAL CPU + A100, PyAutoLens main) are now the default variant; the
  triangle rows (and the triangle gradient witness) moved to `<host_class>/triangle/` (token `_trisolver`). A
  non-canonical gradient run is refused (`gradient.json` is the default cell's only).
- `configuration.solver` of a certified row now records the certified solver's settings (the review nit); the four
  committed certified cluster rows were relabelled in place (`configuration.solver_label_corrected`), no
  measurement changed.
- Coverage: the cluster image-plane runtime/breakdown cells read `stale` (release pin of a source checkout) until
  the next release re-measures them: no release ships `CertifiedPointSolver` yet.

