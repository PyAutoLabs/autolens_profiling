# Certified point solver: research evidence (point_solver_robust)

The evidence of the research project `point_solver_robust` (2026-11-28 to 2026-12-03): why the library's triangle
`PointSolver` loses images on cluster lenses, and a certified solver (branch and bound with a proven discard rule,
then a ball test that proves each image is unique) that returns every image inside the field or raises a flag. The
solver is being ported to the library as `al.CertifiedPointSolver`
([PyAutoLens#909](https://github.com/PyAutoLabs/PyAutoLens/pull/909)). Moved here once, after every piece had
reported, by autolens_profiling#542; the research folder was not a git repository, so nothing could cite it.

The harness and the prototypes that produced these files are in
[`scripts/cluster/image_plane/point_solver/`](../../../../scripts/cluster/image_plane/point_solver/README.md). Which
library commit each result ran at: [REVISIONS.md](REVISIONS.md). Campaign ledger:
[`wiki/campaigns/cluster/image_plane/point_solver_robust_ledger.md`](../../../../wiki/campaigns/cluster/image_plane/point_solver_robust_ledger.md).

## Headline results

Scored against an independent lattice oracle (never the triangle solver), one-to-one matching, images with
|mu| > 0.1 inside the field box. "Lost silently" = lost in a solve that raised no flag.

- **Library triangle solver, production scale (1.0" clusters, 0.2" galaxies):** loses 72 of 697 images on the five
  tuning sets and 562 of 4,129 on 13 unseen sets; at the fine scale (0.25" / 0.05") still 252 of 4,129
  ([validation_summary.md](validation_summary.md), [baseline_table.txt](baseline_table.txt)).
- **Certified solver, final frozen setting** `K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20`, final run
  `ral1` against PyAutoGalaxy 67fcc7fc ([ral1/SUMMARY.md](ral1/SUMMARY.md)): 40 sets, 6,514 problems; oracle lost
  0, silent 0, spurious 0; NumPy reference comparison on 2,705 problems lost 0, extra 0; 335 flagged (30 the refused
  two-plane set), 120 still flagged after the fallback. Identical to phases 7 and 8 set by set. Against the new
  library-tracer oracle (16 sets, 4,701 images): 2 images 1-2e-6" from the oracle root on one model, explained by
  the prototype's ellipticity clip (a model-definition difference, not a loss).
- **Planted images** (choose the image, compute its source; independent of the solver's bounds): lost only in
  flagged solves, silent 0 everywhere ([ral1/SUMMARY.md](ral1/SUMMARY.md), [phase7_summary.md](phase7_summary.md),
  [phase8_summary.md](phase8_summary.md)).
- **Two independent adversarial reviews.** The first ([review/review_jax_phase4.md](review/review_jax_phase4.md))
  found two silent-loss defects (lattice coverage, parameter domain), both fixed and validated in phase 5
  ([elliptical_summary.md](elliptical_summary.md)). The second ([review2_summary.md](review2_summary.md)) produced no
  silent loss; its one finding (a kernel-error allowance 1.2 x too small) was fixed and re-validated unchanged.
- **Cost, A100, fp64, per source** (job 419806, [ral1/timing_a100/timing_phase8.json](ral1/timing_a100/timing_phase8.json)):
  3 to 6 ms on every cluster case, 2 to 25 x faster than the library `PointSolver` on clusters; the library is 1.2
  to 2.5 x faster on a galaxy and on Pandora. Laptop CPU per-source ratios: [phase8_summary.md](phase8_summary.md).
- **External codes** (Lenstool, glafic2, lenstronomy; [external/SUMMARY.md](external/SUMMARY.md)): every external
  code loses images on the cluster sets at every setting tried, except glafic on the dPIE-only sets. The local timing
  pilot is not quotable; the one-node RAL timing (job 419805) was still pending when this was moved.

## What is where

| Path | What |
|---|---|
| `truth/<set>.json` | Lattice-oracle truth of the 18 phase 1-4 sets and the elliptical sets that had an oracle (`truth.py`, `truth_targeted.py`, `truth_elliptical.py`); `simple_sweep_inputs.json` is the cached extract of the October `simple` sweep the `simple` set is built from |
| `truth/sources/<origin>/<set>__sources.json` | Frozen source positions the loaders read and check (1e-6") for the sets without full truth: `wild/` (phase 4 wild draws, was `results/certified_jax/wild/`), `elliptical/`, `phase6/`, `phase7/`, `phase8/` |
| `truth/libtruth_67fcc7fc/` | ral1 lattice oracle on the library tracer at PyAutoGalaxy 67fcc7fc, for the 10 sets with no or partial stored truth (`ral1_run.py libtruth`) |
| `data/` | Small datasets the cases load: `a2744/` and `smacs0723/` CSVs (copied from autolens_workspace), `pandora/` (the A2744 quick-fit tracer and its loader modules), `viz_cluster/positions.json` (from autolens_profiling 72939f36); `SHA256SUMS` |
| `*_summary.md`, `*tables.md`, `validation_summary.md`, `coverage_inventory.md`, `baseline_table.txt` | The write-ups and tables, phase by phase: seed heuristics, certified NumPy, JAX phases 1-4 (`certified_jax_summary.md`, `certified_jax/phase*_tables.md`), elliptical dPIE and the review fixes (phase 5, `elliptical_summary.md`), Lenstool-scale models (phase 6), realistic members and repair (phase 7), elliptical NFW (`elliptical_nfw_summary.md`, phase 8) |
| `review/`, `review2_summary.md`, `review2/` | The adversarial reviews: algorithms and guarantees (2026-11-28), the JAX phase 4 review (2026-11-30), review 2 (2026-12-02) and its end-to-end outputs |
| top-level `*.json`, `<phase>/timing*.json`, `*tables*.json`, `static_cost*.json` and the other small JSON | Property-test results, review-fix checks, timing tables and aggregate counts the summaries cite |
| `ral1/` | The final run: `SUMMARY.md`, the compile-cache test, library vs project kernels (`kernel_vs_library.json`), A100 timing |
| `external/` | External-code comparison: `SUMMARY.md`, loss scores per code and set, deflection checks, the local timing pilot |

Paths inside the moved write-ups were rewritten to these locations (`scripts/...` to
`scripts/cluster/image_plane/point_solver/...`, `results/...` to `results/cluster/image_plane/point_solver/...`); the text is
otherwise the project's. A path that still reads `wiki/project/...`, `snap/...` or a bare `results/` in prose refers to
the research folder (`Science/development/point_solver_robust`, the human's workstation), which stays as it was.

## Not committed, and how to regenerate it

`.gitignore` in this folder keeps them out; the harness writes them here when it runs.

| What | Size in the project | Regenerate |
|---|---|---|
| Per-problem run outputs: `<phase>/val_*`, `<set>__<config>.json`, `certified_jax/*__JAXB_*`, `planted_*`, `scores/`, `seed_runs/`, `validation/<set>.json`, ral1 `val/`, `planted/`, `libtruth/` for sets that had an oracle, `stabletruth/` | about 170 MB | the runner named in each summary (e.g. `python ral1_run.py val <set>` for the final setting on any set; `run_phase7.py`, `run_phase8.py`, `run_certified_jax.py` for the phase tables) |
| NumPy reference caches `<set>__numpy*.json` | in the above | written by `run_phase6.py` / `run_phase7.py` / `run_phase8.py` when missing (the uncapped NumPy certified solver; slow on clusters) |
| Bound tables `certified_jax_tables.npz`, `elliptical_tables.npz`, `elliptical_nfw/nfw_tables.npz`, `phase6/pie_lammin_table.npz`, `phase6/pie_delta_table.npz` | 37 MB | built on first use by `build_tables` / `build_pie_tables` / `build` / `build_delta` in the prototypes (sampled maxima with safety factors); they will ship in PyAutoLens with #909. sha256 of the tables the results used: below |
| Logs, `_progress_*.md` milestone files, code snapshots (`*.before_*.py`) | small | stay in the research folder |
| `certified_jax/centre_p4.json` (phase 4 centre-workaround test, 60 KB) | | `python test_centre_p4.py`; left out because its `rows` layout breaks the repo-wide warm-up-record test (`scripts/misc/likelihood_breakdown/test/test_fixed_light_numba.py`) |
| External-code builds | 130 MB | `bash scripts/cluster/image_plane/point_solver/external/build.sh` into `output/point_solver/external/` |

sha256 of the bound tables every result used:

```
658bf8ee25dfdd55605d8671eacfd13375a74f7ae9bc3ed37c4ec5804238040e  certified_jax_tables.npz
9612234cb4f5c76bd11f27e71171d15ae5b9702e63f4ad0cb4462de34c0f71a7  elliptical_tables.npz
5d76334bc8a50e6ed83dae364fdd75ffea4dceaaef47fbfd95f967d53a1a194d  elliptical_nfw/nfw_tables.npz
3849d8db45228c23515dbae7c642cc654211cccab780a28f200706ae097726c4  phase6/pie_lammin_table.npz
2602ff18c40cd47c847b7fca8ed6c5601188b37ef5f39a3e8551f156e882f4f3  phase6/pie_delta_table.npz
```

## Reproduce the Witness

From the repo root, with the PyAuto libraries on `PYTHONPATH` and the bound tables above in place:

```bash
export JAX_ENABLE_X64=1 MPLBACKEND=Agg
python scripts/cluster/image_plane/point_solver/check_witness.py        # all 40 sets load, sources frozen
cd scripts/cluster/image_plane/point_solver
PSR_RAL1_OUT=../../../../output/point_solver/witness python ral1_run.py val galaxy   # frozen setting; also
# galaxy_subhalo, simple, viz_cluster, pandora (the five tuning sets): oracle lost 0, silent 0
```
