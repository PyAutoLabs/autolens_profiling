# Certified point solver: research harness (point_solver_robust)

The harness, prototypes and analysis scripts of the research project `point_solver_robust` (2026-11-28 to
2026-12-03), moved here once by autolens_profiling#542 so its evidence can be cited at a commit. The results,
the truth files and the write-ups are in [`results/cluster/image_plane/point_solver/`](../../../../results/cluster/image_plane/point_solver/README.md);
the campaign ledger is
[`point_solver_robust_ledger.md`](../../../../wiki/campaigns/cluster/image_plane/point_solver_robust_ledger.md).

**The solvers here are research prototypes, not library code.** They are kept because they are the code the evidence
was produced with. The library version is `al.CertifiedPointSolver`
([PyAutoLens#909](https://github.com/PyAutoLabs/PyAutoLens/pull/909)); use that once it merges.

## Layout

| Path | What |
|---|---|
| `prototype/` | The solver prototypes, each labelled at the top: `solver_certified.py` (NumPy certified solver; uncapped it is the reference "tier 1"), `solver_certified_jax.py` (JAX static-shape certified solver; the frozen setting), `solver_proto.py` (lattice + Newton reference), `solver_seed.py` (the seed heuristics "Fast v1 / Adaptive v1", which failed validation), `bounds*.py`, `pie_elliptical.py`, `pie_lammin.py`, `nfw_elliptical*.py` (discard-rule bounds and stable kernels) |
| `cases*.py`, `lensmap.py` | Problem sets: the 18 phase 1-4 sets (`cases.py`, `cases_targeted.py`), wild prior draws (`cases_wild.py`), elliptical dPIE (`cases_elliptical.py`), Lenstool-scale and realistic members (`cases_phase6.py`, `cases_phase7.py`), elliptical NFW (`cases_nfwe.py`) |
| `truth*.py` | The lattice oracle on each set (`truth.compute`, using the repo's [`_oracle.py`](../_oracle.py)) and `freeze_sources`: every loader rebuilds its problems from the library and raises if a source position differs from the committed truth or frozen sources |
| `score*.py`, `adjudicate_validation.py`, `validation_report.py`, `report_*.py`, `seed_*.py`, `phase*_tables.py`, `phase7_rule.py`, `classify_flags.py`, `compare_configs.py`, `coverage_inventory.py`, `deflection_versions.py`, `ral1_compare.py`, `triangle_check.py` | Scoring (one-to-one matching against truth) and the scripts that write the summary tables |
| `run_*.py`, `ral1_run.py` | Runners, one per phase; `ral1_run.py` is the final run (`val`, `planted`, `libtruth`, `timing`, `cache`) and loads any of the 40 sets (`load_set`) |
| `test_*.py`, `time_*.py`, `kernel_vs_library_ral1.py` | Property tests of the bounds (scripts that write JSON, not pytest tests; CI does not collect them) and the timing tables |
| `review2/` | Review 2's independent references and attacks |
| `ral1_analysis/` | Reading the ral1 output (`$PSR_RAL1_OUT`, default `results/cluster/image_plane/point_solver/ral1/`) |
| `external/` | Lenstool, glafic2 and lenstronomy adapters and scoring; `external/build.sh` builds the three codes into `output/point_solver/external/` (sources and builds are not committed) |
| `check_witness.py` | The move's Witness, part 1: loads all 40 sets with their sources frozen to the committed files |
| [`archive/2026/12/point_solver_robust/`](../../../../archive/2026/12/point_solver_robust/README.md) (outside `scripts/`, so the repo's results-path tests do not scan it) | Kept unchanged, not expected to run from here: phase-specific shell scripts (`run_phase*_*.sh`, `env*.sh`, `make_snapshots*.sh`), one-off diagnostics (`_diagnostics_*/`, `phase6_diag*.py`, `exp_repairB.py`, `check_*.py`), the RAL job scripts and manifests of ral1 (`hpc/`), the first reviews' scripts (`review/`), the external-code sweep scripts and the project's `activate.sh` |

## Running

```bash
source ~/Code/PyAutoLabs/activate.sh            # or any PYTHONPATH with the five PyAuto libraries
export JAX_ENABLE_X64=1 MPLBACKEND=Agg
python scripts/cluster/image_plane/point_solver/check_witness.py
cd scripts/cluster/image_plane/point_solver && python ral1_run.py val galaxy
```

Every script imports `_paths.py` first. It puts this folder, `prototype/` and `scripts/cluster/image_plane/` (for
`_oracle`) on `sys.path`, and resolves every root inside the repo: results, truth and frozen sources under
`results/cluster/image_plane/point_solver/`, the small datasets under `results/cluster/image_plane/point_solver/data/`, external builds under
`output/point_solver/external/`. The `PSR_*` environment overrides of the project still work and are listed in its
docstring. In docstrings, `results/...` means `results/cluster/image_plane/point_solver/...`.

The bound tables (`*.npz`, 37 MB) are not committed. The prototypes build any that are missing on first use; the
sha256 of the tables every result used is in the results README.

## What changed in the move

- Code layout: `ruff format` only (the normalised AST of every file is identical before and after). The lint rules
  that would need code changes are switched off for this folder in `.ruff.toml`, so the code stays the evidence's
  code.
- Paths: the project roots (`PROJECT`, `RESULTS`, `HERE.parent / "results"`, the `PSR_*` defaults that pointed at the
  workstation, the hard-coded PyAutoGalaxy checkout) now come from `_paths.py`; the loaders read the frozen sources
  from `results/cluster/image_plane/point_solver/truth/sources/` (was `results/certified_jax/wild/`, `results/elliptical/`,
  `results/phase{6,7,8}/`); `external/build.sh` builds into `output/point_solver/external/`. Nothing else in the
  code was changed.
- `_datasets_72939f36.py` is a frozen copy of `scripts/cluster/image_plane/_datasets.py` at 72939f36, the version the
  runs used. The live `_datasets.py` has since replaced the `simple` model, so the `simple` and `viz_cluster` sets
  (whose truth was computed with the old one) import this copy. One change: it reads the committed
  `viz_cluster/positions.json` from `results/cluster/image_plane/point_solver/data/`.
- Five help or report strings (`report_certified.py`, `run_baseline.py`, `time_phase4.py`, `time_phase6.py`,
  `validation_report.py`) that named `results/<folder>` now name `results/cluster/image_plane/point_solver/<folder>`,
  because the repo test `test_results_write_destinations.py` rejects results paths outside the mirrored tree.
- `_oracle` is the repo's [`_oracle.py`](../_oracle.py), byte-identical to the copy the project used (72939f36).
