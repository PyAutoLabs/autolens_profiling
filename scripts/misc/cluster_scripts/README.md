# cluster_scripts

Times the two cluster scripts in `autolens_workspace` stage by stage, as a user runs them:

- `scripts/cluster/simulator.py`, which simulates the Simple cluster (dataset `simple`);
- `scripts/cluster/start_here.py`, the Pandora (Abell 2744) tutorial (dataset `pandora`).

These are end-to-end script times: imports, the HST cutout download, file I/O, JAX compilation,
figures and the Nautilus fit, all in one wall clock. They are not likelihood costs, and the
catalogue and the Pulse board keep them apart from the likelihood rows (`measurement:
script_stages`). The campaign ledger is
[`wiki/campaigns/cluster/scripts/cluster_scripts.md`](../../../wiki/campaigns/cluster/scripts/cluster_scripts.md).

## Run it

From the repo root, with the environment sourced:

```bash
export MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib
H=scripts/misc/cluster_scripts/time_cluster_scripts.py
python $H --workspace ../autolens_workspace --host-class local_laptop --script simulator --run cold
python $H --workspace ../autolens_workspace --host-class local_laptop --script simulator --run cached
python $H --workspace ../autolens_workspace --host-class local_laptop --script start_here --run cold
python $H --workspace ../autolens_workspace --host-class local_laptop --script start_here --run cached
```

Each run copies the workspace to a new folder (`--copy-dir`, default a temporary folder), so the
real checkout is never touched, and deletes the copy afterwards. The run kinds:

| Run | JAX compilation cache | HST cutout (`dataset/cluster/a2744/data.fits`) |
|---|---|---|
| `cold` | a new, empty folder (`--jax-cache-dir`, default `output/cluster_scripts/jax_cache/<host_class>/<script>`) | removed from the copy, so the tutorial downloads it |
| `cached` | the same folder, filled by the cold run (the run refuses an empty one) | present; `--stage-cutout PATH` copies one in where the node has no internet |

The tutorial's run stops 30 minutes after its fit starts (`--fit-cap-s`). The cap covers the fit
and every stage after it. The stage it stops is recorded as `stopped_at_cap` and later stages as
`not_reached`: they get no seconds, and nothing is extrapolated.

The harness refuses to run with `PYAUTO_TEST_MODE`, `PYAUTO_SMALL_DATASETS` or a skip flag set.

## How it times the scripts

The scripts run unmodified through `runpy.run_path`, with the copy as the working directory. A
`sys.monitoring` line monitor watches only the script's top-level code: each stage is a range of
top-level lines found by an anchor string (`STAGES` in the harness), so the stages add up to the
script's wall clock and `untimed_gap_s` checks it. Wrappers time the library calls the scripts make
(the download, the loaders, `plot_image_with_points`, `solve_with_flag`, `Nautilus.fit` and its
phases, `LensCalc.hessian_from`), and every Nautilus likelihood batch and bound is logged. If a
workspace script changes, a missing or out-of-order anchor raises rather than mis-timing it.

## What it writes

- `results/misc/cluster_scripts/<dataset>/jax_cpu_na_fp64/<host_class>/script_stages.json`: one entry
  per run kind under `runs`, with summarised values only (`wall_s`, `stages_s` for the finished
  stages, `stage_status`, the untimed gap, the cap, per-library-call totals, a Nautilus summary,
  warm point solves for the simulator) and each run's `device` block with the provenance
  (`_profile_cli.device_info_dict()`). No absolute paths. `scripts/misc/tooling/script_stages.py`
  validates the file, and `build_catalogue.py` turns each run into a `script_stages` record.
- `output/cluster_scripts/<host_class>/<script>_<run>.json` (gitignored): the full record, with
  every call and the Nautilus log.

The RAL reference rows come from `hpc/batch_cpu/submit_cluster_scripts_ral_cpu_fp64`.

Ported from `autolens_workspace_developer/cluster_tutorial_timing/` (cluster-usability phase 4a).
