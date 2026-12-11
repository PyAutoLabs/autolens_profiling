# Cluster script timings

**Status:** complete (laptop and RAL CPU rows committed; the RAL rows are current)
**Question:** How long do the two cluster workspace scripts (`scripts/cluster/simulator.py`, `scripts/cluster/start_here.py`) take end to end for a user, stage by stage, cold and with a filled JAX compilation cache, on the merged library mains?
**Pre-registered rule:** not a decision campaign: no rule gates a change. Recorded before the runs (2026-12-11, plan `p4c_plan.md`): the stage times must add up to each run's wall clock (the untimed gap is reported), a stage the tutorial's 30-min fit cap stops is recorded as stopped and never extrapolated, and the `hpc_ral_cpu` rows are the reference (laptop rows are never current).
**Verdict:** laptop rows recorded; the header rule held (every untimed gap under 0.004 s, the capped stages recorded as stopped). Against the plan's expectation the tutorial does not finish inside the 30-min cap on the laptop: cold, the fit stage completes (1592 s) and the result figures are stopped; cached, the fit stage itself is stopped. The cached run is no faster than the cold one: the JAX compilation cache held only 2 files after the cold run. On RAL CPU (the reference) the simulator takes 43.1 s cold and 38.4 s cached, and the cached tutorial's fit finishes in 1005 s, but its result figures are still stopped at the cap.
**Headline:** laptop (`local_laptop`, 2026-12-11): simulator 55.1 s cold, 52.9 s cached; Pandora tutorial stopped at the 1800 s cap both cold (1846 s wall, result figures stopped) and cached (1846 s wall, fit stopped). RAL CPU (`hpc_ral_cpu`, job 422050, 2026-12-11, current): simulator 43.1 s cold, 38.4 s cached; Pandora tutorial cached: fit 1004.9 s, result figures stopped at the cap (1835 s wall). `LensCalc.hessian_from` is called 75 times for 1191 s in that run.
**Library PRs:** none (measurement only, on the library mains PyAutoGalaxy 364e9522 and PyAutoLens 5ace3a37d, which carry phase 4b's one-Hessian critical curves)
**Profiling PRs:** autolens_profiling#554 (closes #553); reader PyAutoPulse#106 (merge first)
**Ledger:** this page; harness and method [`scripts/misc/cluster_scripts/README.md`](../../../../scripts/misc/cluster_scripts/README.md); RAL submit [`hpc/batch_cpu/submit_cluster_scripts_ral_cpu_fp64`](../../../../hpc/batch_cpu/submit_cluster_scripts_ral_cpu_fp64)
**Mind contract:** epic `cluster-usability`, phase 4c; issue autolens_profiling#553
**Next:** none in this campaign. The tutorial's remaining cost is in-fit and result-figure visualization (`LensCalc.hessian_from`), a candidate library follow-up for the cluster-usability epic.
**Fit figures:** no likelihood `fit.png` here; the scripts' own figures are a timed stage (`figures`, `result_figures`), and on the laptop the tutorial's result figures never finished inside the cap

## Why this campaign

Cluster-usability phases 4a and 4b timed the cluster simulator and the Pandora tutorial stage by
stage in `autolens_workspace_developer/cluster_tutorial_timing/` and cut the critical-curve figures
from 11 Hessians to one. On 2026-11-26 the human decided these run times belong in
autolens_profiling and on the Pulse board, as a separate `script_stages` measurement that is
never shown as a likelihood cost (Pulse reads it first, then this repo produces it).

## What a row is

`results/misc/cluster_scripts/<simple|pandora>/jax_cpu_na_fp64/<host_class>/script_stages.json`, one
entry per run kind:

- `cold`: an empty JAX compilation cache; the tutorial also downloads its HST cutout;
- `cached`: the cache the cold run filled; the cutout is present.

Each entry holds the wall clock, the finished stages' seconds, each stage's status (`complete`,
`stopped_at_cap`, `not_reached`), the untimed gap, the library-call totals and a provenance
block. The catalogue makes each entry a `measurement: script_stages` record (variant `scripts`,
the dataset as the instrument, `run` in the key).

## Phases

| Phase | Dates | Question | Pre-registered rule | Result | Jobs | PRs |
|---|---|---|---|---|---|---|
| 4c laptop | 2026-12-11 | Stage times on the laptop, cold and cached | the header rule | simulator 55.1 / 52.9 s; tutorial capped cold and cached (above) | none (laptop) | #553 |
| 4c RAL | 2026-12-11 | The `hpc_ral_cpu` reference rows | the header rule | held (untimed gaps under 0.014 s; result figures recorded as stopped); simulator 43.1 / 38.4 s; tutorial cached fit 1004.9 s, result figures capped | 422050 (`ral`, 12 CPU, 63 min) | #554 |

## Laptop rows (2026-12-11, `local_laptop`, i9-10885H, 12 logical CPUs, jax 0.12)

Simulator (`simple`), both runs complete:

| Stage | cold (s) | cached (s) |
|---|---|---|
| imports | 1.5 | 2.2 |
| grids_and_over_sampling | 0.9 | 1.5 |
| point_solves | 12.7 | 8.6 |
| imaging_simulation | 13.8 | 13.1 |
| figures | 25.9 | 27.4 |
| other stages (each under 0.1 s) | 0.1 | 0.2 |
| **wall** | **55.1** | **52.9** |

Critical curves (`LensCalc.hessian_from`): 2 calls, 12.4 s cold and 13.2 s cached. Warm point solves:
median 16.7 / 17.2 ms (cold run), 16.2 / 24.9 ms (cached run).

Pandora tutorial (`pandora`), 1800 s cap from the fit's start:

| Stage | cold (s) | cached (s) |
|---|---|---|
| colab_setup | 1.5 | 2.1 |
| download | 0.4 | 0.0 (cutout present) |
| image_load | 0.5 | 0.7 |
| model_figure | 39.3 | 38.0 |
| other pre-fit stages | 1.9 | 2.4 |
| fit | 1592.1 | stopped at cap (1803.1 s in) |
| result_figures | stopped at cap (210.3 s in) | not reached |
| **wall** | **> 1846.1** | **> 1846.4** |

Inside the fit (cold / cached): the Nautilus sampler converged at 723 / 881 s (155 / 154
likelihood batches, n_eff 1550 / 1600, first batch with compilation 281 / 163 s). The rest is
the search's visualization: `FactorGraphModel.visualize` 413 s cold, and still running at the
cap (761 s) cached. `LensCalc.hessian_from` was called 71 times for 839 s cold and 54 times for
931 s cached.

## RAL CPU rows (2026-12-11, `hpc_ral_cpu`, AMD EPYC 7763, 12 CPUs, job 422050, current)

Same code as the laptop rows (autolens_workspace 2b969da1, PyAutoGalaxy 364e9522, PyAutoLens
5ace3a37, autolens_profiling 4de68932).

Simulator (`simple`), both runs complete:

| Stage | cold (s) | cached (s) |
|---|---|---|
| imports | 1.6 | 1.5 |
| grids_and_over_sampling | 0.8 | 0.8 |
| point_solves | 11.4 | 7.1 |
| imaging_simulation | 10.5 | 10.1 |
| figures | 18.7 | 18.7 |
| other stages (each under 0.1 s) | 0.2 | 0.2 |
| **wall** | **43.1** | **38.4** |

Critical curves (`LensCalc.hessian_from`): 2 calls, 8.1 s in each run. Warm point solves: median
12 to 13 ms.

Pandora tutorial (`pandora`), cached only (the job's uncommitted warm-up run filled the
compilation cache; the cutout was staged), 1800 s cap from the fit's start:

| Stage | cached (s) |
|---|---|
| colab_setup | 1.4 |
| download | 0.0 (cutout present) |
| model_figure | 30.3 |
| other pre-fit stages | 1.0 |
| fit | 1004.9 |
| result_figures | stopped at cap (796.8 s in) |
| **wall** | **> 1835.3** |

Inside the fit, the Nautilus sampler converged at 419 s (148 likelihood batches, n_eff 1564,
first batch with compilation 118 s). The rest of the fit is the search's visualization
(`FactorGraphModel.visualize` 280 s, `visualize_combined` 155 s). Across the run,
`LensCalc.hessian_from` was called 75 times for 1191 s, and the six `subplot_tracer` calls took
761 s.

## What shipped and where it is

| PR | What | Merge | Release |
|---|---|---|---|
| autolens_profiling#554 | harness, `script_stages` catalogue records, laptop and RAL rows, RAL submit | open | n/a |
| PyAutoPulse#106 | `script_stages` reader and the board's Script timings section (merge first) | open | n/a |

## Open / parked / drafts

- In-fit and result-figure visualization calls `LensCalc.hessian_from` 54 to 75 times per tutorial
  run (14 to 20 min): the next speed-up candidate, outside this campaign.
- Pointing the developer harness README at this one is a follow-up draft (the developer repo is
  claimed by another task).

## Fit figures

Not a likelihood campaign: there is no `fit.png`. The tutorial's own result figures are timed as
the `result_figures` stage.

## Caveats

- These are script times, not likelihood costs: they include imports, I/O, compilation, figures
  and sampling.
- Laptop rows ran on a shared, unpinned laptop; each run records its load average.
- The RAL tutorial row times the cached path only (compute nodes may have no internet); the cold
  download is timed on the laptop.
- The laptop rows are superseded by the RAL rows. The laptop cold tutorial row has no RAL
  counterpart, so it stays listed under `coverage.excluded`.
- The RAL node was shared (load average 58 to 80 on 252 CPUs) and the job ran with 12 CPUs and
  `OMP_NUM_THREADS=1`.

## Journal

### 2026-12-11 — harness ported, laptop rows

Ported the phase 4a harness into `scripts/misc/cluster_scripts/`, added `script_stages`
records to the catalogue, and ran the four laptop runs on autolens_workspace 2b969da1 with
PyAutoGalaxy 364e9522 and PyAutoLens 5ace3a37d, one after another, on a laptop with a load
average of about 2.3 to 3.3.

- The simulator takes 55 s cold and 53 s cached: figures (26 s, half of it critical curves) and
  the imaging simulation (13 s) dominate.
- The tutorial does not finish inside the cap. Sampling converges in 12 to 15 min. The search's
  visualization during the fit takes another 7 to over 12 min, mostly `LensCalc.hessian_from`
  (54 to 71 calls, 14 to 16 min in total), so 4b's one-Hessian figure fix does not stop the
  Hessian calls from dominating the tutorial.
- The cached run gains nothing: the cold run left only 2 files in the JAX compilation cache.
- Next: the RAL reference rows.

### 2026-12-11 — RAL CPU reference rows

RAL job 422050 (`ral` partition, 12 CPUs, 63 min) ran the same harness and code on the shared RAL
install, pulled to the mains. Its three rows are current and supersede the matching laptop rows.

- The simulator takes 43 s cold and 38 s cached: figures (19 s) and the imaging simulation (10 s)
  dominate.
- The cached tutorial's fit finishes inside the cap (1005 s); sampling itself converges in 7 min.
  The result figures are still stopped at the cap.
- `LensCalc.hessian_from` takes 1191 s over 75 calls, about 16 s a call on the full grid. In-fit
  and result-figure visualization, not sampling, is the tutorial's main cost.
