"""Time the autolens_workspace cluster scripts stage by stage, as a user runs them.

Two scripts, each with its own dataset:

- ``scripts/cluster/simulator.py`` simulates the Simple cluster (dataset ``simple``);
- ``scripts/cluster/start_here.py`` is the Pandora (Abell 2744) tutorial (dataset ``pandora``).

One invocation is one run of one script in a fresh process:

1. Copy the workspace (skipping ``.git``, ``output/``, ``notebooks/``) to a new temporary
   folder, so the run cannot touch the real checkout.
2. Prepare the run kind. ``cold``: a new, empty JAX compilation cache and, for the tutorial,
   no HST cutout in the copy, so the script downloads it. ``cached``: the JAX compilation
   cache a cold run of the same script filled, and the cutout present.
3. Install the timers from outside the script, then run the script unmodified with
   ``runpy.run_path`` and the copy as the working directory.
4. Merge the run's summary into the committed result
   ``results/misc/cluster_scripts/<dataset>/jax_cpu_na_fp64/<host_class>/script_stages.json``
   (one entry per run kind) and write the full record, with every library-call time and the
   Nautilus log, to ``output/cluster_scripts/`` (gitignored).

Two kinds of timer, neither of which edits the script:

- A ``sys.monitoring`` LINE monitor on the script's top-level code timestamps the first time
  each top-level line runs. Stages are contiguous line ranges found by anchor strings in the
  script, so they partition the script's wall clock; ``untimed_gap_s`` checks this.
- Wrappers around the library entry points the scripts call (download, loaders, figures,
  the point solver, ``af.Nautilus.fit`` and its phases, ``LensCalc.hessian_from``) give each
  call's own time, a cross-check on the stages.

A watchdog stops a run ``--fit-cap-s`` seconds after the tutorial's fit starts (the cap
covers the fit and every stage after it), writes the record and exits. The stage the cap
stopped is recorded as ``stopped_at_cap`` and later stages as ``not_reached``; neither gets
seconds and nothing is extrapolated.

Ported from ``autolens_workspace_developer/cluster_tutorial_timing/`` (cluster-usability
phase 4a, autolens_profiling#553 is phase 4c). Usage, from the repo root after sourcing the
environment (see this folder's README.md)::

    python scripts/misc/cluster_scripts/time_cluster_scripts.py \\
        --workspace ../autolens_workspace --host-class local_laptop --script simulator --run cold
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import runpy
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _repo_root() -> Path:
    for p in HERE.parents:
        if (p / "ruff.toml").exists():
            return p
    raise RuntimeError("autolens_profiling root (ruff.toml) not found")


ROOT = _repo_root()
SCHEMA = "script-stages"
VERSION = 1
SETUP_ID = "jax_cpu_na_fp64"
HOST_CLASSES = ("local_laptop", "hpc_ral_cpu")
RUNS = ("cold", "cached")
DATASETS = {"simulator": "simple", "start_here": "pandora"}
CUTOUT = Path("dataset") / "cluster" / "a2744" / "data.fits"
#: Test-mode and skip switches that would change what the scripts do.
REFUSED_ENV = (
    "PYAUTO_TEST_MODE",
    "PYAUTO_SMALL_DATASETS",
    "PYAUTO_SKIP_FIT_OUTPUT",
    "PYAUTO_SKIP_VISUALIZATION",
    "PYAUTO_SKIP_CHECKS",
)

# Stage anchors: (stage name, a string that starts the stage's first line). The first stage
# starts at the top of the script; each later stage starts at the first top-level line whose
# text begins with its anchor. A missing or out-of-order anchor raises, so a changed script
# is noticed rather than mis-timed.
STAGES = {
    "start_here": [
        ("colab_setup", "from autolens import setup_colab"),
        ("imports", "from autolens import jax_wrapper"),
        ("download", "if not small_datasets and not data_fits_path.exists():"),
        ("image_load", "data = None"),
        ("point_dataset_load", "dataset_list = al.list_from_csv("),
        ("first_data_figure", "if data is not None:"),
        ("dataset_info_and_grid_figures", "for dataset in dataset_list:"),
        ("model_csv_and_galaxy_table_load", "mass_table = al.galaxy_models_from_csv("),
        ("solver_setup", "grid = al.Grid2D.uniform("),
        ("model_composition", "redshift_lens = 0.308"),
        ("model_figure", "af.ModelPlotter(model).figure()"),
        ("analysis_and_factor_graph", "analysis_list = ["),
        ("search_setup", "search = af.Nautilus("),
        ("fit", "result_list = search.fit("),
        ("result_figures", 'print("The search has finished'),
    ],
    "simulator": [
        ("imports", "from autolens import jax_wrapper"),
        ("constants", 'dataset_type = "cluster"'),
        ("grids_and_over_sampling", "imaging_grid = al.Grid2D.uniform("),
        ("galaxies_and_tracer", "main_lens_dpie_params = ["),
        ("solver_setup", "solver = al.CertifiedPointSolver.for_grid("),
        ("point_solves", "positions_list = []"),
        ("point_dataset_build", "position_noise = 0.005"),
        (
            "file_output_csv_json",
            "for i, dataset in enumerate(dataset_list):\n    al.output_to_json(",
        ),
        ("imaging_simulation", "psf = al.Convolver.from_gaussian("),
        ("fits_output", "aplt.fits_imaging("),
        ("figures", "for i, pd in enumerate(dataset_list):\n    aplt.subplot_point_dataset("),
    ],
}
#: The stage at whose first line the wrappers are installed (after the script's imports).
INSTALL_STAGE = {"start_here": "download", "simulator": "constants"}

EVENTS: list[dict] = []  # wrapped entry-point calls: name, t0, t1 (perf_counter)
FIT_LOG: dict[str, list] = {"batches": [], "bounds": [], "runs": []}
STATE: dict = {"t_run_start": None, "fit_t0": None, "finished": False}


def now() -> float:
    return time.perf_counter()


# ---------------------------------------------------------------------------
# Stage boundaries
# ---------------------------------------------------------------------------


def stage_lines(script: str, source: str) -> list[tuple[str, int]]:
    """The (1-indexed) line at which each stage starts."""
    out = []
    for name, anchor in STAGES[script]:
        idx = source.find("\n" + anchor)
        if idx < 0 and source.startswith(anchor):
            idx = -1
        elif idx < 0:
            raise RuntimeError(f"anchor for stage {name!r} not found: {anchor!r}")
        out.append((name, source[: idx + 1].count("\n") + 1))
    out[0] = (out[0][0], 1)  # the first stage also owns the module docstring
    lines = [line for _, line in out]
    if lines != sorted(lines):
        raise RuntimeError(f"stage anchors are out of order: {out}")
    return out


def stages_from_lines(boundaries, first_seen, t_end, stopped_at_cap):
    """One row per stage: its start, its seconds and its state.

    A stage starts the first time any line in its range runs and ends where the next started
    stage starts. The last stage that started ends at ``t_end``: when the cap stopped the run,
    that stage is ``stopped_at_cap`` and gets no seconds (``partial_s`` keeps the time until
    the stop), and stages that never started are ``not_reached``.
    """
    starts = []
    for i, (name, line0) in enumerate(boundaries):
        line1 = boundaries[i + 1][1] if i + 1 < len(boundaries) else 10**9
        ts = [t for ln, t in first_seen.items() if line0 <= ln < line1]
        starts.append((name, min(ts) if ts else None))
    rows = []
    for i, (name, t0) in enumerate(starts):
        if t0 is None:
            rows.append({"stage": name, "start": None, "seconds": None, "state": "not_reached"})
            continue
        later = [t for _, t in starts[i + 1 :] if t is not None]
        t1 = later[0] if later else t_end
        if not later and stopped_at_cap:
            rows.append(
                {
                    "stage": name,
                    "start": t0,
                    "seconds": None,
                    "partial_s": t1 - t0,
                    "state": "stopped_at_cap",
                }
            )
        else:
            rows.append({"stage": name, "start": t0, "seconds": t1 - t0, "state": "complete"})
    return rows


class LineMonitor:
    """Timestamp the first execution of each top-level line of one script."""

    def __init__(self, script_path):
        self.script_path = str(script_path)
        self.first_seen: dict[int, float] = {}
        self.tool = sys.monitoring.PROFILER_ID + 2  # an id cProfile does not use
        self.hooks: dict[int, object] = {}

    def start(self):
        mon = sys.monitoring
        mon.use_tool_id(self.tool, "cluster_script_timing")
        mon.register_callback(self.tool, mon.events.PY_START, self._py_start)
        mon.register_callback(self.tool, mon.events.LINE, self._line)
        mon.set_events(self.tool, mon.events.PY_START)

    def stop(self):
        sys.monitoring.set_events(self.tool, 0)
        sys.monitoring.free_tool_id(self.tool)

    def _py_start(self, code, offset):
        if code.co_filename == self.script_path and code.co_name == "<module>":
            sys.monitoring.set_local_events(self.tool, code, sys.monitoring.events.LINE)
        return sys.monitoring.DISABLE

    def _line(self, code, lineno):
        if lineno not in self.first_seen:
            self.first_seen[lineno] = now()
            hook = self.hooks.get(lineno)
            if hook is not None:
                hook()


# ---------------------------------------------------------------------------
# Library-call wrappers
# ---------------------------------------------------------------------------


def timed(name, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = now()
        try:
            return fn(*args, **kwargs)
        finally:
            EVENTS.append({"name": name, "t0": t0, "t1": now()})

    wrapper.__wrapped_timer__ = True
    return wrapper


def wrap_attr(owner, attr, name):
    fn = getattr(owner, attr)
    if getattr(fn, "__wrapped_timer__", False):
        return
    raw = owner.__dict__.get(attr) if isinstance(owner, type) else None
    if isinstance(raw, (classmethod, staticmethod)):
        setattr(owner, attr, staticmethod(timed(name, fn)))
    else:
        setattr(owner, attr, timed(name, fn))


def script_globals(script_path):
    """The globals of the running script's module frame."""
    f = sys._getframe(1)
    while f is not None:
        if f.f_code.co_filename == script_path and f.f_code.co_name == "<module>":
            return f.f_globals
        f = f.f_back
    return None


def install_wrappers(script, script_path):
    """Wrap the library entry points the scripts call; done after the script's imports."""
    import urllib.request

    import autofit as af
    import autolens as al
    import autolens.plot as aplt

    if script == "start_here":
        wrap_attr(urllib.request, "urlopen", "download_urlopen")
        wrap_attr(al, "list_from_csv", "al.list_from_csv")
        wrap_attr(al, "galaxy_models_from_csv", "al.galaxy_models_from_csv")
        wrap_attr(al, "galaxy_table_from_csv", "al.galaxy_table_from_csv")
        import autolens.point.plot.multi_source_plots as msp

        wrap_attr(msp, "plot_image_with_points", "plot_image_with_points")
        # The script bound this name with a from-import in its imports stage.
        g = script_globals(script_path)
        if g is not None and "plot_image_with_points" in g:
            g["plot_image_with_points"] = msp.plot_image_with_points
        wrap_attr(aplt, "plot_grid", "aplt.plot_grid")
        wrap_attr(af.ModelPlotter, "figure", "ModelPlotter.figure")
        wrap_attr(al.CertifiedPointSolver, "for_grid", "CertifiedPointSolver.for_grid")
        wrap_attr(af.Nautilus, "fit", "Nautilus.fit")
        wrap_attr(aplt, "subplot_tracer", "aplt.subplot_tracer")
        wrap_attr(aplt, "corner_anesthetic", "aplt.corner_anesthetic")
        for meth in (
            "pre_fit_output",
            "_fit",
            "perform_update",
            "perform_visualization",
            "plot_results",
            "plot_latent_results",
            "finalize_result",
            "result_via_completed_fit",
            "post_fit_output",
            "_complete_fit",
        ):
            if hasattr(af.Nautilus, meth):
                wrap_attr(af.Nautilus, meth, f"Nautilus.{meth}")
        for meth in (
            "visualize_before_fit",
            "visualize",
            "perform_quick_update",
            "make_result",
            "save_results",
            "compute_latent_samples",
        ):
            if hasattr(al.AnalysisPoint, meth):
                wrap_attr(al.AnalysisPoint, meth, f"AnalysisPoint.{meth}")
        for meth in (
            "visualize_before_fit",
            "visualize",
            "visualize_combined",
            "visualize_before_fit_combined",
        ):
            if hasattr(af.FactorGraphModel, meth):
                wrap_attr(af.FactorGraphModel, meth, f"FactorGraphModel.{meth}")
        install_nautilus_log()
    else:
        wrap_attr(
            al.util.over_sample,
            "over_sample_size_via_radial_bins_from",
            "over_sample_size_via_radial_bins_from",
        )
        wrap_attr(al.CertifiedPointSolver, "for_grid", "CertifiedPointSolver.for_grid")
        wrap_attr(al.CertifiedPointSolver, "solve_with_flag", "solve_with_flag")
        for fn in (
            "output_to_json",
            "output_to_csv",
            "galaxy_table_to_csv",
            "galaxy_models_to_csv",
        ):
            wrap_attr(al, fn, f"al.{fn}")
        wrap_attr(al.SimulatorImaging, "via_tracer_from", "SimulatorImaging.via_tracer_from")
        for fn in (
            "fits_imaging",
            "subplot_point_dataset",
            "subplot_imaging_dataset",
            "subplot_tracer",
            "subplot_galaxies_images",
        ):
            wrap_attr(aplt, fn, f"aplt.{fn}")

    # Both scripts: the critical-curve helper and the Hessian it calls.
    import autolens.lens.plot.critical_curves as cc
    from autogalaxy.operate.lens_calc import LensCalc

    wrap_attr(cc, "_compute_critical_curve_lines", "_compute_critical_curve_lines")
    wrap_attr(LensCalc, "hessian_from", "LensCalc.hessian_from")


def install_nautilus_log():
    import nautilus

    sampler = nautilus.Sampler
    eval_orig, bound_orig, run_orig = sampler.evaluate_likelihood, sampler.add_bound, sampler.run

    def snapshot(self):
        snap = {"t": now(), "n_like": int(self.n_like)}
        for key in ("n_eff", "f_live", "log_z"):
            try:
                snap[key] = float(getattr(self, key))
            except Exception:  # noqa: BLE001 — an absent sampler attribute is not an error
                pass
        return snap

    def evaluate_likelihood(self, points):
        t0 = now()
        out = eval_orig(self, points)
        FIT_LOG["batches"].append({"t0": t0, "t1": now(), "n_like": int(self.n_like)})
        return out

    def add_bound(self, *args, **kwargs):
        t0 = now()
        out = bound_orig(self, *args, **kwargs)
        FIT_LOG["bounds"].append({**snapshot(self), "t0": t0, "accepted": bool(out)})
        return out

    def run(self, *args, **kwargs):
        t0 = now()
        out = run_orig(self, *args, **kwargs)
        FIT_LOG["runs"].append({**snapshot(self), "t0": t0, "converged": bool(out)})
        return out

    sampler.evaluate_likelihood = evaluate_likelihood
    sampler.add_bound = add_bound
    sampler.run = run


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def rel(t):
    return None if t is None else t - STATE["t_run_start"]


def entry_points(events, each=False):
    """``{name: {calls, seconds}}``; ``each`` adds every call (the raw record only)."""
    out = {}
    for e in events:
        d = out.setdefault(e["name"], {"calls": 0, "seconds": 0.0})
        d["calls"] += 1
        d["seconds"] += e["t1"] - e["t0"]
        if each:
            d.setdefault("each", []).append({"start": rel(e["t0"]), "seconds": e["t1"] - e["t0"]})
    return out


def fit_summary(log, fit_t0):
    """The Nautilus log in a few numbers (times from the fit's start)."""
    if fit_t0 is None:
        return None
    batches, bounds, runs = log["batches"], log["bounds"], log["runs"]
    out = {
        "likelihood_batches": len(batches),
        "likelihood_calls": batches[-1]["n_like"] if batches else 0,
        "first_batch_s": (batches[0]["t1"] - batches[0]["t0"]) if batches else None,
        "first_batch_ended_at_s": (batches[0]["t1"] - fit_t0) if batches else None,
        "batches_after_first_s": sum(b["t1"] - b["t0"] for b in batches[1:]),
        "bounds_built": len(bounds),
        "bounds_s": sum(b["t"] - b["t0"] for b in bounds),
        "sampler_converged": None,
        "sampler_finished_at_s": None,
        "n_eff": None,
    }
    if runs:
        last = runs[-1]
        out.update(
            sampler_converged=last.get("converged"),
            sampler_finished_at_s=last["t"] - fit_t0,
            n_eff=last.get("n_eff"),
            likelihood_calls=last.get("n_like", out["likelihood_calls"]),
        )
    return out


def warm_solves(g, repeats):
    """Re-solve each simulated source with the script's own solver and tracer, synchronised."""
    import jax
    import numpy as np

    solver, tracer = g["solver"], g["tracer"]
    out = []
    for i, (centre, z) in enumerate(zip(g["source_centres"], g["source_redshifts"])):
        times = []
        for _ in range(repeats):
            t0 = now()
            positions, _flag, mags = solver.solve_with_flag(
                tracer=tracer, source_plane_coordinate=centre, plane_redshift=float(z)
            )
            jax.block_until_ready((np.asarray(positions), mags))
            times.append(now() - t0)
        q = statistics.quantiles(sorted(times), n=10, method="inclusive")
        out.append(
            {
                "source": i,
                "repeats": repeats,
                "median_s": statistics.median(times),
                "p10_s": q[0],
                "p90_s": q[-1],
            }
        )
    return out


def git_revision(path: Path) -> dict:
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "revision": git("rev-parse", "HEAD"),
            "tracked_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"revision": f"unavailable: {type(exc).__name__}", "tracked_changes": None}


def cache_entries(path: Path) -> int:
    try:
        return sum(1 for p in path.rglob("*") if p.is_file())
    except OSError:
        return 0


# ---------------------------------------------------------------------------
# The committed result
# ---------------------------------------------------------------------------


def result_path(results_root: Path, script: str, host_class: str) -> Path:
    return (
        results_root
        / "misc"
        / "cluster_scripts"
        / DATASETS[script]
        / SETUP_ID
        / host_class
        / ("script_stages.json")
    )


def repo_relative(path):
    """``path`` relative to this repo when inside it, else only its last folder name."""
    if not path:
        return path
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return f"<outside autolens_profiling>/{Path(path).name}"


def summary_entry(record: dict) -> dict:
    """The committed run entry: summarised values only (no per-call or per-batch lists)."""
    keep = (
        "run",
        "measured_at",
        "wall_s",
        "stages_s",
        "stage_status",
        "complete",
        "untimed_gap_s",
        "cap_s",
        "stopped_stage",
        "stopped_stage_partial_s",
        "stage_boundaries",
        "harness_wrapper_install_s",
        "workspace_copy_s",
        "workspace",
        "cutout_present_at_start",
        "jax_cache",
        "entry_points",
        "fit",
        "warm_solves",
        "error",
        "device",
    )
    entry = {k: record[k] for k in keep if k in record}
    # No absolute paths in committed JSON: the cache folder is named relative to this repo,
    # and a failure keeps only its last traceback line (the full one is in the raw record).
    device = dict(entry["device"])
    device["jax_compilation_cache_dir"] = repo_relative(device.get("jax_compilation_cache_dir"))
    entry["device"] = device
    if entry.get("error"):
        entry["error"] = entry["error"].strip().splitlines()[-1]
    entry["entry_points"] = {
        k: {"calls": v["calls"], "seconds": v["seconds"]} for k, v in record["entry_points"].items()
    }
    return entry


def merge_result(path: Path, script: str, entry: dict) -> dict:
    """Add (or replace) this run kind's entry in the committed result and return it."""
    doc = json.loads(path.read_text()) if path.exists() else None
    if not doc or doc.get("schema") != SCHEMA or doc.get("version") != VERSION:
        doc = {
            "schema": SCHEMA,
            "version": VERSION,
            "script": f"scripts/cluster/{script}.py",
            "dataset": DATASETS[script],
            "setup_id": SETUP_ID,
            "runs": {},
        }
    doc["runs"][entry["run"]] = entry
    doc["runs"] = {k: doc["runs"][k] for k in RUNS if k in doc["runs"]}
    # The file-level device block (results/README.md artefact policy) is the most recent
    # run's; each run keeps its own under runs.<run>.device.
    doc["device"] = entry["device"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=False, allow_nan=False) + "\n")
    return doc


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def copy_workspace(workspace: Path, dest: Path):
    ignore = shutil.ignore_patterns(".git", "output", "notebooks", "__pycache__")
    shutil.copytree(workspace, dest, ignore=ignore, symlinks=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--script", choices=sorted(DATASETS), required=True)
    p.add_argument("--run", choices=RUNS, required=True)
    p.add_argument("--host-class", choices=HOST_CLASSES, required=True)
    p.add_argument(
        "--workspace",
        type=Path,
        default=Path(os.environ.get("AUTOLENS_WORKSPACE") or ROOT.parent / "autolens_workspace"),
        help="the autolens_workspace checkout to copy (default $AUTOLENS_WORKSPACE, else the "
        "sibling ../autolens_workspace)",
    )
    p.add_argument(
        "--copy-dir", type=Path, default=None, help="where to make the copy (default: new temp dir)"
    )
    p.add_argument(
        "--jax-cache-dir",
        type=Path,
        default=None,
        help="the JAX compilation cache: cold needs it absent or empty, cached needs it filled "
        "(default output/cluster_scripts/jax_cache/<host_class>/<script>)",
    )
    p.add_argument(
        "--stage-cutout",
        type=Path,
        default=None,
        help="copy this HST data.fits into the copy before a cached tutorial run (compute "
        "nodes may have no internet)",
    )
    p.add_argument("--fit-cap-s", type=float, default=1800.0)
    p.add_argument("--warm-repeats", type=int, default=7)
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    p.add_argument("--raw-dir", type=Path, default=ROOT / "output" / "cluster_scripts")
    p.add_argument(
        "--keep-copy", action="store_true", help="keep the workspace copy (default: delete it)"
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for key in REFUSED_ENV:
        if os.environ.get(key) not in (None, "", "0"):
            sys.exit(f"{key} is set; unset it so the scripts run as a user runs them")
    workspace = args.workspace.resolve()
    if not (workspace / "scripts" / "cluster" / f"{args.script}.py").is_file():
        sys.exit(f"{workspace} is not an autolens_workspace checkout with scripts/cluster/")

    # The run kind's caches, set before anything imports JAX or the libraries.
    cache = (
        args.jax_cache_dir
        or ROOT / "output" / "cluster_scripts" / "jax_cache" / args.host_class / args.script
    ).resolve()
    entries = cache_entries(cache)
    if args.run == "cold":
        if entries:
            sys.exit(f"cold run: the JAX compilation cache {cache} is not empty ({entries} files)")
        cache.mkdir(parents=True, exist_ok=True)
    elif entries == 0:
        sys.exit(f"cached run: the JAX compilation cache {cache} is empty; run --run cold first")
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cache)

    # Import the provenance helper now, so its load average is the run's start.
    sys.path.insert(0, str(ROOT))
    import _profile_cli

    sys.path.remove(str(ROOT))

    copy_root = args.copy_dir or Path(tempfile.mkdtemp(prefix=f"cluster_{args.script}_{args.run}_"))
    if copy_root.exists() and any(copy_root.iterdir()):
        sys.exit(f"copy dir {copy_root} is not empty")
    copy_root.mkdir(parents=True, exist_ok=True)
    copy = copy_root / "autolens_workspace"
    t0 = now()
    copy_workspace(workspace, copy)
    copy_s = now() - t0
    cutout = copy / CUTOUT
    if args.script == "start_here":
        if args.run == "cold" and cutout.exists():
            cutout.unlink()
        if args.stage_cutout is not None:
            shutil.copyfile(args.stage_cutout, cutout)
        if args.run == "cached" and not cutout.exists():
            sys.exit(f"cached tutorial run: no {CUTOUT} in the copy; pass --stage-cutout")

    script_path = (copy / "scripts" / "cluster" / f"{args.script}.py").resolve()
    boundaries = stage_lines(args.script, script_path.read_text())
    record = {
        "run": args.run,
        "script": f"scripts/cluster/{args.script}.py",
        "dataset": DATASETS[args.script],
        "host_class": args.host_class,
        "workspace": {"repo": "autolens_workspace", **git_revision(workspace)},
        "workspace_copy_s": copy_s,
        "cutout_present_at_start": cutout.exists() if args.script == "start_here" else None,
        "jax_cache": {
            "state": "empty" if args.run == "cold" else "filled",
            "files_at_start": entries,
        },
        "cap_s": args.fit_cap_s if args.script == "start_here" else None,
        "stage_boundaries": [{"stage": n, "line": line} for n, line in boundaries],
    }

    os.chdir(copy)
    sys.path.insert(0, str(copy))
    monitor = LineMonitor(script_path)
    wrapper_s = {"value": 0.0}

    def install():
        t = now()
        install_wrappers(args.script, str(script_path))
        wrapper_s["value"] = now() - t

    install_line = dict(boundaries)[INSTALL_STAGE[args.script]]
    monitor.hooks[install_line] = install
    fit_line = dict(boundaries).get("fit")
    if fit_line is not None:

        def fit_start():
            STATE["fit_t0"] = now()

        monitor.hooks[fit_line] = fit_start

    lock = threading.Lock()

    def finish(stopped_at_cap=False, error=None, globals_out=None):
        with lock:
            if STATE["finished"]:
                return None
            STATE["finished"] = True
        t_end = now()
        rows = stages_from_lines(boundaries, dict(monitor.first_seen), t_end, stopped_at_cap)
        for r in rows:
            r["start"] = rel(r["start"])
            if r["stage"] == INSTALL_STAGE[args.script] and r["seconds"] is not None:
                # The wrappers are installed at this stage's first line: harness time.
                r["seconds"] -= wrapper_s["value"]
        wall = t_end - STATE["t_run_start"] - wrapper_s["value"]
        timed_s = sum((r["seconds"] or r.get("partial_s") or 0.0) for r in rows)
        stopped = next((r for r in rows if r["state"] == "stopped_at_cap"), None)
        record.update(
            measured_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            wall_s=wall,
            stages_s={r["stage"]: r["seconds"] for r in rows if r["state"] == "complete"},
            stage_status={r["stage"]: r["state"] for r in rows},
            complete=not any(r["state"] in ("stopped_at_cap", "not_reached") for r in rows),
            untimed_gap_s=wall - timed_s,
            stopped_stage=stopped["stage"] if stopped else None,
            stopped_stage_partial_s=stopped["partial_s"] if stopped else None,
            stages=rows,
            harness_wrapper_install_s=wrapper_s["value"],
            entry_points=entry_points(EVENTS, each=True),
            fit=fit_summary(FIT_LOG, STATE["fit_t0"]) if fit_line is not None else None,
            fit_log={
                k: [{**r, **{x: rel(r[x]) for x in ("t", "t0", "t1") if x in r}} for r in v]
                for k, v in FIT_LOG.items()
            },
            error=error,
        )
        if globals_out is not None and args.script == "simulator" and error is None:
            record["warm_solves"] = warm_solves(globals_out, args.warm_repeats)
        record["device"] = _profile_cli.device_info_dict()
        raw = args.raw_dir / args.host_class / f"{args.script}_{args.run}.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps(record, indent=2, default=str))
        out = result_path(args.results_root, args.script, args.host_class)
        merge_result(out, args.script, summary_entry(record))
        print(f"[timing] wrote {out} and {raw}", flush=True)
        return record

    if fit_line is not None:

        def watchdog():
            while True:
                time.sleep(5)
                t0 = STATE["fit_t0"]
                if t0 is not None and now() - t0 > args.fit_cap_s:
                    print(
                        f"[timing] {args.fit_cap_s:.0f} s cap from the fit's start reached; "
                        "writing the record and stopping",
                        flush=True,
                    )
                    finish(stopped_at_cap=True)
                    if not args.keep_copy:
                        shutil.rmtree(copy_root, ignore_errors=True)
                    os._exit(3)

        threading.Thread(target=watchdog, daemon=True).start()

    monitor.start()
    STATE["t_run_start"] = now()
    error, globals_out = None, None
    try:
        globals_out = runpy.run_path(str(script_path), run_name="__main__")
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 — record the failure, then exit non-zero
        import traceback

        error = traceback.format_exc()
    monitor.stop()
    finish(error=error, globals_out=globals_out)
    os.chdir(ROOT)
    if not args.keep_copy:
        shutil.rmtree(copy_root, ignore_errors=True)
    if error:
        print(error, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
