"""
The CPU block start on more likelihoods, sizes and models
=========================================================

Wider tests of PyAutoArray's `initial_passive_set_from` (PyAutoArray#788). The plan and the rule are in
`wiki/research/adaptation_nnls_block_start_wider.md`; the first tests are `nnls_block_start.py`.

Every draw is evaluated with the old start (`old`, the sign of the unconstrained solution or the memo's
set) and the new one (`new`), the order swapped every draw. The library remembers some results by
parameter value, so those memos are emptied before every call. With `--memo on` each start keeps its own
copy of the solver's memo. The solver is also timed on its own inside each call.

    python scripts/misc/likelihood_breakdown/nnls_block_start_wider.py --cell interferometer_delaunay \
        --output out.json

`--limits` instead solves the systems of the draws with several stopping limits, solver only.
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

_threads = argparse.ArgumentParser(add_help=False)
_threads.add_argument("--threads", type=int, default=1)
THREADS = _threads.parse_known_args()[0].threads
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = str(THREADS)

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "misc")]

import numpy as np  # noqa: E402

GALAXY = [
    f"{d}_{v}"
    for d in ("group", "multi_galaxy", "multi_galaxy_hard")
    for v in ("delaunay", "rectangular", "mge")
]
CELLS = (
    "imaging_delaunay",
    "imaging_delaunay_nn",
    "imaging_rectangular",
    "interferometer_delaunay",
    "interferometer_rectangular",
    "datacube_delaunay",
    "multi_dataset_delaunay",
    *GALAXY,
)
LIMITS = (5, 10, 20, 40, 80, 160)


def imaging_cell(variant, instrument, memo, source_pixels):
    """The production cell's own set-up: everything in its script above the first timing helper."""
    import _production_config
    import _profile_cli

    folder = "delaunay" if variant == "delaunay_nn" else variant
    path = ROOT / "scripts" / "imaging" / folder / "likelihood_breakdown_numba.py"
    source = path.read_text().split("def _f_block_scratch")[0]
    if source_pixels:
        # Sizes the profiling campaign does not declare, for the solver-only `--limits` runs.
        _profile_cli.requested_source_pixels = lambda cli, variant: source_pixels
        _production_config.STANDARD_HILBERT_PIXELS = source_pixels
    argv = sys.argv
    sys.argv = [str(path), "--instrument", instrument, "--standard-size", "--memo", memo]
    if variant == "delaunay_nn":
        sys.argv += ["--mesh-class", "delaunay_nn", "--output-path", "unused"]
    space = {"__file__": str(path), "__name__": "imaging_cell"}
    try:
        exec(compile(source, str(path), "exec"), space)
    finally:
        sys.argv = argv
    analysis_for = space["analysis_for"]
    return space["model"], lambda i: analysis_for(i).log_likelihood_function(instance=i)


def galaxy_cell(name, memo):
    from cell_builders import galaxy_group

    from likelihood_breakdown import galaxy_group_standard as standard

    dataset_type, variant = name.rsplit("_", 1)
    sparse = None if variant == "mge" else "cpu"
    cell = galaxy_group.standard_cell(dataset_type, variant, root=ROOT, sparse=sparse, memo=memo)
    if variant == "mge":
        import autolens as al

        def likelihood(i):
            analysis = al.AnalysisImaging(
                dataset=cell["dataset"], settings=cell["settings"], use_jax=False
            )
            return analysis.log_likelihood_function(instance=i)
    else:

        def likelihood(i):
            return standard._analysis(cell, i, use_jax=False).log_likelihood_function(instance=i)

    return cell["model"], likelihood


def interferometer_cell(name, instrument, memo):
    import autolens as al

    import _production_config as pc
    from likelihood_breakdown import datacube_standard as cube
    from likelihood_breakdown import interferometer_pixelized_numpy as numpy_harness
    from likelihood_breakdown import interferometer_standard as standard
    from likelihood_breakdown import timing

    dataset_type, variant = name.split("_", 1)
    timer = timing.Timer()
    inputs = standard.load_standard_inputs(variant, instrument, ROOT, timer)
    ds, adapt_image = inputs["ds"], inputs["adapt_image"]
    cell = pc.standard_interferometer_cell(
        variant,
        instrument,
        dataset=ds.dataset,
        adapt_image=adapt_image,
        mask_radius=ds.mask_radius,
        memo=memo,
        n_instances=1,
    )
    settings = pc.analysis_settings(cell["preset"], memo)[0]
    grid = cell["image_plane_mesh_grid"]
    if dataset_type == "datacube":
        scales = cube.channel_scales(4)
        datasets, _ = cube.channel_datasets(ds, scales, sparse="numpy", batch_size=128, timer=timer)

        def likelihood(i):
            graph, _ = cube.factor_graph(
                datasets,
                cell=cell,
                adapt_images=pc.adapt_images_for(i, grid, adapt_image),
                settings=settings,
                use_jax=False,
            )
            return cube.cube_log_likelihood(graph, len(scales), i)

        return cell["model"], likelihood

    dataset, _ = numpy_harness.preload_sparse_dataset(ds, 128, True, timer)

    def likelihood(i):
        analysis = al.AnalysisInterferometer(
            dataset=dataset,
            adapt_images=pc.adapt_images_for(i, grid, adapt_image),
            settings=settings,
            use_jax=False,
        )
        return analysis.log_likelihood_function(instance=i)

    return cell["model"], likelihood


def multi_dataset_cell(memo):
    import _production_config as pc
    from likelihood_breakdown import multi_dataset_standard as standard
    from likelihood_breakdown import timing

    timer = timing.Timer()
    base = standard.load_base(ROOT, timer, memo=memo)
    cell, scales = base["cell"], standard.dataset_scales(2)
    datasets, _ = standard.scaled_datasets(
        base["dataset"], scales, sparse="cpu", batch_size=128, timer=timer
    )

    def likelihood(i):
        graph, _ = standard.factor_graph(
            datasets,
            cell=cell,
            adapt_images=pc.adapt_images_for(i, cell["image_plane_mesh_grid"], base["adapt_image"]),
            settings=cell["settings"],
            use_jax=False,
        )
        return standard.summed_log_likelihood(graph, len(scales), i)

    return cell["model"], likelihood


def build(args):
    """(model, a function giving the log likelihood of an instance) of a cell."""
    if args.cell.startswith("imaging_"):
        instrument = args.instrument or "euclid"
        variant = args.cell.removeprefix("imaging_")
        return imaging_cell(variant, instrument, args.memo, args.source_pixels)
    if args.cell in GALAXY:
        return galaxy_cell(args.cell, args.memo)
    if args.cell.startswith("multi_dataset"):
        return multi_dataset_cell(args.memo)
    return interferometer_cell(args.cell, args.instrument or "sma", args.memo)


def unit_vectors(stream, n, dims, seed):
    """`iid`: the central 20% of every prior, as the production cells use. `wide`: the central 90%, so
    mostly poor fits. `walk`: neighbouring models, 1% of each prior apart."""
    rng = np.random.default_rng(seed)
    if stream == "walk":
        return np.clip(0.5 + np.cumsum(rng.normal(0.0, 0.01, (n, dims)), axis=0), 0.01, 0.99)
    low, high = (0.4, 0.6) if stream == "iid" else (0.05, 0.95)
    return rng.uniform(low, high, (n, dims))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1], parents=[_threads])
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--instrument", default=None)
    parser.add_argument("--source-pixels", type=int, default=None, help="imaging cells only")
    parser.add_argument("--stream", choices=("iid", "wide", "walk"), default="iid")
    parser.add_argument("--memo", choices=("off", "on"), default="off")
    parser.add_argument("--draws", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--limits", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    os.chdir(ROOT)

    from autoarray.inversion.inversion import nnls_memo
    from autoarray.inversion.inversion.imaging_numba import sparse
    from autoarray.util import fnnls
    from autogalaxy.operate import lens_calc
    from autogalaxy.profiles.mass.abstract import deflections_memo

    model, likelihood = build(args)
    vectors = unit_vectors(args.stream, args.draws + 1, model.prior_count, args.seed)
    instances = [model.instance_from_unit_vector(unit_vector=list(u)) for u in vectors]

    block_start, solver, on_set = (
        fnnls.initial_passive_set_from,
        fnnls.fnnls_cholesky,
        fnnls._solve_on_set,
    )
    solves, systems, now = [], [], {}

    def sign_start(ZTZ, ZTx, guess=None):
        """What the library did before: the memo's set in its own order, or the unconstrained sign."""
        if guess is None:
            guess = np.linalg.solve(ZTZ, ZTx) > 0
        mask = np.zeros(len(ZTx), dtype=bool)
        mask[guess] = True
        return fnnls.InitialPassiveSet(guess, mask, None)

    def counted_on_set(*a):
        out = on_set(*a)
        now["block_solves"] += 1
        now["failed_factorisations"] += out[0] is None
        return out

    def start_from(ZTZ, ZTx, guess=None):
        now.update(block_solves=0, failed_factorisations=0, seeded=guess is not None)
        if args.limits:
            systems.append((np.array(ZTZ), np.array(ZTx)))
        begin = time.perf_counter()
        start = starts[now["name"]](ZTZ, ZTx, guess=guess)
        now["start_s"] = time.perf_counter() - begin
        # Without the factor: the library frees it after the solve, and holding 10 MB of it here
        # slowed the rest of the call.
        now["start"] = start._replace(factor=None)
        return start

    def recorded(ZTZ, ZTx, *a, stats=None, **k):
        stats = {} if stats is None else stats
        begin = time.perf_counter()
        out = solver(ZTZ, ZTx, *a, stats=stats, **k)
        seconds = time.perf_counter() - begin
        solved = np.zeros(len(ZTx), dtype=bool)
        solved[stats["passive_set"]] = True
        given = np.zeros(len(ZTx), dtype=bool)
        given[now["start"].passive_set] = True
        solves.append(
            {
                "size": len(ZTx),
                "seconds": now["start_s"] + seconds,
                "guess_wrong": int(np.count_nonzero(now["start"].guess != solved)),
                "start_wrong": int(np.count_nonzero(given != solved)),
                "steps": int(stats["outer_iterations"] + stats["inner_iterations"]),
                **{k: now[k] for k in ("block_solves", "failed_factorisations", "seeded")},
            }
        )
        return out

    starts = {"old": sign_start, "new": block_start}
    fnnls.initial_passive_set_from, fnnls.fnnls_cholesky = start_from, recorded
    fnnls._solve_on_set = counted_on_set
    memo_names = [
        k
        for k, v in vars(nnls_memo).items()
        if k.startswith("_") and not k.startswith("__") and type(v) is dict
    ]
    memos = {"old": {}, "new": {}}

    block = np.random.default_rng(0).normal(size=(900, 900))
    block = block @ block.T + 900.0 * np.eye(900)
    reference = []

    def time_reference():
        """A fixed factorisation, so that a run on a disturbed machine can be recognised."""
        begin = time.perf_counter()
        for _ in range(3):
            np.linalg.cholesky(block)
        reference.append(time.perf_counter() - begin)

    def call(name, instance):
        now["name"] = name
        for key in memo_names:
            store = getattr(nnls_memo, key)
            store.clear()
            store.update(memos[name].get(key, {}))
        deflections_memo.memo_clear()
        lens_calc.hessian_cache_clear()
        sparse._operated_mapping_matrix_memo.clear()
        solves.clear()
        instance = copy.deepcopy(instance)
        time_reference()
        begin = time.perf_counter()
        try:
            value = float(likelihood(instance))
        except Exception as e:  # noqa: BLE001 — a poor model may be rejected; both starts must agree
            value = type(e).__name__
        seconds = time.perf_counter() - begin
        memos[name] = {key: dict(getattr(nnls_memo, key)) for key in memo_names}
        return {"seconds": seconds, "value": value, "solves": [dict(s) for s in solves]}

    result = {
        "cell": args.cell,
        "instrument": args.instrument,
        "source_pixels_requested": args.source_pixels,
        "stream": args.stream,
        "nnls_memo": args.memo,
        "threads": THREADS,
        "draws": args.draws,
        "seed": args.seed,
        "machine": "4-core cloud container; not a reference machine",
    }

    if args.limits:
        for instance in instances[1:]:
            call("old", instance)
        fnnls._solve_on_set = on_set
        rows = []
        for ZTZ, ZTx in systems:
            row = {"size": len(ZTx)}
            for limit in ("old", *LIMITS):
                times = []
                for _ in range(2):
                    begin = time.perf_counter()
                    if limit == "old":
                        start = sign_start(ZTZ, ZTx)
                    else:
                        start = block_start(ZTZ, ZTx, stop_at=limit)
                    solver(ZTZ, ZTx, P_initial=start.passive_set, P_initial_factor=start.factor)
                    times.append(time.perf_counter() - begin)
                row[str(limit)] = min(times)
            rows.append(row)
        result["solver_seconds"] = rows
        result["median_ms"] = {
            k: float(np.median([r[k] for r in rows]) * 1e3) for k in rows[0] if k != "size"
        }
        result["size"] = rows[0]["size"]
        print(result["cell"], result["size"], result["median_ms"])
    else:
        for name in ("old", "new"):
            call(name, instances[0])
        if args.stream != "walk":
            memos = {"old": {}, "new": {}}
        reference.clear()
        rows = {"old": [], "new": []}
        for i, instance in enumerate(instances[1:]):
            for name in ("old", "new") if i % 2 == 0 else ("new", "old"):
                rows[name].append(call(name, instance))
        both = [
            (o, n)
            for o, n in zip(rows["old"], rows["new"])
            if o["solves"] and isinstance(o["value"], float) and isinstance(n["value"], float)
        ]
        saving = np.array([1.0 - n["seconds"] / o["seconds"] for o, n in both])
        solve_share = [sum(s["seconds"] for s in o["solves"]) / o["seconds"] for o, _ in both]
        result |= {
            "draws_with_a_solve": len(both),
            "mismatched_errors": sum(
                (isinstance(o["value"], str) or isinstance(n["value"], str))
                and o["value"] != n["value"]
                for o, n in zip(rows["old"], rows["new"])
            ),
            "failed_factorisations": sum(
                s["failed_factorisations"] for r in rows["new"] for s in r["solves"]
            ),
        }
        if both:
            result |= {
                "size": both[0][0]["solves"][0]["size"],
                "old_ms_median": float(np.median([o["seconds"] for o, _ in both]) * 1e3),
                "new_ms_median": float(np.median([n["seconds"] for _, n in both]) * 1e3),
                "saving_median": float(np.median(saving)),
                "saving_min": float(saving.min()),
                "saving_total": float(
                    1 - sum(n["seconds"] for _, n in both) / sum(o["seconds"] for o, _ in both)
                ),
                "solver_share_old_median": float(np.median(solve_share)),
                "log_likelihood_max_relative_difference": max(
                    abs(n["value"] / o["value"] - 1.0) for o, n in both
                ),
            }
        result["reference_p90_over_p10"] = float(
            np.percentile(reference, 90) / np.percentile(reference, 10)
        )
        print(result, flush=True)
        result["calls"] = rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
