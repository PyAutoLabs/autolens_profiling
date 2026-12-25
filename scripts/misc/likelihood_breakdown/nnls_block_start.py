"""
A block start for the CPU positive-only solve, tested on the whole likelihood
=============================================================================

Compares two starting sets for `fnnls_cholesky`: the sign of the unconstrained solution (`old`) and
PyAutoArray's `initial_passive_set_from` (`new`). The plan and rule are in
`wiki/research/adaptation_nnls_block_start.md`.

Every draw is evaluated with both, the order swapped every draw. The library remembers deflections and
operated light matrices by parameter value, so those memos are emptied before every call and each call
gets a fresh copy of the draw. With `--memo on`, each start keeps its own copy of the solver's memo.

    python scripts/misc/likelihood_breakdown/nnls_block_start.py --cell delaunay_euclid --output out.json
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "misc")]

import numpy as np  # noqa: E402

DELAUNAY = ROOT / "scripts" / "imaging" / "delaunay" / "likelihood_breakdown_numba.py"
CELLS = ("delaunay_euclid", "delaunay_hst", "group_rectangular_euclid")


def delaunay_cell(instrument, memo, n):
    """The production Delaunay cell's own set-up: everything above its first timing helper."""
    source = DELAUNAY.read_text().split("def _f_block_scratch")[0]
    argv, sys.argv = sys.argv, [str(DELAUNAY), "--instrument", instrument, "--standard-size"]
    sys.argv += ["--memo", memo, "--n-instances", str(n)]
    space = {"__file__": str(DELAUNAY), "__name__": "delaunay_cell"}
    try:
        exec(compile(source, str(DELAUNAY), "exec"), space)
    finally:
        sys.argv = argv
    return space["instances"], space["analysis_for"], space["model"]


def group_cell(memo, n):
    from cell_builders import galaxy_group

    from likelihood_breakdown import galaxy_group_standard as standard

    cell = galaxy_group.standard_cell(
        "group", "rectangular", root=ROOT, sparse="cpu", memo=memo, n_instances=n
    )
    return cell["instances"], lambda i: standard._analysis(cell, i, use_jax=False), None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--skip", type=int, default=14, help="draws the pilot used")
    parser.add_argument("--walk", action="store_true", help="a random walk, Delaunay cells only")
    parser.add_argument("--memo", choices=("off", "on"), default="off")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)

    from autoarray.inversion.inversion import nnls_memo
    from autoarray.inversion.inversion.imaging_numba import sparse
    from autoarray.util import fnnls
    from autogalaxy.operate import lens_calc
    from autogalaxy.profiles.mass.abstract import deflections_memo

    n = args.skip + args.draws
    if args.cell == "group_rectangular_euclid":
        instances, analysis_for, model = group_cell(args.memo, n)
    else:
        instances, analysis_for, model = delaunay_cell(args.cell.split("_")[1], args.memo, n)

    if args.walk:
        # Neighbouring models, 1% of each prior apart: the stream the solver's memo is for.
        rng = np.random.default_rng(args.skip)
        steps = np.cumsum(rng.normal(0.0, 0.01, (n, model.prior_count)), axis=0)
        units = np.clip(0.5 + steps, 0.01, 0.99)
        instances = [model.instance_from_unit_vector(unit_vector=list(u)) for u in units]

    block_start, solver = fnnls.initial_passive_set_from, fnnls.fnnls_cholesky
    solves = []

    def sign_start(ZTZ, ZTx, guess=None):
        """What the library did before: the memo's set in its own order, or the unconstrained sign."""
        if guess is None:
            guess = np.linalg.solve(ZTZ, ZTx) > 0
        mask = np.zeros(len(ZTx), dtype=bool)
        mask[guess] = True
        return fnnls.InitialPassiveSet(guess, mask, None)

    def recorded(*a, stats=None, **k):
        stats = {} if stats is None else stats
        out = solver(*a, stats=stats, **k)
        solves.append(stats["outer_iterations"] + stats["inner_iterations"])
        return out

    fnnls.fnnls_cholesky = recorded
    starts = {"old": sign_start, "new": block_start}
    memos = {"old": {}, "new": {}}
    memo_names = [k for k, v in vars(nnls_memo).items() if k.startswith("_") and type(v) is dict]
    memo_names = [k for k in memo_names if not k.startswith("__")]

    block = np.random.default_rng(0).normal(size=(900, 900))
    block = block @ block.T + 900.0 * np.eye(900)
    reference = []

    def time_reference():
        """A fixed factorisation, so that a run on a disturbed machine can be recognised."""
        start = time.perf_counter()
        for _ in range(3):
            np.linalg.cholesky(block)
        reference.append(time.perf_counter() - start)

    def call(name, instance):
        fnnls.initial_passive_set_from = starts[name]
        for key in memo_names:
            store = getattr(nnls_memo, key)
            store.clear()
            store.update(memos[name].get(key, {}))
        deflections_memo.memo_clear()
        lens_calc.hessian_cache_clear()
        sparse._operated_mapping_matrix_memo.clear()
        solves.clear()
        instance = copy.deepcopy(instance)
        analysis = analysis_for(instance)
        time_reference()
        start = time.perf_counter()
        value = float(analysis.log_likelihood_function(instance=instance))
        seconds = time.perf_counter() - start
        memos[name] = {key: dict(getattr(nnls_memo, key)) for key in memo_names}
        return seconds, value, sum(solves)

    for name in ("old", "new", "old", "new"):
        call(name, instances[0])
    memos = {"old": {}, "new": {}}
    rows = {"old": [], "new": []}
    reference.clear()
    if args.walk:
        for name in ("old", "new"):
            call(name, instances[args.skip - 1])
    for i, instance in enumerate(instances[args.skip :]):
        for name in ("old", "new") if i % 2 == 0 else ("new", "old"):
            rows[name].append(call(name, instance))
    seconds = {k: np.array([r[0] for r in v]) for k, v in rows.items()}
    values = {k: np.array([r[1] for r in v]) for k, v in rows.items()}
    saving = 1.0 - seconds["new"] / seconds["old"]
    result = {
        "cell": args.cell,
        "nnls_memo": args.memo,
        "stream": "walk" if args.walk else "independent draws",
        "draws": args.draws,
        "skip": args.skip,
        "old_ms_median": float(np.median(seconds["old"]) * 1e3),
        "new_ms_median": float(np.median(seconds["new"]) * 1e3),
        "saving_median": float(np.median(saving)),
        "saving_min": float(saving.min()),
        "saving_quartiles": [float(x) for x in np.percentile(saving, [25, 75])],
        "log_likelihood_max_relative_difference": float(
            np.max(np.abs(values["new"] / values["old"] - 1.0))
        ),
        "steps_median": {k: float(np.median([r[2] for r in v])) for k, v in rows.items()},
        "reference_p90_over_p10": float(
            np.percentile(reference, 90) / np.percentile(reference, 10)
        ),
        "old_s": seconds["old"].tolist(),
        "new_s": seconds["new"].tolist(),
        "log_likelihood_old": values["old"].tolist(),
        "machine": "4-core cloud container, one thread; not a reference machine",
    }
    print({k: v for k, v in result.items() if not k.endswith("_s") and k != "log_likelihood_old"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
