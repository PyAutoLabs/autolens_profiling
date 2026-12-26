"""
Where the time goes in the later models of a search, and two repeated costs
===========================================================================

`--step costs` times the parts of an imaging Delaunay likelihood on late models of a recorded Nautilus
search. Every second is counted once, in the innermost part that is running.

`--step fixes` times whole likelihood calls with two changes switched on and off, in rotating order:

- `reuse`: `log det(F + H)` of the source pixels is read off the solver's Cholesky factor, also when the
  model has linear lens light;
- `layout`: `log det H` scans the column-major matrix as its row-major transpose.

The plan and rules are in `wiki/research/adaptation_late_search_costs.md`. Both steps need PyAutoArray with
`results/misc/likelihood_breakdown/late_search_costs/log_det.patch`.

    python scripts/misc/likelihood_breakdown/late_search_costs.py --step costs --output costs.json
    python scripts/misc/likelihood_breakdown/late_search_costs.py --step fixes --stream late \
        --output fixes.json
"""

import argparse
import copy
import functools
import json
import os
import time
from pathlib import Path

import nnls_block_start_wider as wider  # first: it pins the threads
import numpy as np

MODELS = wider.ROOT / "results/misc/likelihood_breakdown/late_search_costs/late_search_models.json"
ARMS = ("main", "reuse", "layout", "both")


def clear_value_memos():
    from autoarray.inversion.inversion.imaging_numba import sparse
    from autogalaxy.operate import lens_calc
    from autogalaxy.profiles.mass.abstract import deflections_memo

    deflections_memo.memo_clear()
    lens_calc.hessian_cache_clear()
    sparse._operated_mapping_matrix_memo.clear()


def set_arm(arm, originals):
    from autoarray.inversion.inversion import inversion_util

    reuse, layout = originals
    inversion_util.log_det_subset_from_passive_cholesky_from = (
        reuse if arm in ("reuse", "both") else lambda **kwargs: None
    )
    inversion_util._row_major_symmetric_from = (
        layout if arm in ("layout", "both") else lambda matrix: matrix
    )


def originals():
    from autoarray.inversion.inversion import inversion_util

    return (
        inversion_util.log_det_subset_from_passive_cholesky_from,
        inversion_util._row_major_symmetric_from,
    )


def late_blocks(offset):
    """Blocks of 6 consecutive models after the 22,000th; the first two of a block are not timed."""
    blocks = json.loads(MODELS.read_text())["blocks"]
    return [np.array(b["unit_vectors"]) for b in blocks[offset::2]]


def costs(args):
    from autoarray.fit.fit_dataset import FitDataset
    from autoarray.inversion.inversion import inversion_util
    from autoarray.inversion.inversion.abstract import AbstractInversion
    from autoarray.inversion.inversion.imaging_numba.sparse import InversionImagingSparseNumba
    from autoarray.inversion.mesh.interpolator import delaunay
    from autoarray.util import fnnls
    from autolens.lens import to_inversion

    seconds, stack = {}, []

    def timed(name, function):
        @functools.wraps(function)
        def wrapper(*a, **k):
            now = time.perf_counter()
            if stack:
                seconds[stack[-1][0]] = seconds.get(stack[-1][0], 0.0) + now - stack[-1][1]
            stack.append([name, now])
            try:
                return function(*a, **k)
            finally:
                now = time.perf_counter()
                seconds[name] = seconds.get(name, 0.0) + now - stack.pop()[1]
                if stack:
                    stack[-1][1] = now

        return wrapper

    def wrap(owner, attribute, name):
        value = owner.__dict__[attribute]
        if isinstance(value, property):
            setattr(owner, attribute, property(timed(name, value.fget)))
        elif hasattr(value, "func"):
            value.func = timed(name, value.func)
        else:
            setattr(owner, attribute, timed(name, value))

    sparse = InversionImagingSparseNumba
    wrap(sparse, "_curvature_matrix_mapper_diag", "curvature matrix: source block")
    wrap(sparse, "_curvature_matrix_func_list_and_mapper", "curvature matrix: lens light blocks")
    wrap(sparse, "_data_vector_func_list_and_mapper", "data vector")
    wrap(sparse, "linear_func_operated_mapping_matrix_dict", "lens light images and their PSF")
    wrap(AbstractInversion, "regularization_matrix", "regularization matrix")
    wrap(AbstractInversion, "curvature_reg_matrix", "F + H: add")
    wrap(AbstractInversion, "_reconstruction_positive_only_from", "copy the solver's matrix")
    wrap(AbstractInversion, "log_det_curvature_reg_matrix_term", "log det (F + H)")
    wrap(AbstractInversion, "log_det_regularization_matrix_term", "log det H")
    wrap(FitDataset, "log_evidence", "rest of the fit")
    wrap(inversion_util, "reconstruction_positive_only_from", "positive-only solve")
    wrap(fnnls, "initial_passive_set_from", "positive-only solve: start")
    wrap(delaunay, "scipy_delaunay", "Delaunay triangulation")
    wrap(to_inversion.TracerToInversion, "inversion", "ray-tracing and mapper set-up")

    model, likelihood = wider.build(cell_arguments("imaging_delaunay"))
    model.freeze()  # as a search does
    likelihood = timed("everything else", likelihood)
    first = originals()
    out = {}
    for arm in ("main", "both"):
        set_arm(arm, first)
        totals = []
        parts = {}
        for block in late_blocks(0):
            for i, vector in enumerate(block):
                clear_value_memos()
                instance = model.instance_from_unit_vector(unit_vector=list(vector))
                seconds.clear()
                begin = time.perf_counter()
                likelihood(instance)
                if i >= 2:
                    totals.append(time.perf_counter() - begin)
                    for name, value in seconds.items():
                        parts.setdefault(name, []).append(value)
        out[arm] = {
            "mean_ms": float(np.mean(totals) * 1e3),
            "models": len(totals),
            "parts_mean_ms": {
                k: float(np.sum(v) / len(totals) * 1e3)
                for k, v in sorted(parts.items(), key=lambda kv: -np.sum(kv[1]))
            },
        }
    return out


def cell_arguments(cell):
    return argparse.Namespace(cell=cell, instrument=None, memo="on", source_pixels=None)


def fixes(args):
    from autoarray.inversion.inversion import nnls_memo

    model, likelihood = wider.build(cell_arguments(args.cell))
    model.freeze()  # as a search does
    if args.stream == "late":
        blocks = late_blocks(args.seed % 2)
    else:
        vectors = wider.unit_vectors(args.stream, args.draws + 2, model.prior_count, args.seed)
        blocks = [vectors]
    names = [
        k
        for k, v in vars(nnls_memo).items()
        if k.startswith("_") and not k.startswith("__") and type(v) is dict
    ]
    memory = {arm: {} for arm in ARMS}
    first = originals()
    matrix = np.random.default_rng(0).normal(size=(900, 900))
    matrix = matrix @ matrix.T + 900.0 * np.eye(900)
    reference = []

    def call(arm, instance):
        set_arm(arm, first)
        for key in names:
            store = getattr(nnls_memo, key)
            store.clear()
            store.update(memory[arm].get(key, {}))
        clear_value_memos()
        instance = copy.deepcopy(instance)
        begin = time.perf_counter()
        for _ in range(3):
            np.linalg.cholesky(matrix)
        reference.append(time.perf_counter() - begin)
        begin = time.perf_counter()
        try:
            value = float(likelihood(instance))
        except Exception as e:  # noqa: BLE001 — a poor model may be rejected; all arms must agree
            value = type(e).__name__
        seconds = time.perf_counter() - begin
        memory[arm] = {key: dict(getattr(nnls_memo, key)) for key in names}
        return seconds, value

    instance = model.instance_from_unit_vector(unit_vector=list(blocks[0][0]))
    for arm in (*ARMS, *ARMS):
        call(arm, instance)
    reference.clear()
    calls = {arm: [] for arm in ARMS}
    for block in blocks:
        for i, vector in enumerate(block):
            instance = model.instance_from_unit_vector(unit_vector=list(vector))
            for j in range(len(ARMS)):
                arm = ARMS[(i + j) % len(ARMS)]
                result = call(arm, instance)
                if i >= 2:
                    calls[arm].append(result)
    seconds = {arm: np.array([c[0] for c in calls[arm]]) for arm in ARMS}
    rejected = {arm: [isinstance(c[1], str) for c in calls[arm]] for arm in ARMS}
    values = {
        arm: np.array([1.0 if isinstance(c[1], str) else c[1] for c in calls[arm]]) for arm in ARMS
    }
    return {
        "cell": args.cell,
        "stream": args.stream,
        "seed": args.seed,
        "rejected": int(sum(rejected["main"])),
        "rejected_the_same": all(r == rejected["main"] for r in rejected.values()),
        "models": len(seconds["main"]),
        "median_ms": {arm: float(np.median(s) * 1e3) for arm, s in seconds.items()},
        "saving_median": {
            arm: float(np.median(1.0 - seconds[arm] / seconds["main"])) for arm in ARMS[1:]
        },
        "saving_total": {
            arm: float(1.0 - seconds[arm].sum() / seconds["main"].sum()) for arm in ARMS[1:]
        },
        "log_likelihood_max_relative_difference": {
            arm: float(np.max(np.abs(values[arm] / values["main"] - 1.0))) for arm in ARMS[1:]
        },
        "reference_p90_over_p10": float(
            np.percentile(reference, 90) / np.percentile(reference, 10)
        ),
        "calls": calls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--step", choices=("costs", "fixes"), required=True)
    parser.add_argument("--cell", choices=wider.CELLS, default="imaging_delaunay")
    parser.add_argument(
        "--stream",
        choices=("late", "walk", "wide"),
        default="late",
        help="late: the recorded search (imaging_delaunay only); walk: 1% steps; wide: poor models",
    )
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    os.chdir(wider.ROOT)
    result = costs(args) if args.step == "costs" else fixes(args)
    result["machine"] = "4-core cloud container, one thread; not a reference machine"
    print(json.dumps({k: v for k, v in result.items() if k != "calls"}, indent=1), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
