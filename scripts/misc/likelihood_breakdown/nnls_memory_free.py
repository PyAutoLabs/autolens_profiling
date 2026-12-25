"""
The CPU positive-only solve: the tolerance fix, and a start that needs no memory
================================================================================

Times whole likelihood calls with four versions of the solve, in rotating order on every draw:

- `main`: the library today. It starts from the set the solver remembers from the previous model, or
  from the sign of the unconstrained solution if it remembers nothing usable;
- `fixed`: the same, with a tolerance that follows the scale of each value;
- `block`: `fixed`, with the block start improving whichever start `main` would use;
- `block_fresh`: `block` with the memory emptied before every call, so each model is solved on its own.

The plan and the rules are in `wiki/research/adaptation_nnls_tolerance.md`. It needs the library patch
`results/misc/likelihood_breakdown/nnls_tolerance/block_start_and_tolerance_fix.patch`.

    python scripts/misc/likelihood_breakdown/nnls_memory_free.py --cell imaging_delaunay --stream walk \
        --output out.json
"""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import nnls_block_start_wider as wider  # first: it pins the threads
import numpy as np

ARMS = ("main", "fixed", "block", "block_fresh")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--cell", choices=wider.CELLS, required=True)
    parser.add_argument("--stream", choices=("iid", "walk"), required=True)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.memo, args.instrument, args.source_pixels = "on", None, None
    os.chdir(wider.ROOT)

    from autoarray.inversion.inversion import nnls_memo
    from autoarray.inversion.inversion.imaging_numba import sparse
    from autoarray.util import fnnls
    from autogalaxy.operate import lens_calc
    from autogalaxy.profiles.mass.abstract import deflections_memo

    model, likelihood = wider.build(args)
    vectors = wider.unit_vectors(args.stream, args.draws + 1, model.prior_count, args.seed)
    instances = [model.instance_from_unit_vector(unit_vector=list(u)) for u in vectors]
    block_start, scaled_tolerance = fnnls.initial_passive_set_from, fnnls.value_tolerance_from

    def sign_start(ZTZ, ZTx, guess=None):
        if guess is None:
            guess = np.linalg.solve(ZTZ, ZTx) > 0
        mask = np.zeros(len(ZTx), dtype=bool)
        mask[guess] = True
        return fnnls.InitialPassiveSet(guess, mask, None)

    def fixed_tolerance(ZTZ):
        return np.full(len(ZTZ), 2.2204e-16 * len(ZTZ))

    names = [
        k
        for k, v in vars(nnls_memo).items()
        if k.startswith("_") and not k.startswith("__") and type(v) is dict
    ]
    memory = {arm: {} for arm in ARMS}
    block = np.random.default_rng(0).normal(size=(900, 900))
    block = block @ block.T + 900.0 * np.eye(900)
    reference = []

    def call(arm, instance):
        fnnls.initial_passive_set_from = block_start if arm.startswith("block") else sign_start
        fnnls.value_tolerance_from = fixed_tolerance if arm == "main" else scaled_tolerance
        for key in names:
            store = getattr(nnls_memo, key)
            store.clear()
            store.update({} if arm == "block_fresh" else memory[arm].get(key, {}))
        deflections_memo.memo_clear()
        lens_calc.hessian_cache_clear()
        sparse._operated_mapping_matrix_memo.clear()
        instance = copy.deepcopy(instance)
        begin = time.perf_counter()
        for _ in range(3):
            np.linalg.cholesky(block)
        reference.append(time.perf_counter() - begin)
        begin = time.perf_counter()
        value = float(likelihood(instance))
        seconds = time.perf_counter() - begin
        memory[arm] = {key: dict(getattr(nnls_memo, key)) for key in names}
        return seconds, value

    # The first model compiles the code and fills each version's memory.
    for arm in (*ARMS, *ARMS):
        call(arm, instances[0])
    reference.clear()
    calls = {arm: [] for arm in ARMS}
    for i, instance in enumerate(instances[1:]):
        for j in range(len(ARMS)):
            arm = ARMS[(i + j) % len(ARMS)]
            calls[arm].append(call(arm, instance))
    seconds = {arm: np.array([c[0] for c in calls[arm]]) for arm in ARMS}
    values = {arm: np.array([c[1] for c in calls[arm]]) for arm in ARMS}
    result = {
        "cell": args.cell,
        "stream": args.stream,
        "draws": args.draws,
        "seed": args.seed,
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
        "machine": "4-core cloud container, one thread; not a reference machine",
    }
    print(result, flush=True)
    result["calls"] = calls
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
