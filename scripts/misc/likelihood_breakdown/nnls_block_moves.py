"""
Moving all wrong values together in the CPU positive-only solver
================================================================

Times whole likelihood calls with the solver of PyAutoArray `main` and with the one in
`results/misc/likelihood_breakdown/nnls_block_moves/block_moves.patch`, in alternating order. The solver's
memory of the previous model is kept for each separately. The plan and rules are in
`wiki/research/adaptation_nnls_block_moves.md`.

Needs PyAutoArray with the patch, and the solver file without it:

    git -C ../PyAutoArray show a5d4f5e2:autoarray/util/fnnls.py > /tmp/fnnls_main.py
    python scripts/misc/likelihood_breakdown/nnls_block_moves.py --main-solver /tmp/fnnls_main.py \
        --stream late --output late.json
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import late_search_costs as costs  # first: it pins the threads

RESULTS = costs.wider.ROOT / "results/misc/likelihood_breakdown/nnls_block_moves"


def solvers(path):
    from autoarray.util import fnnls

    spec = importlib.util.spec_from_file_location("fnnls_main", path)
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    assert hasattr(fnnls, "_move_wrong_values_together"), "PyAutoArray does not have the patch"
    assert not hasattr(main, "_move_wrong_values_together"), "--main-solver has the patch"
    names = ("fnnls_cholesky", "initial_passive_set_from")
    return {
        "main": {name: getattr(main, name) for name in names},
        "together": {name: getattr(fnnls, name) for name in names},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--main-solver", type=Path, required=True)
    parser.add_argument("--cell", choices=costs.wider.CELLS, default="imaging_delaunay")
    parser.add_argument("--stream", choices=("late", "whole", "walk", "wide"), default="late")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    functions = solvers(args.main_solver.resolve())
    os.chdir(costs.wider.ROOT)

    def set_arm(arm, _):
        from autoarray.util import fnnls

        for name, function in functions[arm].items():
            setattr(fnnls, name, function)

    costs.ARMS = tuple(functions)
    costs.originals = lambda: None
    costs.set_arm = set_arm
    stream = args.stream
    if stream in ("late", "whole"):
        costs.MODELS = RESULTS / (
            "late_models.json" if stream == "late" else "whole_search_models.json"
        )
        args.stream = "late"  # `fixes` then reads the recorded models
    result = costs.fixes(args)
    result["stream"] = stream
    result["machine"] = "4-core cloud container, one thread; not a reference machine"
    print(json.dumps({k: v for k, v in result.items() if k != "calls"}, indent=1), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
