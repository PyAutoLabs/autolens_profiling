"""
How often the CPU positive-only solve stops before the solution
===============================================================

`fnnls_cholesky` stops when its set has not changed for three steps, even if a value it holds at zero
would still improve the fit. This counts how often that happens over a stream of models, with whichever
start the installed library uses. Each system is also solved with `scipy.optimize.nnls`, and `shortfall` is
how much worse the library's fit is: the difference in `0.5 x.A.x - b.x`, which is in units of log
likelihood. A gradient test would not do, because on these matrices rounding alone can fail it.

    python scripts/misc/likelihood_breakdown/nnls_gives_up.py --cell multi_galaxy_hard_delaunay \
        --stream wide --output out.json
"""

import argparse
import json
import os
from pathlib import Path

import nnls_block_start_wider as wider
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--cell", choices=wider.CELLS, required=True)
    parser.add_argument("--stream", choices=("iid", "wide"), default="wide")
    parser.add_argument("--draws", type=int, default=30)
    parser.add_argument("--seed", type=int, default=4000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.memo, args.instrument, args.source_pixels = "off", None, None
    os.chdir(wider.ROOT)

    from autoarray.util import fnnls
    from scipy.linalg import cholesky, solve_triangular
    from scipy.optimize import nnls

    model, likelihood = wider.build(args)
    vectors = wider.unit_vectors(args.stream, args.draws + 1, model.prior_count, args.seed)[1:]
    solver, rows, now = fnnls.fnnls_cholesky, [], {}

    def checked(ZTZ, ZTx, *a, **k):
        solution = solver(ZTZ, ZTx, *a, **k)
        ZTZ, ZTx = np.asarray(ZTZ), np.asarray(ZTx)
        row = {"draw": now["draw"], "size": len(solution)}
        try:
            upper = cholesky(ZTZ)
            target = solve_triangular(upper, ZTx, trans=1)
            best = nnls(upper, target, maxiter=50 * len(ZTx))[0]
            row["shortfall"] = 0.5 * float(
                np.sum((upper @ solution - target) ** 2) - np.sum((upper @ best - target) ** 2)
            )
        except (np.linalg.LinAlgError, RuntimeError) as e:
            row["reference_error"] = type(e).__name__
        rows.append(row)
        return solution

    fnnls.fnnls_cholesky = checked
    for i, vector in enumerate(vectors):
        now["draw"] = i
        try:
            likelihood(model.instance_from_unit_vector(unit_vector=list(vector)))
        except Exception as e:  # noqa: BLE001 — a poor model may be rejected
            rows.append({"draw": i, "error": type(e).__name__})
    solved = [r for r in rows if "error" not in r]
    result = {
        "cell": args.cell,
        "stream": args.stream,
        "draws": args.draws,
        "seed": args.seed,
        "solves": len(solved),
        "no_reference": sum("reference_error" in r for r in solved),
        "short_by_over_0.01": sum(r.get("shortfall", 0.0) > 0.01 for r in solved),
        "short_by_over_1": sum(r.get("shortfall", 0.0) > 1.0 for r in solved),
        "largest_shortfall": max((r.get("shortfall", 0.0) for r in solved), default=0.0),
        "rows": rows,
    }
    print({k: v for k, v in result.items() if k != "rows"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
