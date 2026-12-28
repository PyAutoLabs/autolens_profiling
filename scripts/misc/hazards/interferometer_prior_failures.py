"""
Why does an interferometer likelihood fail numerically at some prior draws?
===========================================================================

Evaluates chosen draws of a cell's ``prior_finite`` check again, in four ways: as shipped, with the ``1e-8`` that the
regularization matrix had until December 2026 added back, with the neighbour scheme ``Adapt`` in place of the cell's
own regularization, and with the smaller of the two coefficients raised until they are a factor 1000 apart. It also
gives the smallest eigenvalue of the matrix that is solved, once every diagonal entry is scaled to 1.

    python scripts/misc/hazards/interferometer_prior_failures.py --checked <folder>/properties.json --passing 20 \
        --out <file>.json scripts/interferometer/delaunay/likelihood_runtime_numba.py --instrument sma --standard-size
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

_MISC = Path(__file__).resolve().parents[1]
if str(_MISC) not in sys.path:
    sys.path.insert(0, str(_MISC))

from hazards import properties, property_cell  # noqa: E402

#: The largest ratio of the two coefficients in the ``closer`` variant.
CLOSER = 1.0e3


def scaled_smallest_eigenvalue(matrix) -> float:
    """The smallest eigenvalue of ``matrix`` scaled to a unit diagonal, which decides if a Cholesky succeeds."""
    matrix = np.asarray(matrix, dtype=float)
    diagonal = np.diag(matrix)
    if not (diagonal > 0.0).all():
        return float("nan")
    root = np.sqrt(diagonal)
    return float(np.linalg.eigvalsh(matrix / root[:, None] / root[None, :])[0])


def _outcome(call):
    """The value of ``call()``, or the first line of the error at the root of its failure."""
    try:
        return float(call())
    except Exception as exc:  # the failure is what is being measured
        while (exc.__cause__ or exc.__context__) is not None:
            exc = exc.__cause__ or exc.__context__
        return f"{type(exc).__name__}: {exc}".splitlines()[0][:160]


def look(model, analysis, vector) -> dict:
    import autolens as al

    def instance_with(change=None):
        instance = model.instance_from_vector(vector=list(vector), ignore_assertions=True)
        if change is not None:
            change(instance.galaxies.source.pixelization)
        return instance

    def adapt(pixelization):
        own = pixelization.regularization
        pixelization.regularization = al.reg.Adapt(
            inner_coefficient=own.inner_coefficient,
            outer_coefficient=own.outer_coefficient,
            signal_scale=own.signal_scale,
        )

    def jitter(pixelization):
        pixelization.regularization.jitter = 1.0e-8

    def closer(pixelization):
        own = pixelization.regularization
        floor = max(own.inner_coefficient, own.outer_coefficient) / CLOSER
        own.inner_coefficient = max(own.inner_coefficient, floor)
        own.outer_coefficient = max(own.outer_coefficient, floor)

    row = {
        name: _outcome(
            lambda change=change: analysis.log_likelihood_function(instance_with(change))
        )
        for name, change in (
            ("shipped", None),
            ("jitter", jitter),
            ("adapt", adapt),
            ("closer", closer),
        )
    }
    instance = instance_with()
    inversion = analysis.analysis_for(instance).fit_from(instance=instance).inversion
    diagonal = np.diag(np.asarray(inversion.curvature_reg_matrix))
    row["scaled_smallest_eigenvalue"] = scaled_smallest_eigenvalue(inversion.curvature_reg_matrix)
    row["diagonal_ratio"] = float(diagonal.max() / diagonal.min()) if diagonal.min() > 0 else None
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checked", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--passing", type=int, default=20)
    parser.add_argument("cell", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sample = json.loads(args.checked.read_text())["probes"]["prior_finite"]["details"]["sample"]
    failed = sample["not_values"].get("exceptions", [])
    passed = [i for i, value in enumerate(sample["values"]) if value is not None][: args.passing]

    def run(model, analysis, theta, **kwargs):
        parameters = property_cell.parameters_from(model)
        draws = parameters.draws(properties.PRIOR_DRAWS, np.random.default_rng(properties.SEED))
        rows = []
        for i in [*failed, *passed]:
            row = {"draw": i, "failed_in_check": i in failed}
            row |= {
                name.split(".")[-1]: float(value)
                for name, value in zip(parameters.names, draws[i])
                if "regularization" in name
            }
            row |= look(model, analysis, draws[i])
            rows.append(row)
            print(json.dumps(row), flush=True)
        args.out.write_text(json.dumps({"closer": CLOSER, "draws": rows}, indent=1) + "\n")

    property_cell.run_properties = run
    sys.argv = [*args.cell, "--properties"]
    runpy.run_path(args.cell[0], run_name="__main__")


if __name__ == "__main__":
    main()
