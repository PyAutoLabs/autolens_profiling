"""
Why do some prior draws of a pixelized galaxy or group likelihood fail?
=======================================================================

Repeats the draws that ``--properties`` found to fail with part of the model replaced by that of the witness's
point, which does not fail, and with the diagonal term that ``Adapt`` had before PyAutoArray#792.

    python scripts/misc/hazards/failed_draws.py multi_galaxy delaunay --witness <folder>/properties.json \
        --output-path <file>.json

``--first-look-slices`` writes the six prior-width slices at their first spacing instead, for a run that was cut off
before them.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _path in (ROOT, ROOT / "scripts" / "misc"):
    sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402

from hazards import pixelized_steps as ps  # noqa: E402  (sets one thread before numpy loads)

#: The diagonal term ``Adapt`` and ``AdaptSplit`` always had before PyAutoArray#792.
JITTER = 1.0e-8


def failed_draws(cell: ps.Cell, witness: dict) -> dict:
    """Each failed draw, with its coefficients, and whether it still fails with one part replaced."""
    from hazards import properties

    probe = witness["probes"]["prior_finite"]["details"]
    names = cell.parameters.names
    draws = cell.parameters.draws(
        len(probe["sample"]["values"]), np.random.default_rng(probe["seed"])
    )
    point = np.array([witness["points"][0]["values"][n] for n in names])
    source = np.array(["pixelization" in n for n in names])
    coefficients = [i for i, n in enumerate(names) if n.endswith("_coefficient")]
    is_coefficient = np.isin(np.arange(len(names)), coefficients)
    failed = [i for i, v in enumerate(probe["sample"]["values"]) if v is None]
    regularization = cell.model.galaxies.source.pixelization.regularization

    def with_jitter(theta):
        regularization.jitter = JITTER
        try:
            return cell.likelihood.evaluate(theta)
        finally:
            regularization.jitter = None

    rows = []
    for i in failed:
        theta = draws[i]
        row = {"draw": i, "source": {names[k]: theta[k] for k in np.where(source)[0]}}
        for name, outcome in {
            "as_drawn": cell.likelihood.evaluate(theta),
            "coefficients_of_the_point": cell.likelihood.evaluate(
                np.where(is_coefficient, point, theta)
            ),
            "only_its_coefficients": cell.likelihood.evaluate(
                np.where(is_coefficient, theta, point)
            ),
            "with_the_old_diagonal": with_jitter(theta),
        }.items():
            ok = outcome.kind == properties.VALUE
            row[name] = {"log_likelihood": outcome.value} if ok else {"fails": outcome.message}
        rows.append(row)
        print(i, [f"{v:.3g}" for v in row["source"].values()], end=" ")
        print({k: v for k, v in row.items() if k not in ("draw", "source")}, flush=True)
    largest = np.max(draws[:, coefficients], axis=1)
    return {
        "failed": rows,
        "coefficients_of_every_draw": draws[:, coefficients].tolist(),
        "fails": [v is None for v in probe["sample"]["values"]],
        "smallest_largest_coefficient_that_fails": float(largest[failed].min()),
        "largest_largest_coefficient_that_works": float(np.delete(largest, failed).max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_type")
    parser.add_argument("variant", choices=("delaunay", "rectangular"))
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--first-look-slices", action="store_true")
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()
    cell, witness = ps.Cell(args.dataset_type, args.variant), json.loads(args.witness.read_text())
    if args.first_look_slices:
        values = witness["points"][0]["values"]
        theta = np.array([values[n] for n in cell.parameters.names])
        along = {"prior_width": ps.directions(cell, theta)["prior_width"]}
        doc = {
            "points": witness["points"],
            "first_look_only": True,
            "smoothness": ps.first_look(cell, theta, along)["prior_width"],
        }
    else:
        doc = failed_draws(cell, witness)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
