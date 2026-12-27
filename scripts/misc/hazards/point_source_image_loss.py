"""Which image does the point-source likelihood lose at its large step?

The property checks of ``point_source_image/image_plane`` find one step of about 580 in log likelihood
with either point solver. This walks the same direction, finds where the number of images changes, and
writes the images the certified solver returns on each side, with their magnifications. It also records
how close to that place the likelihood has no value.

    python scripts/misc/hazards/point_source_image_loss.py --witness <properties.json> --output <json>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def crossing(count, low: float, high: float, width: float = 1.0e-10):
    """The two sides of the change of ``count`` between ``low`` and ``high``, ``width`` apart."""
    before = count(low)
    if count(high) == before:
        raise ValueError(f"the number of images does not change between {low} and {high}")
    while high - low > width:
        middle = (low + high) / 2
        if count(middle) == before:
            low = middle
        else:
            high = middle
    return low, high


def main():
    root = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
    sys.path[:0] = [str(root), str(root / "scripts" / "misc")]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import autolens as al
    from gradient import harness
    from likelihood_breakdown import point_solvers

    doc = json.loads(args.witness.read_text())
    values = doc["points"][0]["values"]
    theta = np.array(list(values.values()))
    rows = doc["probes"]["smoothness"]["details"]["slices"]
    row = max(rows, key=lambda r: np.ptp(r["values"]))
    direction = list(harness.unit_directions(theta, harness.gw.FD_SEED))[row["direction"]]
    ts = np.linspace(-row["half_width"], row["half_width"], len(row["values"]))
    k = int(np.argmax(np.abs(np.diff(row["values"]))))

    dataset = al.from_json(
        file_path=root / "dataset/point_source/simple/point_dataset_positions_only.json"
    )
    grid = al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.2)
    threshold = 0.1
    solver = point_solvers.build(
        "certified",
        grid,
        triangle_kwargs={"pixel_scale_precision": 0.001, "magnification_threshold": threshold},
        magnification_threshold=threshold,
    )

    def look(t):
        centre_0, centre_1, radius, ell_0, ell_1 = theta + t * direction
        mass = al.mp.Isothermal(
            centre=(centre_0, centre_1), einstein_radius=radius, ell_comps=(ell_0, ell_1)
        )
        tracer = al.Tracer(
            galaxies=[
                al.Galaxy(redshift=0.5, mass=mass),
                al.Galaxy(redshift=1.0, point_0=al.ps.PointSolved()),
            ]
        )
        fit = al.FitPointDataset(
            dataset=dataset,
            tracer=tracer,
            solver=solver,
            fit_positions_cls=al.FitPositionsImagePairAllSolved,
        )
        images = np.asarray(fit.positions.model_data)
        images = images[np.isfinite(images).all(axis=1)]
        magnification = al.LensCalc.from_tracer(tracer=tracer).magnification_2d_via_hessian_from(
            grid=al.Grid2DIrregular(images)
        )
        value = float(fit.log_likelihood)
        return {
            "t": float(t),
            "log_likelihood": value if np.isfinite(value) else None,
            "images": images.tolist(),
            "magnifications": np.asarray(magnification).tolist(),
        }

    low, high = crossing(lambda t: len(look(t)["images"]), float(ts[k]), float(ts[k + 1]))
    before = [look(low - gap) for gap in np.geomspace(1e-10, 1e-4, 25)]
    failed = [low - row["t"] for row in before if row["log_likelihood"] is None]
    out = {
        "direction": row["direction"],
        "crossing": low,
        "last_values": [
            next(row for row in before if row["log_likelihood"] is not None),
            look(high),
        ],
        "fails_within": max(failed, default=0.0),
        "before": before,
    }
    out["observed"] = np.asarray(dataset.positions).tolist()
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    for row in out["last_values"]:
        print(row)
    print("no value within", out["fails_within"], "of the crossing")


if __name__ == "__main__":
    main()
