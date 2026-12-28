"""
Can a wrong evidence be the best one if the source is faint?
============================================================

Dims the source of a group cell, keeps the lens fixed, and evaluates every pair of regularization coefficients that are
powers of ten in their prior. The best values are compared with 32-digit ones (``exact_evidence.py``;
`wiki/research/adaptation_far_apart_coefficients.md`).

    python scripts/misc/hazards/faint_source.py delaunay --signal-to-noise 15 --out <file>.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import exact_evidence as ee  # it pins the threads and the path, so it comes before NumPy
import pixelized_steps as steps

import numpy as np  # isort: skip

from hazards import property_cell  # noqa: E402

#: Values this far below the highest are compared too, up to ``MOST`` of them.
CLOSE, MOST = 50.0, 40


def dimmed(signal_to_noise: float, record: dict):
    """The step of the cell that prepares the data, with the source dimmed to this total signal-to-noise first."""
    from cell_builders import galaxy_group as gg

    original = gg.apply_sparse

    def apply_sparse(dataset, sparse):
        import autolens as al

        tracer = al.from_json(file_path=gg.dataset_path("group", steps.ROOT) / "tracer.json")
        planes = tracer.blurred_image_2d_list_from(
            grid=dataset.grids.lp, blurring_grid=dataset.grids.blurring, psf=dataset.psf
        )
        source = np.asarray(planes[-1])
        bright = float(np.sqrt(np.sum((source / np.asarray(dataset.noise_map)) ** 2)))
        kept = signal_to_noise / bright
        record |= {"bright_signal_to_noise": bright, "part_of_source_kept": kept}
        dataset.data = al.Array2D(
            values=np.asarray(dataset.data) - (1.0 - kept) * source, mask=dataset.mask
        )
        return original(dataset, sparse)

    return steps.patched(gg, "apply_sparse", apply_sparse)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("delaunay", "rectangular"))
    parser.add_argument("--signal-to-noise", type=float, default=15.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = {"dataset_type": "group", "variant": args.variant}
    record["signal_to_noise"] = args.signal_to_noise
    with dimmed(args.signal_to_noise, record):
        cell = steps.Cell("group", args.variant)
    names = [name.split(".")[-1] for name in cell.parameters.names]
    places = [names.index("inner_coefficient"), names.index("outer_coefficient")]
    theta = np.array(property_cell.central_draw(cell.model), dtype=float)
    rows = []
    for inner in range(-6, 7):
        for outer in range(-6, 7):
            theta[places] = 10.0**inner, 10.0**outer
            value = cell.value(theta)
            rows.append(
                {"inner": inner, "outer": outer, "library": value if np.isfinite(value) else None}
            )
    returned = sorted((r for r in rows if r["library"] is not None), key=lambda r: -r["library"])
    top = returned[0]["library"]
    chosen = [r for i, r in enumerate(returned) if i < 5 or r["library"] > top - CLOSE][:MOST]
    analysis = property_cell.PerModelAnalysis(cell.analysis_for)
    print(json.dumps(record | {"failed": len(rows) - len(returned), "compared": len(chosen)}))
    for row in chosen:
        theta[places] = 10.0 ** row["inner"], 10.0 ** row["outer"]
        found = ee.compare(cell.model, analysis, theta)
        row |= {key: found.get(key) for key in ("exact", "error", "why")}
        print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record | {"rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
