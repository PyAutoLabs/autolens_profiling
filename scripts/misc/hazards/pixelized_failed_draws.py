"""
Why do some prior draws of a pixelized group likelihood fail?
=============================================================

Reads the ``prior_finite`` check of a finished ``--properties`` run, and evaluates the draws that failed again: as
shipped, and with the 1e-8 that PyAutoArray added to the diagonal of the adaptive regularization matrices until
2026-12-26, and with an adapt image whose signal-to-noise is not capped (the mesh stays the same). It also says which
matrix could not be factorized, and what a few draws that did not fail give both ways (`wiki/research/adaptation_group_pixelized_properties.md`).

    python scripts/misc/hazards/pixelized_failed_draws.py group delaunay --witness <folder>/properties.json \
        --output-path <file>.json
"""

import argparse
import json
from pathlib import Path

import pixelized_steps as steps  # it pins the threads and the path, so it comes before NumPy

import numpy as np  # isort: skip

OLD_JITTER = 1.0e-8
#: Draws that did not fail, evaluated both ways too.
OTHERS = 10


def failing_matrix(cell, theta) -> str:
    """The first matrix of the evidence that is not positive definite in double precision."""
    import autoarray as aa

    inversion = cell.fit(theta).inversion
    start, end = inversion.param_range_list_from(cls=aa.Mapper)[0]
    for name, matrix in (
        ("H", np.asarray(inversion.regularization_matrix)[start:end, start:end]),
        ("F + H", np.asarray(inversion.curvature_reg_matrix)[start:end, start:end]),
    ):
        try:
            np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError:
            return name
    return "neither"


def uncapped_adapt_image(cell):
    """The source's signal-to-noise image before the preset caps it."""
    import _production_config as pc

    return pc.production_source_snr(cell.cell["dataset"], cell.cell["dataset_path"])[0]


def full_signal(cell, theta) -> dict:
    """How many source pixels have the largest signal, so that only the inner coefficient regularizes them."""
    import autoarray as aa

    mapper = cell.fit(theta).inversion.cls_list_from(cls=aa.Mapper)[0]
    signals = np.asarray(mapper.pixel_signals_from(signal_scale=1.0, smooth_counts=True))
    return {"source_pixels": len(signals), "at_full_signal": int(np.sum(signals > 1 - 1.0e-9))}


def main() -> int:
    from autoarray.inversion.regularization.adapt import Adapt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_type")
    parser.add_argument("variant", choices=("delaunay", "rectangular"))
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()
    probe = json.loads(args.witness.read_text())["probes"]["prior_finite"]["details"]
    values = probe["sample"]["values"]
    cell = steps.Cell(args.dataset_type, args.variant)
    draws = cell.parameters.draws(len(values), np.random.default_rng(probe["seed"]))
    names = [n.split(".")[-1] for n in cell.parameters.names]
    inner, outer = names.index("inner_coefficient"), names.index("outer_coefficient")
    failed = [i for i, v in enumerate(values) if v is None]
    ratios = np.log10(draws[:, outer] / draws[:, inner])
    others = [i for i in np.argsort(-ratios) if i not in failed][:OTHERS]
    capped, uncapped = cell.cell["adapt_image"], uncapped_adapt_image(cell)
    signals, rows = {}, []
    for name, image in (("capped", capped), ("not_capped", uncapped)):
        cell.cell["adapt_image"] = image
        signals[name] = full_signal(cell, draws[0])
    print(signals)
    cell.cell["adapt_image"] = capped
    for i in [*failed, *others]:
        row = {
            "draw": int(i),
            "failed_in_the_check": i in failed,
            "inner_coefficient": float(draws[i, inner]),
            "outer_coefficient": float(draws[i, outer]),
            "log10_outer_over_inner": float(ratios[i]),
            "as_shipped": cell.likelihood.evaluate(draws[i]).value,
        }
        if i in failed:
            row["not_positive_definite"] = failing_matrix(cell, draws[i])
        with steps.patched(Adapt, "jitter_from", lambda *_args, **_kwargs: OLD_JITTER):
            row["with_old_jitter"] = cell.likelihood.evaluate(draws[i]).value
        cell.cell["adapt_image"] = uncapped
        row["with_uncapped_adapt_image"] = cell.likelihood.evaluate(draws[i]).value
        cell.cell["adapt_image"] = capped
        rows.append(row)
        print(row, flush=True)
    doc = {
        "dataset_type": args.dataset_type,
        "variant": args.variant,
        "old_jitter": OLD_JITTER,
        "draws": len(values),
        "failures": len(failed),
        "signals_at_draw_0": signals,
        "log10_outer_over_inner": {
            "smallest_that_failed": float(min(ratios[failed], default=np.nan)),
            "largest_that_did_not": float(np.max(np.delete(ratios, failed))),
        },
        "rows": rows,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(doc, indent=1) + "\n")
    print({k: v for k, v in doc.items() if k != "rows"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
