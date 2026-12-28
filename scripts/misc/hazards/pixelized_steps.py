"""
What changes at the steps of a pixelized group likelihood?
==========================================================

The ``smoothness`` check says that a slice jumps. This finds the two nearest models of a jump and compares them:
which term of the evidence moves, and what differs in the source mesh. It then repeats the second model with one
thing held as in the first, to test the cause (`wiki/research/adaptation_group_pixelized_properties.md`).

    python scripts/misc/hazards/pixelized_steps.py group delaunay --witness <folder>/properties.json \
        --output-path <file>.json
    python scripts/misc/hazards/pixelized_steps.py group delaunay --at-truth --output-path <file>.json

``--witness`` reads the slices of a finished ``--properties --prior-width-slices`` run. ``--at-truth`` samples the
twelve slices at the medians of the priors first. ``--follow`` sets how many intervals of each slice are followed.
"""

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

# One thread, as the cell runs. It is set here because NumPy and numba read it when they load.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _path in (ROOT, ROOT / "scripts" / "misc"):
    sys.path.insert(0, str(_path))

#: Intervals followed in each slice, the width they are halved to (as a fraction of the wide slice's half
#: width, for both windows), and the change in log likelihood that counts as a step there.
FOLLOW, FINEST, STEP = 2, 1.0e-9, 1.0e-4
#: The part of a step that holding its cause must remove.
EXPLAINED = 0.9


class Cell:
    """One likelihood, and ways to evaluate a model with part of the calculation held fixed."""

    def __init__(self, dataset_type: str, variant: str):
        from cell_builders import galaxy_group as gg
        from likelihood_breakdown import galaxy_group_standard as driver

        from hazards import property_cell

        self.variant = variant
        self.cell = gg.standard_cell(dataset_type, variant, root=ROOT, sparse="cpu", memo="off")
        self.model = self.cell["model"]
        self.analysis_for = lambda i: driver._analysis(self.cell, i, use_jax=False)
        self.parameters = property_cell.parameters_from(self.model)
        self.likelihood = property_cell.host_likelihood(
            self.model, property_cell.PerModelAnalysis(self.analysis_for)
        )

    def fit(self, theta):
        instance = self.model.instance_from_vector(vector=list(theta), ignore_assertions=True)
        return self.analysis_for(instance).fit_from(instance=instance)

    def value(self, theta) -> float:
        outcome = self.likelihood.evaluate(np.asarray(theta, dtype=float))
        return np.nan if outcome.value is None else outcome.value


@contextlib.contextmanager
def patched(owner, name, new):
    old = getattr(owner, name)
    setattr(owner, name, new)
    try:
        yield
    finally:
        setattr(owner, name, old)


def held_triangulation(points):
    """Every triangulation is that of ``points``: the first model's, for a second one beside it."""
    import scipy.spatial

    tri = scipy.spatial.Delaunay(points)
    return patched(scipy.spatial, "Delaunay", lambda *_args, **_kwargs: tri)


def held_order(first, changed=None):
    """Rays that ``changed`` finds along an axis, by default those that swap order, keep the ``first``'s position."""
    from autoarray.inversion.mesh.interpolator import rectangular

    original, changed = rectangular.create_transforms_rank, changed or swapped_rays

    def transforms(traced_points, mesh_weight_map=None, xp=np):
        points = np.array(traced_points)
        for d in range(2):
            held = changed(first[:, d], points[:, d])
            points[held, d] = first[held, d]
        return original(points, mesh_weight_map=mesh_weight_map, xp=xp)

    return patched(rectangular, "create_transforms_rank", transforms)


def whole_counts():
    """The ray counts of the adaptive regularization before PyAutoArray#802."""
    from autoarray.inversion.mappers.abstract import Mapper

    original = Mapper.pixel_signals_from

    def signals(self, signal_scale, xp=np, smooth_counts=False):
        return original(self, signal_scale=signal_scale, xp=xp, smooth_counts=False)

    return patched(Mapper, "pixel_signals_from", signals)


def swapped_rays(a, b) -> np.ndarray:
    """The rays whose rank along one axis differs between two nearby models."""
    ranks = [np.empty(len(a), dtype=int) for _ in range(2)]
    for rank, x in zip(ranks, (a, b)):
        rank[np.argsort(x, kind="stable")] = np.arange(len(a))
    return np.where(ranks[0] != ranks[1])[0]


def tied_rays(x) -> np.ndarray:
    """Whether each ray is so close to another along one axis that the rank transform calls them tied."""
    from autoarray.inversion.mesh.interpolator import rectangular

    order = np.argsort(x, kind="stable")
    close = np.diff(x[order]) <= rectangular._RANK_CDF_TIE_TOLERANCE
    tied = np.zeros(len(x), dtype=bool)
    tied[order[:-1][close]] = tied[order[1:][close]] = True
    return tied


def rays_that_tie(a, b) -> np.ndarray:
    """The rays that enter or leave a tie between two nearby models."""
    return np.where(tied_rays(a) != tied_rays(b))[0]


def scaled_rays(mapper) -> np.ndarray:
    """The source-plane rays in the units the rank transform sorts."""
    rays = np.asarray(mapper.source_plane_data_grid.array)
    return (rays - rays.mean(axis=0)) / rays.std(axis=0).min()


def describe(fit) -> dict:
    """The evidence of a fit, term by term, and the parts of its mesh that can change in a step."""
    import autoarray as aa

    inversion = fit.inversion
    mapper = inversion.cls_list_from(cls=aa.Mapper)[0]
    rays = np.asarray(mapper.source_plane_data_grid.array)
    out = {
        "log_evidence": float(fit.figure_of_merit),
        "terms": {
            "chi_squared": -0.5 * float(fit.chi_squared),
            "regularization": -0.5 * float(inversion.regularization_term),
            "log_det_curvature_reg": -0.5 * float(inversion.log_det_curvature_reg_matrix_term),
            "log_det_regularization": 0.5 * float(inversion.log_det_regularization_matrix_term),
        },
        "rays": rays,
        "sub_rays": np.asarray(mapper.source_plane_data_grid.over_sampled.array),
        "scaled": scaled_rays(mapper),
        "mappings": np.asarray(mapper.pix_indexes_for_sub_slim_index),
        "sizes": np.asarray(mapper.pix_sizes_for_sub_slim_index),
        "weights": np.asarray(mapper.pix_weights_for_sub_slim_index),
        "signals": np.asarray(inversion.regularization_weights_from(index=mapper_index(inversion))),
        "zero": np.asarray(inversion.reconstruction) <= 0.0,
    }
    if hasattr(mapper.interpolator, "delaunay"):
        table = mapper.interpolator.delaunay
        out["points"] = np.asarray(mapper.interpolator.mesh_grid_xy)
        out["triangles"] = {
            tuple(sorted(t)) for t in np.asarray(table.simplices).tolist() if t[0] >= 0
        }
        out["split_sizes"] = np.asarray(table.splitted_sizes)
    return out


def mapper_index(inversion) -> int:
    import autoarray as aa

    return next(i for i, o in enumerate(inversion.linear_obj_list) if isinstance(o, aa.Mapper))


def dense_rows(d) -> list[dict]:
    """The source pixels of each ray with their weights, whatever order they are listed in."""
    rows = []
    for pixels, size, weights in zip(d["mappings"], d["sizes"], d["weights"]):
        rows.append(dict(zip(pixels[:size].tolist(), weights[:size].tolist())))
    return rows


def differences(a: dict, b: dict) -> dict:
    """What differs between two models beside each other."""
    moved = np.zeros(len(a["mappings"]))
    if a["mappings"].shape == b["mappings"].shape:
        # Only rows that differ at all need the comparison pixel by pixel.
        unlike = np.any(a["mappings"] != b["mappings"], axis=1) | np.any(
            np.abs(a["weights"] - b["weights"]) > 1e-9, axis=1
        )
        for i, (p, q) in enumerate(zip(dense_rows(a), dense_rows(b))) if unlike.any() else []:
            if unlike[i]:
                moved[i] = max(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in {*p, *q})
    out = {
        "largest_ray_move_arcsec": float(np.max(np.abs(a["sub_rays"] - b["sub_rays"]))),
        "rays_with_new_weights": int(np.sum(moved > 1e-6)),
        "largest_weight_change": float(moved.max()),
        "largest_regularization_weight_change": float(
            np.max(np.abs(b["signals"] / a["signals"] - 1.0))
        ),
        "rays_that_leave_or_enter_the_mesh": int(np.sum(a["sizes"] != b["sizes"])),
        "source_pixels_that_switch_to_or_from_zero": int(np.sum(a["zero"] != b["zero"])),
        "rays_that_swap_rank": [
            int(len(swapped_rays(a["scaled"][:, d], b["scaled"][:, d]))) for d in range(2)
        ],
        "rays_that_enter_or_leave_a_tie": [
            int(len(rays_that_tie(a["scaled"][:, d], b["scaled"][:, d]))) for d in range(2)
        ],
    }
    if "triangles" in a:
        out["triangles_that_differ"] = len(a["triangles"] - b["triangles"])
        out["crosses_that_leave_or_enter_the_mesh"] = int(
            np.sum(a["split_sizes"] != b["split_sizes"])
        )
    return out


def halve(f, low: float, high: float, slope: float, finest: float) -> tuple[float, float]:
    """Halve ``(low, high)`` until it is ``finest`` wide, keeping the half that departs most from ``slope``."""
    f_low, f_high = f(low), f(high)
    while high - low > finest:
        middle = 0.5 * (low + high)
        f_middle, expected = f(middle), slope * (middle - low)
        if abs(f_middle - f_low - expected) >= abs(f_high - f_middle - expected):
            high, f_high = middle, f_middle
        else:
            low, f_low = middle, f_middle
    return low, high


def explain(cell: Cell, theta_a, theta_b) -> dict:
    """The step between two models beside each other, its terms, what differs, and the tests of its cause."""
    a, b = describe(cell.fit(theta_a)), describe(cell.fit(theta_b))
    step = b["log_evidence"] - a["log_evidence"]
    row = {
        "step": step,
        "is_step": bool(abs(step) >= STEP),
        "terms": {k: b["terms"][k] - a["terms"][k] for k in a["terms"]},
        "differs": differences(a, b),
    }
    if not row["is_step"]:
        return row
    held = {}
    if "points" in a:
        with held_triangulation(a["points"]):
            held["edge_flip"] = cell.value(theta_b) - a["log_evidence"]
    else:
        with held_order(a["scaled"]):
            held["rank_swap"] = cell.value(theta_b) - a["log_evidence"]
        with held_order(a["scaled"], rays_that_tie):
            held["tie"] = cell.value(theta_b) - a["log_evidence"]
    with whole_counts():
        row["step_with_whole_counts"] = cell.value(theta_b) - cell.value(theta_a)
    row["step_left_when_held"] = held
    row["cause"] = next(
        (k for k, left in held.items() if abs(left) <= (1 - EXPLAINED) * abs(step)), "other"
    )
    return row


def directions(cell: Cell, theta) -> dict:
    """The directions of the standard and the prior-width slices, as ``property_cell`` makes them."""
    from hazards import properties, property_cell

    seed = properties.harness.gw.FD_SEED
    standard = list(properties.harness.unit_directions(theta, seed))
    widths = np.asarray(cell.parameters.widths)
    lowest = np.array([low for low, _ in cell.parameters.limits])
    positive = np.isfinite(lowest) & (lowest > 0)
    scale = property_cell.PRIOR_WIDTH_UNIT * np.where(
        positive, np.minimum(widths, np.abs(theta) / 2), widths
    )
    by_width = [scale * v for v in properties.harness.unit_directions(np.zeros(len(theta)), seed)]
    return {"standard": standard, "prior_width": by_width}


def compare_counts(cell: Cell, theta, along: dict, slices: dict) -> list[dict]:
    """The irregular intervals of the witness's slices, and of the same slices with whole ray counts."""
    from hazards import properties, step_hunt

    rows = []
    for kind, probe in slices.items():
        for row in probe["details"]["slices"]:
            ts, v = properties.fd_sweep.slice_ts(row["window"]), along[kind][row["direction"]]
            with whole_counts():
                whole = [cell.value(theta + t * v) for t in ts]
            found = {"slice": kind, "direction": row["direction"], "window": row["window"]}
            for name, values in (("as_shipped", row["values"]), ("whole_counts", whole)):
                unusual = step_hunt.excess_on_a_curve(np.array(values, dtype=float))
                found[name] = {
                    "intervals_above_0.01": int(np.sum(unusual > 0.01)),
                    "largest": float(np.max(unusual)),
                    "log_likelihood_at_the_point": float(values[len(values) // 2]),
                }
            rows.append(found)
            print(found, flush=True)
    return rows


def first_look(cell: Cell, theta, along: dict) -> dict:
    """The twelve slices at the check's own spacing, without its finer sampling: the halving replaces it."""
    from hazards import properties

    found = {}
    for kind, vectors in along.items():
        rows = []
        for d, v in enumerate(vectors):
            for window in properties.fd_sweep.SLICE_WINDOWS:
                values = [cell.value(theta + t * v) for t in properties.fd_sweep.slice_ts(window)]
                rows.append({"direction": d, "window": window, "values": values})
        found[kind] = {"details": {"slices": rows}}
    return found


def main() -> int:
    from hazards import properties, step_hunt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_type")
    parser.add_argument("variant", choices=("delaunay", "rectangular"))
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--witness", type=Path)
    where.add_argument("--at-truth", action="store_true")
    parser.add_argument(
        "--recheck",
        type=Path,
        help="Repeat the tests of the steps in this earlier output that had another cause, at the same models.",
    )
    parser.add_argument(
        "--compare-counts",
        action="store_true",
        help="Sample the witness's slices with whole ray counts instead of following their steps.",
    )
    parser.add_argument("--follow", type=int, default=FOLLOW)
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()
    cell = Cell(args.dataset_type, args.variant)
    doc = {"dataset_type": args.dataset_type, "variant": args.variant}
    if args.at_truth:
        theta = np.array(cell.model.physical_values_from_prior_medians, dtype=float)
        slices = first_look(cell, theta, directions(cell, theta))
        doc["slices"] = slices
    else:
        witness = json.loads(args.witness.read_text())
        extra = args.witness.with_name(f"{args.witness.stem}_prior_width_slices.json")
        theta = np.array([witness["points"][0]["values"][n] for n in cell.parameters.names])
        slices = {
            "standard": witness["probes"]["smoothness"],
            "prior_width": json.loads(extra.read_text())["smoothness"],
        }
    doc["values"] = dict(zip(cell.parameters.names, theta.tolist()))
    doc["rule"] = {"FOLLOW": args.follow, "FINEST": FINEST, "STEP": STEP, "EXPLAINED": EXPLAINED}
    along, doc["steps"] = directions(cell, theta), []
    if args.recheck:
        for old in json.loads(args.recheck.read_text())["steps"]:
            if old.get("cause") != "other":
                continue
            v, low = along[old["slice"]][old["direction"]], old["at"]
            found = explain(cell, theta + low * v, theta + (low + old["width"]) * v)
            doc["steps"].append(
                {**{k: old[k] for k in ("slice", "direction", "window", "at", "width")}, **found}
            )
            print(
                f"  {old['step']:.3g} -> {found['step']:.3g} {found.get('cause')} {found}",
                flush=True,
            )
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        args.output_path.write_text(json.dumps(doc, indent=1) + "\n")
        return 0
    if args.compare_counts:
        doc["counts"] = compare_counts(cell, theta, along, slices)
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        args.output_path.write_text(json.dumps(doc, indent=1) + "\n")
        return 0
    for kind, probe in slices.items():
        for row in probe["details"]["slices"]:
            v = along[kind][row["direction"]]
            ts = properties.fd_sweep.slice_ts(row["window"])
            values = np.array([np.nan if x is None else x for x in row["values"]], dtype=float)
            unusual = np.nan_to_num(step_hunt.excess_on_a_curve(values))
            chosen = []
            for i in np.argsort(-unusual[1:-1]) + 1:
                if len(chosen) < args.follow and all(abs(i - j) > 1 for j in chosen):
                    chosen.append(int(i))
            for i in chosen:
                # The slope of the two intervals beside it, as ``excess_on_a_curve`` uses.
                slope = (values[i] - values[i - 1] + values[i + 2] - values[i + 1]) / 2
                low, high = halve(
                    lambda t, v=v: cell.value(theta + t * v),
                    ts[i],
                    ts[i + 1],
                    slope / (ts[1] - ts[0]),
                    FINEST * properties.fd_sweep.SLICE_WINDOWS["wide"][0],
                )
                found = {
                    "slice": kind,
                    "direction": row["direction"],
                    "window": row["window"],
                    "class": row.get("class"),
                    "at": low,
                    "width": high - low,
                    "irregularity": float(unusual[i]),
                    **explain(cell, theta + low * v, theta + high * v),
                }
                doc["steps"].append(found)
                print(
                    f"  {kind} {row['direction']} {row['window']}: {found['irregularity']:.3g} -> "
                    f"{found['step']:.3g} {found.get('cause', 'no step')} {found['differs']}",
                    flush=True,
                )
                args.output_path.parent.mkdir(parents=True, exist_ok=True)
                args.output_path.write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
