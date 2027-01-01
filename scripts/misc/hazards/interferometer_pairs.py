"""
What changes between two neighbouring models where an interferometer likelihood steps?
=====================================================================================

Reads the slices of a finished ``--properties`` run, takes the most irregular interval of each, and narrows it
to two models about 1e-9 apart along the slice. If the log likelihood still differs there it is a step, and the
two models are compared: rays that swap order, triangles, image-to-source weights, the regularization matrix, the
source pixels the solver holds at zero and each term of the evidence. The same two models are also compared with
``Adapt`` dividing by whole numbers of rays (``smooth_counts=False``), as it did before PyAutoArray#802. The step is then split in two by giving the
first model the second one's regularization matrix, or its curvature matrix and data vector.

    python scripts/misc/hazards/interferometer_pairs.py --checked <folder>/properties.json --out <file>.json \
        scripts/interferometer/rectangular/likelihood_runtime_numba.py --instrument sma --standard-size

``--checked`` takes a ``*_prior_place_slices.json`` too. NumPy / numba likelihoods with one pixelized source only.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

# One thread, as the cell runs. It is set here because NumPy and numba read it when they load.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

_MISC = Path(__file__).resolve().parents[1]
if str(_MISC) not in sys.path:
    sys.path.insert(0, str(_MISC))

from hazards import property_cell, step_hunt  # noqa: E402

#: The width a step is narrowed to, along the slice, and the parts an interval is divided into.
FINEST, PARTS = 1.0e-9, 8


def slice_line(slice_row: dict, theta, parameters, by_prior_place: bool):
    """The function from a position along a recorded slice to the model there."""
    from gradient import harness

    theta = np.asarray(theta, dtype=float)
    base = np.zeros(len(theta)) if by_prior_place else theta
    v = list(harness.unit_directions(base, harness.gw.FD_SEED))[slice_row["direction"]]
    if by_prior_place:
        return property_cell.prior_place_line(parameters, theta, v)
    return lambda t: theta + t * v


def most_irregular(slice_row: dict, count: int) -> list[tuple[float, float]]:
    """The ``count`` intervals of a slice that differ most from the two beside them."""
    values = np.array([np.nan if v is None else v for v in slice_row["values"]], dtype=float)
    ts = np.linspace(-slice_row["half_width"], slice_row["half_width"], len(values))
    unusual = np.nan_to_num(step_hunt.excess_on_a_curve(values), nan=0.0)
    return [(float(ts[k]), float(ts[k + 1])) for k in np.argsort(unusual)[::-1][:count]]


def narrow(f, low: float, high: float, trail: list | None = None) -> tuple[float, float, float]:
    """Divide ``(low, high)`` until it is ``FINEST`` wide, keeping the part whose change is most unusual.

    ``trail`` receives ``[width, change, excess]`` of the kept part at every level.
    """
    while high - low > FINEST:
        xs = np.linspace(low, high, PARTS + 1)
        values = np.array([f(x) for x in xs])
        # Not ``step_hunt.excess``, which cannot see a step in the first or last part.
        change = np.diff(values)
        unusual = np.abs(change - np.median(change))
        i = int(np.argmax(unusual))
        low, high = float(xs[i]), float(xs[i + 1])
        if trail is not None:
            trail.append([high - low, float(values[i + 1] - values[i]), float(unusual[i])])
    return low, high, f(high) - f(low)


def terms(fit) -> dict:
    """The parts of the log evidence, each with the factor -1/2 it enters with."""
    inversion = fit.inversion
    return {
        "chi_squared": -0.5 * float(inversion.fast_chi_squared),
        "regularization": -0.5 * float(inversion.regularization_term),
        "log_det_curvature_reg": -0.5 * float(inversion.log_det_curvature_reg_matrix_term),
        "log_det_regularization": 0.5 * float(inversion.log_det_regularization_matrix_term),
    }


def _mapper(fit):
    return fit.inversion.linear_obj_list[0]


def _triangles(fit):
    """The triangulation of a Delaunay mesh as a set of vertex triples, else None."""
    interpolator = _mapper(fit).interpolator
    if not hasattr(interpolator, "delaunay"):
        return None
    points = interpolator.mesh_grid_xy
    from scipy.spatial import Delaunay

    return {tuple(sorted(map(int, s))) for s in Delaunay(np.asarray(points)).simplices}


def _swaps(first, second) -> int:
    rays = [np.asarray(_mapper(f).source_plane_data_grid.array) for f in (first, second)]
    return int(sum((np.argsort(a) != np.argsort(b)).sum() for a, b in zip(rays[0].T, rays[1].T)))


def with_parts(fit, other, names) -> float:
    """The log evidence of ``fit`` once the named inputs of its solve are those of ``other``.

    ``fit`` must be new, so that nothing that depends on those inputs is cached yet.
    """
    for name in names:
        fit.inversion.__dict__[name] = np.array(getattr(other.inversion, name))
    return float(sum(terms(fit).values()))


def _changed(first, second, relative: float = 1e-6) -> int:
    """How many entries differ by more than ``relative`` of the largest one."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    return int((np.abs(second - first) > relative * np.abs(first).max()).sum())


def regularization_parts(a, b) -> dict:
    """What the regularization matrix is built from, compared between two fits."""
    mappers = [_mapper(f) for f in (a, b)]
    out = {
        "adapt_weights_changed": _changed(
            *(m.regularization.regularization_weights_from(linear_obj=m) for m in mappers)
        )
    }
    touched = [(np.asarray(m.mapping_matrix) > 0).any(axis=0) for m in mappers]
    out["source_pixels_first_or_last_touched"] = int((touched[0] != touched[1]).sum())
    if hasattr(mappers[0].interpolator, "delaunay"):
        sizes = [np.asarray(m.interpolator.delaunay.splitted_sizes) for m in mappers]
        out["cross_points_in_or_out_of_the_mesh"] = int((sizes[0] != sizes[1]).sum())
        out["pixel_areas_changed"] = _changed(*(m.interpolator.dual_areas for m in mappers))
    return out


def compare(fit_from, first_model, second_model) -> dict:
    """What differs between two models; every matrix difference is counted above 1e-6 of its largest entry."""
    a, b = fit_from(first_model), fit_from(second_model)
    terms_a, terms_b = terms(a), terms(b)
    out = {
        "step": sum(terms_b.values()) - sum(terms_a.values()),
        "terms": {k: terms_b[k] - terms_a[k] for k in terms_a},
        "rays_moved_in_order": _swaps(a, b),
        "routes": [type(f.inversion).__name__ for f in (a, b)],
    }
    mapping = [np.asarray(_mapper(f).mapping_matrix) for f in (a, b)]
    changed = np.abs(mapping[1] - mapping[0])
    out["image_pixels_reweighted"] = int((changed.max(axis=1) > 1e-6).sum())
    out["largest_weight_change"] = float(changed.max())
    out["mappings_added_or_removed"] = int(((mapping[0] > 0) != (mapping[1] > 0)).sum())
    for name in ("curvature_matrix", "regularization_matrix"):
        one, two = (np.asarray(getattr(f.inversion, name)) for f in (a, b))
        difference = np.abs(two - one)
        out[name] = {
            "entries_changed": int((difference > 1e-6 * np.abs(one).max()).sum()),
            "largest_change": float(difference.max() / np.abs(one).max()),
        }
    zero = [np.asarray(f.inversion.reconstruction) <= 0.0 for f in (a, b)]
    out["source_pixels_at_zero"] = [int(z.sum()) for z in zero]
    out["source_pixels_that_join_or_leave_zero"] = int((zero[0] != zero[1]).sum())
    triangles = [_triangles(f) for f in (a, b)]
    if triangles[0] is not None:
        out["triangles_changed"] = len(triangles[0] - triangles[1])
    out |= regularization_parts(a, b)
    whole = [
        sum(terms(fit_from(m, whole_counts=True)).values()) for m in (first_model, second_model)
    ]
    out["step_with_whole_ray_counts"] = whole[1] - whole[0]
    start = sum(terms_a.values())
    out["step_from_regularization_only"] = (
        with_parts(fit_from(first_model), b, ["regularization_matrix"]) - start
    )
    out["step_from_mapping_only"] = (
        with_parts(fit_from(first_model), b, ["curvature_matrix", "data_vector"]) - start
    )
    return out


def hunt(model, analysis, checked: dict, count: int, keep=None, whole_counts=False) -> list[dict]:
    """One record per followed interval of the slices of ``checked`` (a ``--properties`` output).

    With ``whole_counts`` the slices are measured again with whole ray counts, and followed with them.
    """
    by_prior_place = "smoothness" in checked
    slices = (checked if by_prior_place else checked["probes"])["smoothness"]["details"]["slices"]
    parameters = property_cell.parameters_from(model)
    values = checked["points"][0]["values"]
    theta = [values[name] for name in parameters.names]

    def fit_from(vector, whole_counts=False):
        instance = model.instance_from_vector(vector=list(vector), ignore_assertions=True)
        if whole_counts:  # the adaptive weights as they were before PyAutoArray#802
            instance.galaxies.source.pixelization.regularization.smooth_counts = False
        return analysis.analysis_for(instance).fit_from(instance=instance)

    def value(vector):
        instance = model.instance_from_vector(vector=list(vector), ignore_assertions=True)
        if whole_counts:
            instance.galaxies.source.pixelization.regularization.smooth_counts = False
        return float(analysis.log_likelihood_function(instance))

    rows = []
    for row in slices:
        if keep and row["window"] not in keep:
            continue
        line = slice_line(row, theta, parameters, by_prior_place)
        if whole_counts:
            ts = np.linspace(-row["half_width"], row["half_width"], len(row["values"]))
            row = {**row, "class": "not judged", "values": [value(line(t)) for t in ts]}
        excess = step_hunt.excess_on_a_curve(
            np.array([np.nan if v is None else v for v in row["values"]], float)
        )
        for low, high in most_irregular(row, count):
            trail = []
            low, high, step = narrow(lambda t, line=line: value(line(t)), low, high, trail)
            found = {
                "slice": {k: row[k] for k in ("direction", "window", "class")},
                "by_prior_place": by_prior_place,
                "range_of_slice": float(np.ptp([v for v in row["values"] if v is not None])),
                "largest_irregularity_of_slice": float(np.nanmax(excess)),
                "at": low,
                "width": high - low,
                "step": step,
                "trail": trail,
            }
            if abs(step) > 1e-9:
                found["pair"] = compare(fit_from, line(low), line(high))
            rows.append(found)
            print(json.dumps(found), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checked", type=Path, required=True, action="append")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-slice", type=int, default=1)
    parser.add_argument("--whole-counts", action="store_true")
    parser.add_argument("--window", choices=("wide", "narrow"), action="append")
    parser.add_argument("cell", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    def run_pairs(model, analysis, theta, **kwargs):
        rows = []
        for path in args.checked:
            checked = json.loads(path.read_text())
            rows += hunt(model, analysis, checked, args.per_slice, args.window, args.whole_counts)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"finest": FINEST, "steps": rows}, indent=1) + "\n")

    property_cell.run_properties = run_pairs
    sys.argv = [*args.cell, "--properties"]
    runpy.run_path(args.cell[0], run_name="__main__")


if __name__ == "__main__":
    main()
