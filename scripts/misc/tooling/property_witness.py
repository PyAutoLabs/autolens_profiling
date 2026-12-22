"""The ``properties.json`` witness convention: tolerances, verdict rules and validator (stdlib only).

A properties witness records six named checks of one mirrored cell's likelihood
(autolens_profiling#570). It sits beside the cell's other measurements::

    results/<dataset_type>/<variant>/<instrument>/<setup_id>/<host_class>[/<model_variant>]/properties.json

``scripts/misc/hazards/properties.py`` measures the checks and ``property_cell.py`` writes the
file. ``build_catalogue.py`` turns each witness into a ``profiling-summary@3`` record with
``measurement: properties``. Validate every committed witness with::

    python scripts/misc/tooling/property_witness.py --check

The rules live here so the writer and the validator share one copy:

- :data:`TOLERANCES` is the only table of tolerances. A check that needs a tolerance with
  ``agreed: False`` is ``inconclusive``, says so, and still reports its value. Setting ``agreed``
  to ``True`` is the only change needed once a human agrees one.
- :func:`judge` gives a check's verdict from what it measured. The validator repeats it.
- :func:`slice_class` says what a likelihood slice looks like. The validator repeats it too.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

SCHEMA = "properties-witness"
VERSION = 1
FILENAME = "properties.json"
#: The record headline Pulse expects: how many checks the record holds, never a grade.
METRIC = "probes_recorded"
CHECKS = (
    "repeatability",
    "prior_finite",
    "parameter_limits",
    "smoothness",
    "mock_truth",
    "local_shape",
)
BACKENDS = ("jax", "numba")
STATUSES = ("passed", "failed", "inconclusive", "unsupported", "not_measured")
#: Statuses of a check that did not run.
NOT_RUN = ("unsupported", "not_measured")
EXPECTATIONS = (None, "expected", "unexpected")
EPS = sys.float_info.epsilon

#: Every tolerance the verdicts read. None is agreed yet: a human agrees each one.
TOLERANCES = {
    "repeat_abs_v1": {
        "value": 1.0e-6,
        "unit": "log_likelihood",
        "reason": "Far below any log-likelihood difference that changes a fit (about 0.5).",
        "agreed": False,
    },
    "irregularity_v1": {
        "value": 1.0e-3,
        "unit": "fraction of the slice's range",
        "reason": "A jump of 0.2% of the slice's range reaches it; a smooth curve sampled at 41 "
        "points stays well below it.",
        "agreed": False,
    },
    "rounding_floor_v1": {
        "value": 64.0,
        "unit": "fp64 rounding units of the largest |log L| in the slice",
        "reason": "Changes below this are summation rounding, not the shape of the likelihood.",
        "agreed": False,
    },
    "mock_bias_se_v1": {
        "value": 3.0,
        "unit": "standard errors of the mean",
        "reason": "An unbiased likelihood exceeds it in about 1 run in 200 with 32 mocks.",
        "agreed": False,
    },
    "hessian_asymmetry_v1": {
        "value": 1.0e-3,
        "unit": "fraction of the largest Hessian entry",
        "reason": "An exact Hessian is symmetric, so asymmetry measures the error of this one.",
        "agreed": False,
    },
    "condition_v1": {
        "value": 1.0e6,
        "unit": "dimensionless, parameters in units of their prior width",
        "reason": "Above it the best and worst measured directions differ in width by over 1000.",
        "agreed": False,
    },
}

# ---- slices ---------------------------------------------------------------------------------

#: What a slice can look like, worst first. ``unresolved`` and ``interrupted`` are not verdicts
#: on the likelihood: the sampling could not tell.
SLICE_CLASSES = (
    "broken",
    "jump",
    "rough",
    "spike",
    "kink",
    "flat",
    "unresolved",
    "interrupted",
    "smooth",
)
SLICE_MEANINGS = {
    "broken": "a numerical failure inside the slice",
    "jump": "a step in value",
    "rough": "noise, or more than three breaks",
    "spike": "a narrow dip or peak, or a break near the end of the slice, with too few points "
    "beside it to tell a jump from a kink",
    "kink": "continuous, with a sudden change of slope",
    "flat": "no change above rounding (piecewise constant, or insensitive to this direction)",
    "unresolved": "smooth-looking structure too fine for the sample spacing",
    "interrupted": "rejected models inside the slice, so its shape was not judged",
    "smooth": "smooth at this spacing",
}
NOT_SMOOTH = ("jump", "rough", "spike", "kink", "flat")
#: More breaks than this in one slice is ``rough``.
MAX_BREAKS = 3
_MIN_POINTS = 9
#: Points a stretch needs on each side of a break before the break can be called a jump or a kink:
#: the fewest that show the stretch itself is smooth.
_MIN_SIDE = 5


def _finite(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _extrapolate(values, start, step, x):
    """The polynomial through ``values`` (at ``start``, ``start + step``, ...) at ``x``."""
    nodes = [start + step * i for i in range(len(values))]
    total = 0.0
    for i, value in enumerate(values):
        weight = 1.0
        for j, node in enumerate(nodes):
            if j != i:
                weight *= (x - node) / (nodes[i] - node)
        total += weight * value
    return total


def _find_breaks(residuals, bad, n):
    """The fewest intervals ``(i, i + 1)`` that explain every irregular point, or None.

    A break between points i and i+1 disturbs only the residuals centred on i-1 to i+2.
    """
    reach = {
        i: frozenset(c for c in range(i - 1, i + 3) if c in residuals)
        for i in range(n - 1)
        if any(c in bad for c in range(i - 1, i + 3))
    }
    for size in range(1, MAX_BREAKS + 1):
        best = None
        for chosen in combinations(sorted(reach), size):
            covered = frozenset().union(*(reach[i] for i in chosen))
            if bad <= covered:
                weight = sum(residuals[c] for c in covered)
                if best is None or weight > best[0]:
                    best = (weight, chosen)
        if best is not None:
            return list(best[1])
    return None


def slice_class(values, failures: int, rejected: int, tolerances=None) -> dict:
    """What an evenly spaced slice of log-likelihoods looks like.

    Each point is compared with the cubic through its four neighbours. ``irregularity`` is the
    largest difference over the slice's range (0 when it is below rounding). A local excess is a
    break: it is a ``kink`` when the curves on either side meet between the two points, else a
    ``jump``. With under five points on a side it is a ``spike``: the sampling cannot say which. An
    excess in too many places is ``rough``.
    """
    table = TOLERANCES if tolerances is None else tolerances
    blank = {"irregularity": None, "breaks": []}
    if failures:
        return {"class": "broken", **blank}
    if rejected:
        return {"class": "interrupted", **blank}
    n = len(values)
    if n < _MIN_POINTS:
        raise ValueError(f"a slice needs at least {_MIN_POINTS} points, got {n}")
    floor = table["rounding_floor_v1"]["value"] * EPS * max(1.0, *(abs(v) for v in values))
    span = max(values) - min(values)
    if span <= floor:
        return {"class": "flat", "irregularity": 0.0, "breaks": []}
    fourth = {
        c: values[c - 2] - 4 * values[c - 1] + 6 * values[c] - 4 * values[c + 1] + values[c + 2]
        for c in range(2, n - 2)
    }
    residuals = {c: abs(d) / 6.0 for c, d in fourth.items()}
    largest = max(residuals.values())
    irregularity = 0.0 if largest <= floor else largest / span
    limit = max(floor, table["irregularity_v1"]["value"] * span)
    if largest <= limit:
        return {"class": "smooth", "irregularity": irregularity, "breaks": []}
    bad = frozenset(c for c, r in residuals.items() if r > limit)
    found = _find_breaks(residuals, bad, n)
    if found is None:
        # Neighbouring residuals of noise have opposite signs; those of a curve agree.
        series = [fourth[c] for c in sorted(fourth)]
        together = sum(a * b for a, b in zip(series, series[1:]))
        kind = "unresolved" if together > 0 else "rough"
        return {"class": kind, "irregularity": irregularity, "breaks": []}
    breaks = []
    edges = [-1, *found, n - 1]
    for k, i in enumerate(found, start=1):
        if min(i - edges[k - 1], edges[k + 1] - i) < _MIN_SIDE:
            breaks.append({"after_point": i, "kind": "spike", "size": None})
            continue
        left = values[max(edges[k - 1] + 1, i - 3) : i + 1]
        right = values[i + 1 : min(edges[k + 1], i + 4) + 1]
        gaps = [
            _extrapolate(right, i + 1, 1, x) - _extrapolate(left, i + 1 - len(left), 1, x)
            for x in (i, i + 1)
        ]
        meets = gaps[0] * gaps[1] < 0 or min(map(abs, gaps)) <= 2 * limit
        breaks.append(
            {
                "after_point": i,
                "kind": "kink" if meets else "jump",
                "size": 0.0 if meets else min(map(abs, gaps)),
            }
        )
    kinds = {b["kind"] for b in breaks}
    kind = next(k for k in SLICE_CLASSES if k in kinds)
    return {"class": kind, "irregularity": irregularity, "breaks": breaks}


#: The four classes of a direction, most serious first, each with the slice classes it covers.
DIRECTION_CLASSES = {
    "jump": ("jump",),
    "rough": ("rough", "spike", "kink"),
    "flat": ("flat",),
    "smooth": ("smooth",),
}
#: A slice of one of these classes could not be judged.
UNJUDGED = ("broken", "unresolved", "interrupted")


def direction_class(classes) -> str | None:
    """The most serious class among one direction's slices.

    ``None`` (not assessed) when a slice could not be judged and no other slice shows a jump or
    roughness: the unjudged one might hide either.
    """
    found = next((d for d, covers in DIRECTION_CLASSES.items() if set(covers) & set(classes)), None)
    if found not in ("jump", "rough") and set(UNJUDGED) & set(classes):
        return None
    return found


def direction_counts(slices) -> dict:
    """``directions_<class>`` counts: each assessed direction is in exactly one."""
    by_direction = {}
    for s in slices:
        by_direction.setdefault(s["direction"], []).append(s["class"])
    found = [direction_class(classes) for classes in by_direction.values()]
    return {f"directions_{d}": found.count(d) for d in ("smooth", "jump", "rough", "flat")}


# ---- verdicts -------------------------------------------------------------------------------


def _compare(table, ids, passes: bool, finding: str) -> dict:
    """The verdict of a comparison that needs the tolerances ``ids`` (the first is the headline)."""
    out = {"tolerance": table[ids[0]]["value"], "threshold_id": ids[0]}
    open_ids = [i for i in ids if not table[i]["agreed"]]
    if open_ids:
        listed = ", ".join(f"{i} = {table[i]['value']:g}" for i in open_ids)
        return {
            "status": "inconclusive",
            "reason": f"{finding}. Not yet agreed: {listed}. At the proposed values it would "
            f"{'pass' if passes else 'fail'}",
            **out,
        }
    return {"status": "passed" if passes else "failed", "reason": finding, **out}


def _numerical(counts) -> dict | None:
    """The verdict numerical failures give on their own, or None. It needs no tolerance."""
    if counts["failures"]:
        kinds = [
            f"{counts[k]} {k}" for k in ("nan", "infinite", "exceptions", "gradients") if counts[k]
        ]
        return {
            "status": "failed",
            "reason": f"{counts['failures']} of {counts['evaluations']} evaluations failed "
            f"numerically ({', '.join(kinds)})",
        }
    if counts["rejected"] == counts["evaluations"]:
        return {
            "status": "inconclusive",
            "reason": f"All {counts['evaluations']} models were rejected, so nothing was measured",
        }
    return None


def _rejected_note(counts) -> str:
    n = counts["rejected"]
    return f" ({n} rejected model(s), not counted as failures)" if n else ""


def judge(name: str, probe: dict, tolerances=None) -> dict:
    """``{status, reason[, tolerance, threshold_id]}`` of a check from what it measured."""
    table = TOLERANCES if tolerances is None else tolerances
    counts, details, value = probe["counts"], probe["details"], probe.get("value")
    if name == "repeatability":
        if details["disagreements"]:
            return {
                "status": "failed",
                "reason": f"{details['disagreements']} evaluation(s) gave a value one way and none "
                "another way",
            }
        if value is None:
            return _numerical(counts)
        finding = (
            f"Largest change {value:.3g} in log-likelihood over {', '.join(details['routes'])}"
            f"{_rejected_note(counts)}"
        )
        if counts["failures"]:
            finding += f"; {counts['failures']} evaluations failed the same way every time"
        if value == 0.0:  # passes at any tolerance
            return {"status": "passed", "reason": finding}
        return _compare(table, ["repeat_abs_v1"], value <= table["repeat_abs_v1"]["value"], finding)
    numerical = _numerical(counts)
    if numerical:
        return numerical
    if name in ("prior_finite", "parameter_limits"):
        return {
            "status": "passed",
            "reason": f"{counts['evaluations'] - counts['rejected']} of {counts['evaluations']} "
            f"evaluations returned a finite value{_rejected_note(counts)}",
        }
    if name == "smoothness":
        classes = [s["class"] for s in details["slices"]]
        found = [
            f"{c} in {classes.count(c)}" for c in SLICE_CLASSES if c in classes and c != "smooth"
        ]
        finding = f"Of {len(classes)} slices: " + (", ".join(found) or "all smooth")
        if {"kink", "spike"} & set(classes):
            finding += " (a kink or spike counts as a rough direction)"
        directions = len({s["direction"] for s in details["slices"]})
        unassessed = directions - sum(direction_counts(details["slices"]).values())
        if unassessed:
            finding += f". Directions not assessed: {unassessed} of {directions}"
        failed = any(c in NOT_SMOOTH for c in classes)
        if not failed and found:
            return {"status": "inconclusive", "reason": finding}
        return _compare(table, ["irregularity_v1", "rounding_floor_v1"], not failed, finding)
    if value is None and name == "mock_truth":
        return {"status": "inconclusive", "reason": "Fewer than two mocks gave a value"}
    if name == "mock_truth":
        error = probe["uncertainty"]
        finding = (
            f"Mean chi-squared is {value:+.3g} from the expected {details['expected']:g} (as a "
            f"fraction), +/- {error:.2g}; scatter {details['scatter']:.3g} +/- "
            f"{details['scatter_uncertainty']:.2g}{_rejected_note(counts)}"
        )
        if not error:
            return {"status": "inconclusive", "reason": f"{finding}. No scatter between mocks"}
        ok = abs(value) <= table["mock_bias_se_v1"]["value"] * error
        return _compare(table, ["mock_bias_se_v1"], ok, finding)
    if name == "local_shape":
        ids = ["condition_v1", "hessian_asymmetry_v1"]
        asymmetry = details["asymmetry"]
        if value is None:
            return {
                "status": "inconclusive",
                "reason": f"This point is not inside a peak: the likelihood curves upwards in "
                f"{details['upward_directions']} direction(s)",
            }
        finding = (
            f"Condition number {'at least ' if details['lower_bound'] else ''}{value:.3g}; Hessian "
            f"asymmetry {asymmetry:.2g}; least constrained: {details['softest_parameter']}"
        )
        if asymmetry > table[ids[1]]["value"]:
            return {
                "status": "inconclusive",
                "reason": f"{finding}. The Hessian is too inexact to judge",
            }
        ok = value <= table[ids[0]]["value"]
        if ok and details["lower_bound"]:
            return {"status": "inconclusive", "reason": f"{finding}. Only a lower bound"}
        return _compare(table, ids, ok, finding)
    raise ValueError(f"unknown check {name!r}")


def tolerance_snapshot(tolerances=None) -> dict:
    return copy.deepcopy(TOLERANCES if tolerances is None else tolerances)


# ---- the record's probes --------------------------------------------------------------------

#: Probe fields Pulse accepts; ``details`` and ``elapsed_s`` stay in the witness.
EXPORTED = (
    "status",
    "expectation",
    "point",
    "reason",
    "metric",
    "value",
    "unit",
    "uncertainty",
    "counts",
    "tolerance",
    "threshold_id",
    "unknowns",
)


def exported_block(doc: dict, path: str) -> dict:
    """The ``properties`` block of the catalogue record of one witness."""
    probes = {}
    for name in CHECKS:
        probe = doc["probes"][name]
        probes[name] = {k: probe[k] for k in EXPORTED if k in probe}
        probes[name]["evidence"] = {"path": path, "fragment": f"/probes/{name}"}
    return {
        "points": doc["points"],
        "parameterisation": doc["parameterisation"],
        "probes": probes,
    }


# ---- validation -----------------------------------------------------------------------------

_BANNED = {"score", "scores", "overall"}
_BASE_COUNTS = ("evaluations", "failures", "rejected", "nan", "infinite", "exceptions", "gradients")


def _names(block):
    if isinstance(block, dict):
        for key, value in block.items():
            yield str(key)
            yield from _names(value)
    elif isinstance(block, list):
        for value in block:
            yield from _names(value)


def _validate_tolerances(table) -> list[str]:
    if not isinstance(table, dict) or set(table) != set(TOLERANCES):
        return [f"tolerances must hold exactly {sorted(TOLERANCES)}"]
    errors = []
    for tid, row in table.items():
        if not (
            isinstance(row, dict)
            and _finite(row.get("value"))
            and row["value"] >= 0
            and _text(row.get("unit"))
            and _text(row.get("reason"))
            and isinstance(row.get("agreed"), bool)
        ):
            errors.append(f"tolerances.{tid} must be {{value, unit, reason, agreed}}")
        elif row["agreed"] and not (
            TOLERANCES[tid]["agreed"] and TOLERANCES[tid]["value"] == row["value"]
        ):
            errors.append(f"tolerances.{tid} is not agreed at {row['value']:g} in TOLERANCES")
    return errors


def _validate_slices(slices, table) -> list[str]:
    for i, row in enumerate(slices):
        values = row["values"]
        gaps = sum(v is None for v in values)
        if gaps != row["failures"] + row["rejected"]:
            return [f"probes.smoothness slice {i}: missing values are not failures plus rejected"]
        found = slice_class(values, row["failures"], row["rejected"], table)
        if any(row.get(k) != v for k, v in found.items()):
            return [f"probes.smoothness slice {i}: class disagrees with the slice rule"]
    return []


def _validate_probe(name, probe, points, table) -> list[str]:
    where = f"probes.{name}"
    if not isinstance(probe, dict) or probe.get("status") not in STATUSES:
        return [f"{where}.status must be one of {STATUSES}"]
    errors = []
    if "expectation" not in probe or probe["expectation"] not in EXPECTATIONS:
        errors.append(f"{where}.expectation must be one of {EXPECTATIONS}")
    if "point" not in probe or probe["point"] not in (None, *points):
        errors.append(f"{where}.point must name one of points, or be null")
    if probe["status"] in NOT_RUN:
        if not _text(probe.get("reason")):
            errors.append(f"{where}.reason is required")
        extra = {"metric", "value", "unit", "uncertainty", "counts", "details"} & set(probe)
        if extra:
            errors.append(f"{where}: a check that did not run carries no {sorted(extra)}")
        return errors
    counts = probe.get("counts")
    if not isinstance(counts, dict) or not (
        set(_BASE_COUNTS) <= set(counts) and all(_count(v) for v in counts.values())
    ):
        return errors + [f"{where}.counts must hold the integers {_BASE_COUNTS}"]
    if sum(counts[k] for k in _BASE_COUNTS[3:]) != counts["failures"]:
        errors.append(f"{where}.counts: the kinds of failure do not add up to failures")
    if not 0 < counts["evaluations"] >= counts["failures"] + counts["rejected"]:
        errors.append(f"{where}.counts: failures plus rejected exceed evaluations")
    if not (_text(probe.get("metric")) and _text(probe.get("unit")) and "value" in probe):
        errors.append(f"{where} needs metric, value and unit")
    for key in ("value", "uncertainty"):
        if key in probe and not _finite(probe[key]):
            if probe[key] is not None or not _text((probe.get("unknowns") or {}).get(key)):
                errors.append(f"{where}.{key} must be finite, or null with a reason in unknowns")
    if errors:
        return errors
    try:
        if name == "smoothness":
            errors += _validate_slices(probe["details"]["slices"], table)
            expected = direction_counts(probe["details"]["slices"])
            recorded = {k: n for k, n in probe["counts"].items() if k.startswith("directions_")}
            if recorded != expected:
                errors.append(
                    f"{where}: direction counts must be {expected}, one class for each of the "
                    f"{sum(expected.values())} assessed direction(s)"
                )
        verdict = judge(name, probe, table)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return errors + [f"{where}: details are incomplete ({type(exc).__name__}: {exc})"]
    recorded = {
        k: probe[k] for k in ("status", "reason", "tolerance", "threshold_id") if k in probe
    }
    if recorded != verdict:
        errors.append(f"{where}: the verdict disagrees with the rule ({verdict['status']})")
    return errors


def validate(doc, cell: dict | None = None) -> list[str]:
    """Errors in one witness (empty when valid). ``cell``: its folder's facts
    (``catalogue_lifecycle.mirrored``), which the document must repeat."""
    if not isinstance(doc, dict):
        return ["not an object"]
    errors = []
    if doc.get("schema") != SCHEMA or doc.get("version") != VERSION:
        errors.append(f"schema/version must be {SCHEMA}@{VERSION}")
    for key in ("autolens_version", "setup_id", "host_class", "instrument", "rejection_rule"):
        if not _text(doc.get(key)):
            errors.append(f"{key} is required")
    if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", str(doc.get("measured_at"))):
        errors.append("measured_at must be a UTC time (YYYY-MM-DDTHH:MM:SSZ)")
    if doc.get("backend") not in BACKENDS or not str(doc.get("setup_id")).startswith(
        f"{doc.get('backend')}_"
    ):
        errors.append(f"backend must be one of {BACKENDS} and match setup_id")
    banned = sorted({n for n in _names(doc) if _BANNED & set(re.findall(r"[a-z]+", n.lower()))})
    if banned:
        errors.append(f"no field may be named as a grade of the whole likelihood: {banned}")
    if cell is not None:
        said = {
            **(doc.get("likelihood") or {}),
            **{k: doc.get(k) for k in ("instrument", "setup_id", "host_class")},
        }
        for key, value in said.items():
            if cell.get(key) != value:
                errors.append(f"{key} {value!r} is not the folder's {cell.get(key)!r}")
    points = doc.get("points")
    if not isinstance(points, list) or not all(
        isinstance(p, dict)
        and _text(p.get("id"))
        and _text(p.get("description"))
        and isinstance(p.get("values"), dict)
        and all(_finite(v) for v in p["values"].values())
        for p in points
    ):
        errors.append("points must list {id, description, values}")
        points = []
    param = doc.get("parameterisation")
    if not isinstance(param, dict) or not (
        _text(param.get("id"))
        and _text(param.get("description"))
        and _count(param.get("n_parameters"))
    ):
        errors.append("parameterisation must be {id, description, n_parameters}")
    table_errors = _validate_tolerances(doc.get("tolerances"))
    errors += table_errors
    probes = doc.get("probes")
    if not isinstance(probes, dict) or set(probes) != set(CHECKS):
        return errors + [f"probes must hold exactly {CHECKS}"]
    if table_errors:
        return errors
    ids = [p["id"] for p in points]
    for name in CHECKS:
        errors += _validate_probe(name, probes[name], ids, doc["tolerances"])
    return errors


def main(argv=None) -> int:
    import catalogue_lifecycle as lc

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--check", action="store_true", help="exit 1 when a witness is invalid")
    args = parser.parse_args(argv)
    paths = sorted((args.root / "results").rglob(FILENAME))
    bad = 0
    for path in paths:
        relative = path.relative_to(args.root).as_posix()
        cell = lc.mirrored(relative)
        try:
            errors = validate(json.loads(path.read_text()), cell)
        except ValueError as exc:
            errors = [f"unreadable ({exc})"]
        if cell is None:
            errors.append("not in a cell folder of the results tree")
        for error in errors:
            print(f"{relative}: {error}")
        bad += bool(errors)
    print(f"properties: {len(paths) - bad} witness(es) valid" + (f", {bad} invalid" if bad else ""))
    return 1 if (args.check and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
