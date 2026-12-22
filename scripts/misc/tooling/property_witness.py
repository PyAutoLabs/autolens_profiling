"""The ``properties.json`` witness convention: tolerances, verdict rules and validator (stdlib only).

A properties witness records six named checks of one mirrored cell's likelihood
(autolens_profiling#570). It sits beside the cell's other measurements::

    results/<dataset_type>/<variant>/<instrument>/<setup_id>/<host_class>[/<model_variant>]/properties.json

``scripts/misc/hazards/properties.py`` measures the checks and ``property_cell.py`` writes the
file. ``build_catalogue.py`` turns each witness into a ``profiling-summary@3`` record with
``measurement: properties``. Validate every committed witness with::

    python scripts/misc/tooling/property_witness.py --check

The rules live here so the writer and the validator share one copy:

- :data:`TOLERANCES` is the only table of tolerances. A human agrees each one, for every likelihood
  family (``dataset_type``) or for those in its ``agreed_for``. A check that needs a tolerance not
  agreed for its likelihood is ``inconclusive``, says so, and still reports its value.
- The method also has fixed constants, which are not tolerances. No human has ruled on them:

  - the first look at a slice: ``MAX_BREAKS`` (3), ``_MIN_POINTS`` (9), ``_MIN_SIDE`` (5) and
    ``_MEET`` (2, how many limits apart two curves may be and still meet at a kink);
  - where to sample more finely: ``ZOOM`` (5), ``LEVELS`` (3), ``MAX_SUSPECTS`` (3),
    ``_FIRST_WIDTH`` (16) and ``_WIDTH`` (8);
  - how fast an irregularity must fall as the spacing shrinks: ``_SMOOTH_FALL`` (0.07) and
    ``_KINK_FALL`` (0.5);
  - noise, a spike and a jump at the finest spacing: ``_ROUGH_LEVEL`` (0.1), ``_BESIDE_LEVEL``
    (0.05) and ``_STEP_MATCH`` (0.2);
  - when a missing change is ``flat``: ``_CLEARLY_ABOVE`` (2).
- :func:`measured` gives a check's value and counts from the outcomes it recorded, and
  :func:`judge` its verdict. The writer calls both, and the validator repeats both.
- :func:`examine` says what a likelihood slice looks like, and where to sample it more finely.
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
from statistics import NormalDist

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

#: The likelihood families (``dataset_type``) of a scoped agreement.
WEAK = ["weak"]
POINT_SOURCE = ["point_source_source"]
#: The human's ruling, in their words. The reviewer's opinions set the scope of each agreement.
_RULING = {"agreed_on": "2026-12-22", "ruling": "agree the limits the reviewer agrees with"}
#: Every tolerance the verdicts read, and the likelihood families it is agreed for (``"all"``, or a
#: list; a family added later is not in a list). A witness keeps
#: the table it was judged with, and needs only the ids in :data:`NEEDS` of the checks it ran, so a
#: new id here does not invalidate old witnesses.
TOLERANCES = {
    "repeat_abs_v1": {
        "value": 1.0e-6,
        "unit": "log_likelihood",
        "reason": "Far below any log-likelihood difference that changes a fit (about 0.5), and far "
        "above the 2e-13 of the weak-lensing pilot. Smoothness uses it too: an irregularity "
        "smaller than this may be the rounding of large terms that cancel, so it is not judged. "
        "Measured for weak lensing and source-plane point sources only; a pixelised likelihood must "
        "be checked before it is agreed there.",
        "agreed": True,
        "agreed_for": [*WEAK, *POINT_SOURCE],
        **_RULING,
    },
    "irregularity_v1": {
        "value": 1.0e-3,
        "unit": "fraction of the slice's range",
        "reason": "A jump of 0.2% of the slice's range reaches it. Smooth pilot slices stay below "
        "1e-6. A smooth feature 2 to 4 samples wide exceeds it, so an excess only starts the "
        "finer sampling that decides.",
        "agreed": True,
        "agreed_for": "all",
        **_RULING,
    },
    "rounding_floor_v1": {
        "value": 64.0,
        "unit": "fp64 rounding units of the largest |log L| in the slice",
        "reason": "Smaller changes are rounding: the narrow weak-lensing slices show 12 to 18 "
        "units. It cannot see larger terms that cancel inside the likelihood.",
        "agreed": True,
        "agreed_for": "all",
        **_RULING,
    },
    "mock_bias_se_v1": {
        "value": 3.0,
        "unit": "standard errors of the mean",
        "reason": "With 32 mocks an unbiased likelihood exceeds it in about 1 run in 180 at 3000 "
        "degrees of freedom, 1 in 97 at 6 and 1 in 51 at 2, where chi-squared is skewed. That "
        "assumes an exact chi-squared. The point source at sigma 0.05 is only approximately one "
        "and exceeds it in about 1 run in 22 (9 of 200, all low; its true bias is -0.023 +/- 0.011 "
        "over 6400 mocks).",
        "agreed": True,
        "agreed_for": WEAK,
        **_RULING,
    },
    "hessian_asymmetry_v1": {
        "value": 1.0e-3,
        "unit": "fraction of the largest Hessian entry",
        "reason": "An exact Hessian is symmetric, so asymmetry measures the error of this one. The "
        "weak-lensing pilot gives 8e-12.",
        "agreed": True,
        "agreed_for": "all",
        **_RULING,
    },
}
#: The tolerances each check reads, the headline one first.
NEEDS = {
    "repeatability": ("repeat_abs_v1",),
    "prior_finite": (),
    "parameter_limits": (),
    "smoothness": ("irregularity_v1", "rounding_floor_v1", "repeat_abs_v1"),
    "mock_truth": ("mock_bias_se_v1",),
    "local_shape": ("hessian_asymmetry_v1",),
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
    "below_rounding",
    "smooth",
)
SLICE_MEANINGS = {
    "broken": "a numerical failure inside the slice",
    "jump": "a step in value",
    "rough": "noise at every spacing",
    "spike": "a dip or peak that stays sharp at every spacing",
    "kink": "continuous, with a sudden change of slope",
    "flat": "no change above rounding (piecewise constant, or insensitive to this direction)",
    "unresolved": "an irregularity that finer sampling did not settle, or one below repeat_abs_v1; "
    "or no change above rounding, when the direction's other slice cannot say if one was due",
    "interrupted": "rejected models inside the slice, so its shape was not judged",
    "below_rounding": "no change above rounding, and the wide slice predicts none in this window",
    "smooth": "smooth at the sampled scale",
}
NOT_SMOOTH = ("jump", "rough", "spike", "kink", "flat")
#: More breaks than this in one slice is ``rough``.
MAX_BREAKS = 3
_MIN_POINTS = 9
#: Points a stretch needs on each side of a break before the break can be called a jump or a kink:
#: the fewest that show the stretch itself is smooth.
_MIN_SIDE = 5
#: Curves either side of a break that come within this many limits of each other meet: a kink.
_MEET = 2


def _finite(value) -> bool:
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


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


def _fourth_differences(values) -> dict:
    return {
        c: values[c - 2] - 4 * values[c - 1] + 6 * values[c] - 4 * values[c + 1] + values[c + 2]
        for c in range(2, len(values) - 2)
    }


def _rounding_floor(values, table) -> float:
    return table["rounding_floor_v1"]["value"] * EPS * max(1.0, *(abs(v) for v in values))


def slice_class(values, failures: int, rejected: int, tolerances=None) -> dict:
    """What an evenly spaced slice of log-likelihoods looks like at first, before finer sampling.

    A smooth feature only a few samples wide can look like any of the irregular classes here, so
    :func:`examine` samples around an irregularity before it gives the slice its class.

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
    floor = _rounding_floor(values, table)
    span = max(values) - min(values)
    if span <= floor:
        return {"class": "flat", "irregularity": 0.0, "breaks": []}
    fourth = _fourth_differences(values)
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
        meets = gaps[0] * gaps[1] < 0 or min(map(abs, gaps)) <= _MEET * limit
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


# ---- finer sampling around an irregularity ---------------------------------------------------

#: Each level samples this many times more finely than the one before.
ZOOM = 5
#: At most this many levels, so the finest spacing is 1/125 of the slice's.
LEVELS = 3
#: At most this many irregular places of one slice are sampled.
MAX_SUSPECTS = 3
#: Width of the first level in slice spacings, and of the later ones in the last level's spacings.
_FIRST_WIDTH, _WIDTH = 16, 8
#: The most evaluations finer sampling can add to one slice.
MAX_EXTRA = MAX_SUSPECTS * (_FIRST_WIDTH * ZOOM + 1 + (LEVELS - 1) * (_WIDTH * ZOOM + 1))
#: A level's summed irregularity over the last level's, for the same stretch. It stays near 1 at a
#: jump and near 1/5 at a kink (0.1 to 0.4 with alignment). At a resolved smooth feature it is
#: about 1/125.
_SMOOTH_FALL, _KINK_FALL = 0.07, 0.5
#: At the finest level: noise fills half the stretch above this fraction of the largest residual;
#: a spike leaves more than this fraction beside its worst interval; and a jump matches the
#: residuals 1 : 3 : 3 : 1 of a step to this fraction. Some sharp dips and cusps pass none of these
#: at every alignment with the samples, and stay ``unresolved``.
_ROUGH_LEVEL, _BESIDE_LEVEL, _STEP_MATCH = 0.1, 0.05, 0.2
#: A change predicted to be this many times the rounding floor, and absent, is ``flat``.
_CLEARLY_ABOVE = 2.0


def _suspects(residuals, bad):
    """``([(centre, [bad points])], complete)``: where to sample, the most irregular first.

    Not ``complete`` when the irregular points are too many or too spread out to sample them all.
    """
    groups = []
    for c in sorted(bad):
        if groups and c - groups[-1][-1] <= 4:
            groups[-1].append(c)
        else:
            groups.append([c])
    if len(groups) <= MAX_SUSPECTS and all(g[-1] - g[0] <= _FIRST_WIDTH - 4 for g in groups):
        groups.sort(key=lambda g: -max(residuals[c] for c in g))
        return [(g[0] + g[-1]) / 2 for g in groups], True
    return [float(max(bad, key=lambda c: residuals[c]))], False


def _shape_at_finest(values, residuals, falls) -> tuple:
    """``(kind, size)`` of an irregularity that outlasted every level."""
    largest = max(residuals.values())
    if sum(r > _ROUGH_LEVEL * largest for r in residuals.values()) >= len(residuals) / 2:
        return "rough", None
    near = {
        i: math.fsum(residuals.get(c, 0.0) for c in range(i - 1, i + 3))
        for i in range(len(values) - 1)
    }
    i = max(near, key=near.get)
    beside = max((r for c, r in residuals.items() if not i - 1 <= c <= i + 2), default=0.0)
    if beside > _BESIDE_LEVEL * largest:  # sharp on both sides of a point, not one step or corner
        return ("spike", None) if min(falls) > _SMOOTH_FALL else ("unresolved", None)
    if min(falls) >= _KINK_FALL:
        # One step leaves the pattern 1 : 3 : 3 : 1 around it.
        middle = (residuals.get(i, 0.0) + residuals.get(i + 1, 0.0)) / 2
        step = all(
            abs(residuals.get(c, 0.0) * weight - middle) <= _STEP_MATCH * middle
            for c, weight in ((i - 1, 3), (i, 1), (i + 1, 1), (i + 2, 3))
        )
        return ("jump", abs(values[i + 1] - values[i])) if step else ("spike", None)
    if _SMOOTH_FALL < min(falls) and max(falls) < _KINK_FALL:
        return "kink", 0.0
    return "unresolved", None


def examine(row: dict, tolerances=None) -> tuple:
    """``(result, None)`` once a slice's class is settled, else ``(None, zoom)``.

    ``row`` holds the slice's ``values`` and the ``zooms`` sampled so far. ``zoom`` is the next
    stretch to sample: ``{start, step, points}`` in units of the slice's spacing, from its first
    point. A smooth feature's irregularity falls fast as the spacing shrinks and a jump's does
    not, so only one that outlasts every level is a ``jump``, ``kink``, ``spike`` or ``rough``.
    """
    table = TOLERANCES if tolerances is None else tolerances
    values = row["values"]
    kinds = outcome_kinds(row)
    rejected = kinds.count("rejected")
    failures = len(kinds) - rejected - kinds.count("value")
    first = slice_class(values, failures, rejected, table)
    recorded = list(row["zooms"])

    def settled(**changes):
        if recorded:
            raise ValueError("more finer sampling is recorded than the rule asks for")
        return {**first, "first_look": first["class"], "breaks": [], **changes}, None

    if first["class"] in ("broken", "interrupted", "flat", "smooth"):
        return settled()
    span = max(values) - min(values)
    floor = _rounding_floor(values, table)
    limit = max(floor, table["irregularity_v1"]["value"] * span)
    coarse = {float(c): abs(d) / 6.0 for c, d in _fourth_differences(values).items()}
    if max(coarse.values()) <= table["repeat_abs_v1"]["value"]:
        return settled(**{"class": "unresolved"})
    bad = [c for c, r in coarse.items() if r > limit]
    centres, complete = _suspects(coarse, bad)
    found, left = [], [r for r in coarse.values() if r <= limit]
    for centre in centres:
        before, step, width, falls = coarse, 1.0, _FIRST_WIDTH, []
        kind, size = "unresolved", None
        for _ in range(LEVELS):
            width = min(width, (len(values) - 1) / step)
            start = min(max(0.0, centre - width * step / 2), len(values) - 1 - width * step)
            step, points = step / ZOOM, round(width * ZOOM) + 1
            if not recorded:
                return None, {"start": start, "step": step, "points": points}
            zoom = recorded.pop(0)
            if not (
                len(zoom["values"]) == points
                and math.isclose(zoom["start"], start, abs_tol=1e-9)
                and math.isclose(zoom["step"], step)
            ):
                raise ValueError("a finer sample is not where the rule asks for it")
            zoom_kinds = set(outcome_kinds(zoom)) - {"value"}
            if zoom_kinds:
                kind = "interrupted" if zoom_kinds == {"rejected"} else "broken"
                break
            now = {
                start + c * step: abs(d) / 6.0
                for c, d in _fourth_differences(zoom["values"]).items()
            }
            end = start + (points - 1) * step
            whole = math.fsum(r for x, r in before.items() if start - 1e-9 <= x <= end + 1e-9)
            falls.append(math.fsum(now.values()) / whole if whole else math.inf)
            largest = max(now.values())
            if falls[-1] <= _SMOOTH_FALL and largest <= limit:
                kind = "smooth"
                left.append(largest)
                break
            if largest <= floor:
                break
            before, centre, width = now, max(now, key=now.get), _WIDTH
        else:
            residuals = {i: r for i, r in enumerate(now.values(), start=2)}
            kind, size = _shape_at_finest(zoom["values"], residuals, falls[-2:])
        found.append({"near_point": centre, "kind": kind, "size": size})
    kinds_found = {b["kind"] for b in found}
    if kinds_found == {"smooth"} and not complete:
        return settled(**{"class": "unresolved"})
    kind = next(k for k in SLICE_CLASSES if k in kinds_found)
    if kind in ("broken", "interrupted"):
        return settled(**{"class": kind, "irregularity": None})
    if kind != "smooth":
        return settled(**{"class": kind, "breaks": [b for b in found if b["kind"] != "smooth"]})
    largest = max(left)
    return settled(
        **{"class": "smooth", "irregularity": 0.0 if largest <= floor else largest / span}
    )


def _predicted_change(wide: dict, half_width: float) -> float:
    """The change a smooth ``wide`` slice implies within ``half_width`` of its middle.

    It is the range of the quartic through the slice's five middle samples.
    """
    values = wide["values"]
    middle = len(values) // 2
    reach = half_width * middle / wide["half_width"]
    five = values[middle - 2 : middle + 3]
    curve = [_extrapolate(five, -2, 1, reach * k / 4) for k in range(-4, 5)]
    return max(curve) - min(curve)


def _flat_class(flat: dict, other: dict, table) -> str:
    """What a slice without a change above rounding means, given its direction's other slice."""
    if other["class"] == "flat":
        return "flat"
    if other["class"] != "smooth" or other["half_width"] <= flat["half_width"]:
        return "unresolved"
    middle = len(other["values"]) // 2
    five = other["values"][middle - 2 : middle + 3]
    if max(five) - min(five) <= _rounding_floor(other["values"], table):
        return "unresolved"  # a plateau, or a peak too weak to tell from one
    predicted = _predicted_change(other, flat["half_width"])
    floor = _rounding_floor(flat["values"], table)
    if predicted < floor:
        return "below_rounding"
    return "flat" if predicted > _CLEARLY_ABOVE * floor else "unresolved"


def pair_slices(slices, tolerances=None) -> list[str]:
    """Each slice's class once its direction's other slice is known.

    A window too narrow for the change its wide slice predicts to rise above rounding says nothing:
    ``below_rounding``. If the wide slice predicts a change that is not there, it is ``flat``. If
    the wide slice was not judged smooth, or its own middle does not change above rounding, it
    predicts nothing, so the narrow one is ``unresolved``.
    """
    table = TOLERANCES if tolerances is None else tolerances
    kinds = []
    for s in slices:
        others = [o for o in slices if o["direction"] == s["direction"] and o is not s]
        paired = s["class"] == "flat" and others
        kinds.append(_flat_class(s, others[0], table) if paired else s["class"])
    return kinds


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


# ---- measurements ---------------------------------------------------------------------------

_FAILURES = ("nan", "infinite", "exceptions", "gradients")


def outcome_kinds(sample: dict) -> list[str]:
    """What each evaluation of a recorded sample gave: ``value``, ``rejected`` or a failure.

    A sample is ``{values: [number, or null], not_values: {kind: [index]}}``. A gradient's value is
    a list of numbers.
    """
    values, others = sample["values"], sample["not_values"]
    kinds = ["value"] * len(values)
    for kind, indices in others.items():
        if kind not in (*_FAILURES, "rejected"):
            raise ValueError(f"unknown outcome {kind!r}")
        for i in indices:
            if not _count(i) or kinds[i] != "value":
                raise ValueError("an evaluation has two outcomes")
            kinds[i] = kind
    for value, kind in zip(values, kinds):
        numbers = value if isinstance(value, list) else [value]
        good = value is not None and bool(numbers) and all(map(_finite, numbers))
        if good != (kind == "value") or not (good or value is None):
            raise ValueError("an evaluation without a finite value must name its outcome")
    return kinds


def counts_of(*samples) -> dict:
    kinds = [k for s in samples for k in outcome_kinds(s)]
    split = {k: kinds.count(k) for k in _FAILURES}
    return {
        "evaluations": len(kinds),
        "failures": sum(split.values()),
        "rejected": kinds.count("rejected"),
        **split,
    }


def _wilson(k: int, n: int) -> tuple[float, float]:
    """The 95% Wilson interval of ``k`` in ``n``, as ``hazards/_measure.py`` (which needs NumPy)."""
    z, p = NormalDist().inv_cdf(0.975), k / n
    scale = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / scale
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


def _spread(x) -> tuple[float, float]:
    """The mean and sample standard deviation."""
    mean = math.fsum(x) / len(x)
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in x) / (len(x) - 1))


def _eigen(matrix) -> list[tuple]:
    """``(eigenvalue, eigenvector)`` of a symmetric matrix, smallest first (Jacobi rotations)."""
    n = len(matrix)
    a = [list(map(float, row)) for row in matrix]
    v = [[float(i == j) for j in range(n)] for i in range(n)]
    size = math.sqrt(math.fsum(x * x for row in a for x in row))
    for _ in range(60):
        if max((abs(a[i][j]) for i in range(n) for j in range(i)), default=0.0) <= 1e-17 * size:
            break
        for p, q in combinations(range(n), 2):
            if a[p][q] == 0.0:
                continue
            angle = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
            c, s = math.cos(angle), math.sin(angle)
            for row in (*a, *v):  # columns p and q
                row[p], row[q] = c * row[p] - s * row[q], s * row[p] + c * row[q]
            a[p], a[q] = (
                [c * x - s * y for x, y in zip(a[p], a[q])],
                [s * x + c * y for x, y in zip(a[p], a[q])],
            )
    return sorted((a[i][i], [row[i] for row in v]) for i in range(n))


def _measured_repeatability(details, table):
    first, *again = details["samples"]
    if len(again) != len(details["routes"]):
        raise ValueError("one sample for each route is required")
    kinds, changes, disagreements = outcome_kinds(first), [], 0
    for sample in again:
        others = outcome_kinds(sample)
        if len(others) != len(kinds):
            raise ValueError("every route must evaluate the same models")
        disagreements += sum(a != b for a, b in zip(kinds, others))
        changes += [
            abs(b - a)
            for a, b, k, o in zip(first["values"], sample["values"], kinds, others)
            if k == o == "value"
        ]
    return {
        "value": max(changes, default=None),
        "counts": counts_of(*details["samples"]),
        "derived": {"disagreements": disagreements},
    }


def _measured_prior(details, table):
    counts = counts_of(details["sample"])
    finite = details.get("declined_but_finite")
    if finite is not None:
        kinds = outcome_kinds(details["sample"])
        if not all(_count(i) and i < len(kinds) and kinds[i] == "rejected" for i in finite):
            raise ValueError("declined_but_finite must list rejected models")
        if len(set(finite)) != len(finite):
            raise ValueError("declined_but_finite lists a model twice")
        counts["declined_but_finite"] = len(finite)
    low, high = _wilson(counts["failures"], counts["evaluations"])
    return {
        "value": counts["failures"] / counts["evaluations"],
        "uncertainty": (high - low) / 2,
        "counts": counts,
        "derived": {"failure_interval_95": [low, high]},
    }


def _measured_limits(details, table):
    not_values = {}
    for i, row in enumerate(details["limits"]):
        if row["outcome"] != "value":
            not_values.setdefault(row["outcome"], []).append(i)
    values = [row["log_likelihood"] for row in details["limits"]]
    counts = counts_of({"values": values, "not_values": not_values})
    return {"value": counts["failures"] / counts["evaluations"], "counts": counts, "derived": {}}


#: The slices of ``smoothness``: three directions, two windows.
SLICES = tuple((d, w) for d in range(3) for w in ("wide", "narrow"))


def _check_slices(details) -> None:
    """Every slice is present once, or listed in ``absent_slices`` with a reason."""
    absent = details.get("absent_slices", [])
    if not all(_text(a["reason"]) for a in absent):
        raise ValueError("an absent slice needs a reason")
    named = [(s["direction"], s["window"]) for s in (*details["slices"], *absent)]
    if len(named) != len(SLICES) or set(named) != set(SLICES):
        raise ValueError(f"the slices must be {SLICES}, each present once or absent with a reason")


def _measured_smoothness(details, table):
    _check_slices(details)
    slices = []
    for row in details["slices"]:
        result, zoom = examine(row, table)
        if zoom is not None:
            raise ValueError("a slice lacks the finer sampling the rule asks for")
        slices.append({**row, **result})
    slices = [{**s, "class": kind} for s, kind in zip(slices, pair_slices(slices, table))]
    zooms = [z for s in slices for z in s["zooms"]]
    judged = [s["irregularity"] for s in slices if s["irregularity"] is not None]
    return {
        "value": max(judged, default=None),
        "counts": {
            **counts_of(*slices, *zooms),
            "extra_evaluations": sum(len(z["values"]) for z in zooms),
            **direction_counts(slices),
        },
        "derived": {"slices": slices},
    }


def _measured_mocks(details, table):
    """The bias of chi-squared and its error, both from the measured scatter.

    The error of the scatter is a jackknife: a bootstrap of 32 skewed values is 5 to 15% low.
    """
    counts, x = counts_of(details["sample"]), details["chi_squareds"]
    if len(x) != outcome_kinds(details["sample"]).count("value") or not all(map(_finite, x)):
        raise ValueError("one finite chi-squared for each mock with a value is required")
    if not (_finite(details["expected"]) and details["expected"] > 0):
        raise ValueError("expected must be positive")
    if not _count(details["simulator_failures"]):
        raise ValueError("simulator_failures must be a count")
    if len(x) < 3:
        return {"value": None, "uncertainty": None, "counts": counts, "derived": {}}
    x, n = [v / details["expected"] for v in x], len(x)
    mean, scatter = _spread(x)
    left_out = [_spread(x[:i] + x[i + 1 :])[1] for i in range(n)]
    centre = math.fsum(left_out) / n
    error = scatter / math.sqrt(n)
    return {
        "value": mean - 1.0,
        "uncertainty": error,
        "counts": counts,
        "derived": {
            "scatter": scatter,
            "scatter_uncertainty": math.sqrt(
                (n - 1) / n * math.fsum((s - centre) ** 2 for s in left_out)
            ),
            "gaussian_noise_scatter": math.sqrt(2.0 / details["expected"]),
            # A bias this large exceeds the tolerance in about 9 runs of 10 with many degrees of
            # freedom, in as few as half at 6 and in fewer below, where chi-squared is skewed.
            "detectable_bias": (table["mock_bias_se_v1"]["value"] + _NINE_IN_TEN) * error,
        },
    }


_NINE_IN_TEN = NormalDist().inv_cdf(0.9)


def _measured_shape(details, table):
    """The curvature of the peak in units of the prior widths, from gradients each side of it.

    ``gradients`` holds, for each parameter, the gradient one step above and one step below.
    """
    counts, gradients = counts_of(details["gradients"]), details["gradients"]["values"]
    widths, names, step = details["widths"], details["parameters"], details["step"]
    n = len(widths)
    if len(names) != n or len(gradients) != 2 * n:
        raise ValueError("two gradients, a width and a name for each parameter are required")
    if counts["failures"] or counts["rejected"]:
        return {"value": None, "counts": counts, "derived": {}}
    if any(len(g) != n for g in gradients):
        raise ValueError("a gradient has the wrong length")
    hessian = [
        [
            (up - down) * widths[j] / (2.0 * step)
            for j, (up, down) in enumerate(zip(gradients[2 * i], gradients[2 * i + 1]))
        ]
        for i in range(n)
    ]
    scale = max(abs(x) for row in hessian for x in row)
    asymmetry = max(abs(hessian[i][j] - hessian[j][i]) for i in range(n) for j in range(n))
    asymmetry = asymmetry / scale if scale else 0.0
    pairs = _eigen([[-(hessian[i][j] + hessian[j][i]) / 2.0 for j in range(n)] for i in range(n)])
    curvatures = [c for c, _ in pairs]
    noise = max(asymmetry, 1.0e-12) * max(map(abs, curvatures))
    upward = sum(c < -noise for c in curvatures)
    softest = pairs[0][1]
    return {
        "value": curvatures[-1] / max(curvatures[0], noise) if scale and not upward else None,
        "counts": counts,
        "derived": {
            "hessian": hessian,
            "asymmetry": asymmetry,
            "curvatures": curvatures,
            "upward_directions": upward,
            "lower_bound": curvatures[0] <= noise,
            "softest_parameter": names[max(range(n), key=lambda i: abs(softest[i]))],
            "softest_direction": dict(zip(names, softest)),
        },
    }


_MEASURED = {
    "repeatability": _measured_repeatability,
    "prior_finite": _measured_prior,
    "parameter_limits": _measured_limits,
    "smoothness": _measured_smoothness,
    "mock_truth": _measured_mocks,
    "local_shape": _measured_shape,
}


def measured(name: str, details: dict, tolerances=None) -> dict:
    """``{value, counts, derived[, uncertainty]}`` of a check from the outcomes in ``details``.

    ``derived`` holds the entries of ``details`` that follow from the others.
    """
    return _MEASURED[name](details, TOLERANCES if tolerances is None else tolerances)


# ---- verdicts -------------------------------------------------------------------------------


def agreed_for(row: dict, family: str | None) -> bool:
    """Whether a tolerance is agreed for a likelihood family; None is a family no list names."""
    scope = row.get("agreed_for")
    return row["agreed"] and (scope == "all" or (isinstance(scope, list) and family in scope))


def _compare(table, ids, passes: bool, finding: str, family: str | None) -> dict:
    """The verdict of a comparison that needs the tolerances ``ids`` (the first is the headline)."""
    out = {"tolerance": table[ids[0]]["value"], "threshold_id": ids[0]}
    open_ids = [i for i in ids if not agreed_for(table[i], family)]
    if open_ids:
        scoped = any(table[i]["agreed"] for i in open_ids)
        listed = ", ".join(
            f"{i} = {table[i]['value']:g}"
            + (f" (only for {', '.join(table[i]['agreed_for'])})" if table[i]["agreed"] else "")
            for i in open_ids
        )
        return {
            "status": "inconclusive",
            "reason": f"{finding}. Not {'agreed for this likelihood' if scoped else 'yet agreed'}: "
            f"{listed}. At the proposed values it would "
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


def _judge_smoothness(details, counts, table, family) -> dict:
    slices, absent = details["slices"], details.get("absent_slices", [])
    classes = [s["class"] for s in slices]
    found = [f"{c} in {classes.count(c)}" for c in SLICE_CLASSES if c in classes and c != "smooth"]
    finding = f"Of {len(classes)} slices at the sampled scale: " + (
        ", ".join(found) or "all smooth"
    )
    if {"kink", "spike"} & set(classes):
        finding += " (a kink or spike counts as a rough direction)"
    if counts["extra_evaluations"]:
        finding += f". {counts['extra_evaluations']} extra evaluations around irregular places"
    directions = len({s["direction"] for s in slices})
    unassessed = directions - sum(direction_counts(slices).values())
    if unassessed:
        finding += f". Directions not assessed: {unassessed} of {directions}"
    spacings = sorted({2 * s["half_width"] / (len(s["values"]) - 1) for s in slices}, reverse=True)
    finding += (
        f". Not seen: structure narrower than the spacing ({' and '.join(f'{x:g}' for x in spacings)}"
        f"), or below {table['irregularity_v1']['value']:g} of a slice's range (a jump must be about "
        f"{2 * table['irregularity_v1']['value']:g} of it, and more on a slope)"
    )
    if absent:
        finding += f". {len(absent)} slice(s) absent: {absent[0]['reason']}"
    failed = any(c in NOT_SMOOTH for c in classes)
    if not failed and (absent or set(UNJUDGED) & set(classes)):
        return {"status": "inconclusive", "reason": finding}
    return _compare(table, NEEDS["smoothness"], not failed, finding, family)


def _judge_mocks(probe, table, family) -> dict:
    counts, details, value = probe["counts"], probe["details"], probe["value"]
    lost = details["simulator_failures"]
    note = f". The simulator failed for {lost} more mock(s)" if lost else ""
    if value is None:
        return {"status": "inconclusive", "reason": f"Fewer than three mocks gave a value{note}"}
    error = probe["uncertainty"]
    finding = (
        f"Mean chi-squared is {value:+.3g} from the expected {details['expected']:g} (as a "
        f"fraction), +/- {error:.2g}; scatter {details['scatter']:.3g} +/- "
        f"{details['scatter_uncertainty']:.2g}{_rejected_note(counts)}. A bias of "
        f"{details['detectable_bias']:.2g} would be found in about 9 runs of 10 with many degrees "
        f"of freedom, as few as half at 6, fewer below{note}"
    )
    if lost:
        return {"status": "inconclusive", "reason": finding}
    if not error:
        return {"status": "inconclusive", "reason": f"{finding}. No scatter between mocks"}
    ok = abs(value) <= table["mock_bias_se_v1"]["value"] * error
    return _compare(table, NEEDS["mock_truth"], ok, finding, family)


def _judge_shape(details, value, table, family) -> dict:
    """Never a pass or a fail: no limit on the condition number is defined."""
    if value is None:
        upward = details["upward_directions"]
        found = f"curves upwards in {upward} direction(s)" if upward else "does not curve at all"
        return {
            "status": "inconclusive",
            "reason": f"This point is not inside a peak: the likelihood {found}",
        }
    row = table["hessian_asymmetry_v1"]
    finding = (
        f"Condition number {'at least ' if details['lower_bound'] else ''}{value:.3g}; least "
        f"constrained: {details['softest_parameter']}; Hessian asymmetry "
        f"{details['asymmetry']:.2g} (hessian_asymmetry_v1 = {row['value']:g}"
        f"{'' if agreed_for(row, family) else ', not yet agreed'})"
    )
    if details["asymmetry"] > row["value"]:
        return {"status": "inconclusive", "reason": f"{finding}. Too inexact to rely on"}
    return {
        "status": "inconclusive",
        "reason": f"{finding}. Reported only: no limit is set, so it neither passes nor fails",
    }


def judge(name: str, probe: dict, tolerances=None, family: str | None = None) -> dict:
    """``{status, reason[, tolerance, threshold_id]}`` of a check from what it measured.

    ``family`` is the likelihood's ``dataset_type``, which decides the tolerances agreed for it.
    """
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
        return _compare(
            table, NEEDS[name], value <= table["repeat_abs_v1"]["value"], finding, family
        )
    numerical = _numerical(counts)
    if numerical:
        return numerical
    if name in ("prior_finite", "parameter_limits"):
        missed = counts.get("declined_but_finite")
        note = f". JAX gives {missed} of the rejected models a finite value" if missed else ""
        return {
            "status": "passed",
            "reason": f"{counts['evaluations'] - counts['rejected']} of {counts['evaluations']} "
            f"evaluations returned a finite value{_rejected_note(counts)}{note}",
        }
    if name == "smoothness":
        return _judge_smoothness(details, counts, table, family)
    if name == "mock_truth":
        return _judge_mocks(probe, table, family)
    if name == "local_shape":
        return _judge_shape(details, value, table, family)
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


def _validate_tolerances(table, needed) -> list[str]:
    """``needed``: the ids the witness's own checks read. Others are allowed, known here or not."""
    if not isinstance(table, dict) or not set(needed) <= set(table):
        return [f"tolerances must hold {sorted(needed)}"]
    errors = []
    for tid, row in table.items():
        known = TOLERANCES.get(tid, {"agreed": False})
        if not (
            isinstance(row, dict)
            and _finite(row.get("value"))
            and row["value"] >= 0
            and _text(row.get("unit"))
            and _text(row.get("reason"))
            and isinstance(row.get("agreed"), bool)
        ):
            errors.append(f"tolerances.{tid} must be {{value, unit, reason, agreed}}")
        elif row["agreed"]:
            scope, allowed = row.get("agreed_for"), known.get("agreed_for")
            if not (known["agreed"] and known["value"] == row["value"]):
                errors.append(f"tolerances.{tid} is not agreed at {row['value']:g} in TOLERANCES")
            elif not (
                scope == "all" or (isinstance(scope, list) and scope and all(map(_text, scope)))
            ):
                errors.append(f"tolerances.{tid}.agreed_for must be 'all' or a list of families")
            elif allowed != "all" and (scope == "all" or not set(scope) <= set(allowed)):
                errors.append(f"tolerances.{tid} is not agreed for {scope}, only for {allowed}")
            elif not (_text(row.get("agreed_on")) and _text(row.get("ruling"))):
                errors.append(f"tolerances.{tid} must say when it was agreed and in what words")
    return errors


def _same(a, b) -> bool:
    """Equal, with room for the last digits of a number computed on another machine."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if _finite(a) and _finite(b):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-300)
    return type(a) is type(b) and a == b


def _validate_measured(name, probe, table) -> list[str]:
    """The value, counts and derived details must follow from the recorded outcomes."""
    where, details = f"probes.{name}", probe["details"]
    found = measured(name, details, table)
    missing = sorted(set(found["derived"]) - set(details))
    if missing:
        return [f"{where}: details are incomplete, without {missing}"]
    errors = []
    if name == "smoothness":
        for i, (old, new) in enumerate(zip(details["slices"], found["derived"]["slices"])):
            if not _same(new, old):
                errors.append(f"{where} slice {i}: class disagrees with the slice rule")
    else:
        for key, value in found["derived"].items():
            if not _same(value, details[key]):
                errors.append(f"{where}.details.{key} disagrees with the recorded outcomes")
    for key in ("value", "uncertainty"):
        if not _same(found.get(key), probe.get(key)):
            errors.append(f"{where}.{key} disagrees with the recorded outcomes ({found.get(key)})")
    if found["counts"] != probe["counts"]:
        also = " (direction counts included)" if name == "smoothness" else ""
        errors.append(
            f"{where}.counts{also} disagree with the recorded outcomes ({found['counts']})"
        )
    return errors


def _validate_probe(name, probe, points, table, family) -> list[str]:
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
    if _finite(probe.get("uncertainty")) and probe["uncertainty"] < 0:
        errors.append(f"{where}.uncertainty must not be negative")
    for key in ("value", "uncertainty"):
        if key in probe and not _finite(probe[key]):
            if probe[key] is not None or not _text((probe.get("unknowns") or {}).get(key)):
                errors.append(f"{where}.{key} must be finite, or null with a reason in unknowns")
    if errors:
        return errors
    try:
        errors += _validate_measured(name, probe, table)
        if errors:
            return errors
        verdict = judge(name, probe, table, family)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError) as exc:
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
    try:
        return _validate(doc, cell)
    except Exception as exc:  # a type no rule expected: an error to report, not a crash
        return [f"malformed ({type(exc).__name__}: {exc})"]


def _validate(doc, cell) -> list[str]:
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
    likelihood = doc.get("likelihood")
    if not isinstance(likelihood, dict) or not all(
        _text(likelihood.get(k)) for k in ("dataset_type", "variant")
    ):
        errors.append("likelihood must be {dataset_type, variant}")
        likelihood = {}
    if cell is not None:
        said = {
            **likelihood,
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
        and param["n_parameters"] >= 1
    ):
        errors.append("parameterisation must be {id, description, n_parameters of at least 1}")
    probes = doc.get("probes")
    if not isinstance(probes, dict) or set(probes) != set(CHECKS):
        return errors + [f"probes must hold exactly {CHECKS}"]
    ran = [n for n, p in probes.items() if isinstance(p, dict) and p.get("status") not in NOT_RUN]
    table_errors = _validate_tolerances(doc.get("tolerances"), {t for n in ran for t in NEEDS[n]})
    if table_errors:
        return errors + table_errors
    if doc.get("backend") == "jax" and "prior_finite" in ran:
        details = probes["prior_finite"].get("details")
        if not isinstance(details, dict) or not isinstance(
            details.get("declined_but_finite"), list
        ):
            errors.append("probes.prior_finite: a JAX record must list declined_but_finite")
    ids = [p["id"] for p in points]
    for name in CHECKS:
        errors += _validate_probe(
            name, probes[name], ids, doc["tolerances"], likelihood.get("dataset_type")
        )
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
