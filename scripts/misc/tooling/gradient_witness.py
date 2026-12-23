"""The ``gradient.json`` witness convention and its validator (stdlib only).

A gradient witness records, for one mirrored cell, what a gradient evaluation of the
likelihood costs beside the forward evaluation and whether the gradient is correct
(likelihood lifecycle phase 6, autolens_profiling#505). It sits beside the cell's other
measurements::

    results/<dataset_type>/<variant>/<instrument>/<setup_id>/<host_class>[/<model_variant>]/gradient.json

It is written by ``scripts/misc/gradient/harness.py`` from a run that measured it;
``build_catalogue.py`` turns each witness into a ``profiling-summary@3`` record with
``measurement: gradient``. Run ``python scripts/misc/tooling/gradient_witness.py --check`` to
validate every ``results/**/gradient.json``.

The finite-difference rule is pre-registered (human ruling 2026-11-01) and lives here so the
harness and the validator share one copy: central differences in fp64 along
``FD_DIRECTIONS`` seeded random unit directions, at steps ``h`` and ``h/2`` combined by
Richardson extrapolation; the gradient passes when
``|FD - grad.v| / max(|grad.v|, FD_TINY) <= FD_TOLERANCE`` in every direction. A hazard is
flagged when value_and_grad costs more than ``HAZARD_GRAD_OVER_FORWARD`` times the forward
call, or the FD check fails.

Version 2 (human ruling 2026-11-01, autolens_profiling#509) adds the FD step sweep: along the same
seeded directions, the central difference at every step in ``SWEEP_STEPS`` (1e-1 down to 1e-8).
Each direction is classed (``sweep_class``) as ``agree`` (``SWEEP_RUN`` consecutive steps within
``FD_TOLERANCE`` of ``grad.v``), ``zero`` (the likelihood is flat: ``SWEEP_RUN`` consecutive
central differences exactly 0), ``mismatch`` (``SWEEP_RUN`` consecutive central differences
agree with each other within ``FD_TOLERANCE`` but not with ``grad.v``: a wrong gradient) or
``no_plateau`` (none: a likelihood not smooth, or too noisy, at any step). The sweep passes when
every direction agrees, and in a version-2 witness the sweep, not the h/h2 check, decides the FD
verdict (``fd_verdict``) the hazard and the day-zero stamp read; the h/h2 check is kept beside
it unchanged, for comparison with version 1.

Version 3 (autolens_profiling#579) keeps both checks and their rules, and adds what is needed to
say why a direction fails:

- both sides of every difference (``plus``, ``minus``) and the ``value`` at the point;
- ``ordinary_point``: the sweep repeated about 1% away from the first point, so that a special
  value such as a perfect circle no longer decides the result alone;
- ``continuity``: one-sided slopes, the noise floor and how nearby gradients approach this one;
- ``modes``: the forward-mode derivative beside the reverse-mode one;
- a ``cause`` for each direction that does not agree (:data:`CAUSES`). It is a reading of the
  stored numbers. It never changes a class or a verdict.

A version-3 witness passes only when both points pass. Every derived value is recomputed from the
stored numbers by :func:`validate`. The version-3 constants were chosen before the first run and
kept. How the noise floor, one-sided slopes, kinks and causes are worked out was corrected against
laptop pilots, random toy functions and a review before any record was stored. No human has ruled on
either.

A pass says the gradient matches the likelihood near two points. It never shows that a likelihood
is suitable for a gradient-based search.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SCHEMA = "gradient-witness"
VERSION = 3
#: Versions the validator accepts. Version 1 has no ``fd_sweep``: its h/h2 check decides. Version 2
#: has one point.
VERSIONS = (1, 2, 3)
#: Pre-registered FD rule (human ruling 2026-11-01, autolens_profiling#505).
FD_DIRECTIONS = 3
FD_STEP = 1e-3
FD_TOLERANCE = 1e-4
FD_TINY = 1e-8
FD_SEED = 20261101
#: Hazard: value_and_grad over forward, single call (epic phase 6 card: "~4x").
HAZARD_GRAD_OVER_FORWARD = 4.0
FD_STATUSES = ("pass", "fail", "not_assessed")
#: The FD step sweep (version 2; human ruling 2026-11-01, autolens_profiling#509).
SWEEP_STEPS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7, 1e-8)
SWEEP_RUN = 3
#: Direction classes, and the order a failed sweep names its mechanism in.
SWEEP_CLASSES = ("agree", "mismatch", "zero", "no_plateau")
SWEEP_MECHANISMS = {
    "mismatch": "the FD converges away from grad.v (wrong gradient)",
    "zero": "the likelihood is flat at small steps (piecewise constant)",
    "no_plateau": "no step agrees (likelihood not smooth or too noisy)",
}
#: Timing keys (seconds). The single-call value_and_grad median is the v3 headline.
TIMINGS = (
    "forward.single_call_s",
    "forward.first_call_s",
    "forward.vmap_per_call_s",
    "value_and_grad.single_call_s",
    "value_and_grad.first_call_s",
    "value_and_grad.vmap_per_call_s",
)
HEADLINE = "value_and_grad.single_call_s"
REQUIRED_TIMINGS = ("forward.single_call_s", HEADLINE)


def _finite(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def fd_relative_error(fd: float, analytic: float) -> float:
    """The FD rule's relative error of one direction."""
    return abs(fd - analytic) / max(abs(analytic), FD_TINY)


def richardson(d_h: float, d_half: float) -> float:
    """Richardson extrapolation of two central differences at steps h and h/2."""
    return (4.0 * d_half - d_h) / 3.0


def fd_status(directions: list[dict]) -> str:
    """``pass`` when every direction meets the tolerance, else ``fail``."""
    if len(directions) != FD_DIRECTIONS:
        return "fail"
    return "pass" if all(d["rel_error"] <= FD_TOLERANCE for d in directions) else "fail"


def _longest_run(flags) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def sweep_class(analytic: float, centrals: list[float]) -> str:
    """One direction's sweep class from its central differences (``SWEEP_STEPS`` order)."""
    if _longest_run(fd_relative_error(c, analytic) <= FD_TOLERANCE for c in centrals) >= SWEEP_RUN:
        return "agree"
    if _longest_run(c == 0.0 for c in centrals) >= SWEEP_RUN:
        return "zero"
    steady = (
        fd_relative_error(centrals[i], centrals[i - 1]) <= FD_TOLERANCE
        for i in range(1, len(centrals))
    )
    if _longest_run(steady) >= SWEEP_RUN - 1:
        return "mismatch"
    return "no_plateau"


def sweep_status(classes: list[str]) -> str:
    """``pass`` when every direction agrees, else ``fail``."""
    if len(classes) != FD_DIRECTIONS:
        return "fail"
    return "pass" if all(c == "agree" for c in classes) else "fail"


def fd_verdict(doc: dict) -> str:
    """The FD status that decides the hazard and the day-zero stamp: the h/h2 check's in a
    version-1 witness, the sweep's in a version-2 witness, and both points' sweeps in a version-3
    witness (either may fail it; it passes only when both do)."""
    sweep = doc.get("fd_sweep")
    if doc.get("version") == 3:
        statuses = (sweep["status"], ordinary_status(doc))
        return next((s for s in ("fail", "not_assessed") if s in statuses), "pass")
    return sweep["status"] if isinstance(sweep, dict) else doc["fd"]["status"]


def hazard(grad_over_forward: float | None, status: str, sweep_classes=None) -> dict:
    """The hazard block: flagged on grad/forward > the threshold or a failed FD check. With
    ``sweep_classes`` (version 2) the sweep decides the FD reason and names its mechanisms."""
    reasons = []
    if _finite(grad_over_forward) and grad_over_forward > HAZARD_GRAD_OVER_FORWARD:
        reasons.append(
            f"value_and_grad costs {grad_over_forward:.2f}x the forward call "
            f"(threshold {HAZARD_GRAD_OVER_FORWARD:g}x)"
        )
    if sweep_classes is not None:
        for mechanism in SWEEP_CLASSES[1:]:
            n = sum(c == mechanism for c in sweep_classes)
            if n:
                reasons.append(
                    f"FD step sweep {mechanism} in {n}/{len(sweep_classes)} direction(s): "
                    + SWEEP_MECHANISMS[mechanism]
                )
        if status == "fail" and not any(c != "agree" for c in sweep_classes):
            reasons.append("FD step sweep failed")
    elif status == "fail":
        reasons.append("finite-difference check failed")
    return {
        "flag": bool(reasons),
        "reasons": reasons,
        "threshold_grad_over_forward": HAZARD_GRAD_OVER_FORWARD,
    }


# ---- version 3: a second point, continuity and causes (autolens_profiling#579) --------------
#
# None of these constants is ruled by a human. Each was chosen from the argument beside it before
# the first run. They set only causes, continuity and the second point, never a direction's class.

EPS = sys.float_info.epsilon
#: Keys only a version-3 witness has.
V3_KEYS = ("ordinary_point", "continuity", "modes")
#: The ordinary point moves every parameter by a random sign times 0.5% to 1.5% of
#: ``max(|value|, 1)``: far enough to leave any special value (the MGE gradient is wrong only within
#: about 1e-6 of a circle), and a small change to most models. The likelihood may still be much
#: lower there: the cluster's falls from 29 to about -1300. The lower limit keeps every parameter
#: moving. A parameter that the random sign would carry to or past zero moves away from zero
#: instead, so a coefficient that must be positive stays positive. Scaling small values by their own
#: size would do that too, but would leave an ellipticity of 1e-8 where it was. An exact zero moves
#: either way.
ORDINARY_SEED = 20261223
ORDINARY_SCALE = 1e-2
ORDINARY_RANGE = (0.5, 1.5)
#: The rules as a witness records them.
FD_RULE = {
    "directions": FD_DIRECTIONS,
    "steps": [FD_STEP, FD_STEP / 2],
    "richardson": True,
    "tolerance": FD_TOLERANCE,
    "tiny": FD_TINY,
    "seed": FD_SEED,
}
SWEEP_RULE = {
    "directions": FD_DIRECTIONS,
    "steps": list(SWEEP_STEPS),
    "run": SWEEP_RUN,
    "tolerance": FD_TOLERANCE,
    "tiny": FD_TINY,
    "seed": FD_SEED,
}
ORDINARY_RULE = {
    "seed": ORDINARY_SEED,
    "scale": ORDINARY_SCALE,
    "range": list(ORDINARY_RANGE),
    "keeps_sign": True,
}
#: Distances of the neighbouring gradients, on both sides. The hundredfold ratio makes a smooth
#: gradient's change fall by 100 each time and a break's stay the same, from three gradients a side
#: (18 a point).
NEIGHBOUR_STEPS = (1e-2, 1e-4, 1e-6)
#: The noise floor is at least this many fp64 rounding units of the value. The weak-lensing slices
#: of ``property_witness.py`` show 12 to 18 units in a fourth difference, which magnifies the error
#: of one value about 8 times, so one value carries about 2; this doubles it.
ROUNDING_UNITS = 4.0
#: A change counts only above this many noise floors. The floor comes from three samples, one a
#: direction, and falls more than 10 times short of the noise in fewer than 1 run in 200.
NOISE_FACTOR = 10.0
#: Two numbers are the same, and a trend steady, within this fraction. It is also the most a
#: neighbouring gradient's change may keep of the last one's and count as falling: a smooth one
#: keeps 1/100 and a break keeps all, and this is the middle on a log scale.
STEADY = 0.1
#: A change that keeps at least this fraction as the step shrinks a hundredfold is not shrinking,
#: and an error that grows by more than its inverse is irregular. Smooth functions do neither: over
#: one step their error falls, or changes by less than a third where the step spans many wiggles.
PERSISTS = 0.5
#: Growths of the error needed to call a function irregular. A smooth function's error can grow once,
#: where it changes sign.
IRREGULAR_GROWTHS = 2
#: A steady error proves a wrong gradient only if it lasts down to this step. Above it, steps in a
#: rough likelihood can add up to the same steady error.
FINE_STEP = 1e-5
#: Fewer finite steps than this, counted from the finest, cannot support a cause.
MIN_STEPS = 2 * SWEEP_RUN
#: Forward and reverse mode must agree to this fraction of the gradient's length. Both are exact up
#: to rounding, which a linear solve can amplify to about 1e-8.
MODES_TOLERANCE = 1e-6

#: Why a direction does not agree.
CAUSES = {
    "wrong_gradient": "the likelihood has a steady slope here and the gradient is not it",
    "rough_function": "the likelihood itself jumps, kinks or is rough here, so differences cannot "
    "confirm the gradient",
    "high_curvature": "differences approach the gradient but rounding takes over first",
    "precision_limited": "the slope is too small to measure above the noise floor",
    "insufficient_evidence": "the numbers do not settle it",
}
CONTINUITY_STATUSES = ("passed", "failed", "inconclusive", "not_measured")
MODES_STATUSES = ("agree", "differ", "not_applicable", "not_measured")


def _all_finite(*values) -> bool:
    return all(_finite(v) for v in values)


def _scatter(nodes, values, weights) -> float:
    """The noise in ``values``, of which value ``i`` counts ``weights[i]`` times: what is left of
    their divided difference over ``nodes``, which removes any polynomial of lower degree."""
    total = size = 0.0
    for i, x in enumerate(nodes):
        factor = weights[i]
        for j, other in enumerate(nodes):
            if j != i:
                factor /= x - other
        total += factor * values[i]
        size += factor * factor
    # The mean, or half the difference, of two values scatters sqrt(2) times less than one value.
    return math.sqrt(2.0 / size) * abs(total)


def _noise_floor(value: float, directions: list[dict]) -> float:
    """The scatter of one value: the largest found along the directions, or rounding if larger.

    Each direction gives three samples from its finest steps, and the smallest counts, because each
    can mistake a real feature for noise. The first two use the mean of the two sides (a second
    difference): how far it moves between the two finest steps, which only a kink or curvature at
    the point can inflate, and what remains when those are removed over four steps, which a jump
    near by can inflate. The third is half the difference of the sides with the slope removed,
    which a jump at the point can inflate."""
    found = [ROUNDING_UNITS * EPS * abs(value)]
    for d in directions:
        rows = d["steps"][-4:]
        if not all(_all_finite(r["plus"], r["minus"]) for r in rows):
            continue
        h = [r["step"] for r in rows]
        means = [((r["plus"] - value) + (r["minus"] - value)) / 2 for r in rows]
        halves = [(r["plus"] - r["minus"]) / 2 for r in rows[1:]]
        found.append(
            min(
                abs(means[-2] - means[-1]),
                _scatter(h, means, [1.0] * 4),
                _scatter([x * x for x in h[1:]], halves, [1 / x for x in h[1:]]),
            )
        )
    return max(found)


def _persists(sizes: list[float], floor: float) -> bool:
    """Whether a change is above the noise and does not shrink over the three finest steps."""
    return sizes[-1] > NOISE_FACTOR * floor and sizes[-1] >= PERSISTS * sizes[-3]


def _side_slope(values: list, sign: float, floor: float) -> tuple[float | None, float | None]:
    """The slope on one side of the point and its error, without using the value at the point.

    Each pair of neighbouring steps gives a slope. Its error is the noise, plus how much it moved
    since the last coarser pair. The finest pair whose noise is within ``FD_TOLERANCE`` is used,
    because a one-sided slope is a limit; when none is, the pair with the smallest error."""
    fine = best = (None, None)
    last = None
    for k in range(len(values) - 1):
        if not _all_finite(values[k], values[k + 1]):
            last = None
            continue
        width = SWEEP_STEPS[k] - SWEEP_STEPS[k + 1]
        slope = sign * (values[k] - values[k + 1]) / width
        noise = 2 * NOISE_FACTOR * floor / width
        if last is not None:
            error = abs(slope - last) + noise
            if best[1] is None or error < best[1]:
                best = (slope, error)
            if noise <= FD_TOLERANCE * max(abs(slope), FD_TINY):
                fine = (slope, error)
        last = slope
    return best if fine[0] is None else fine


def _settled(slope: float | None, error: float | None) -> bool:
    """Whether a one-sided slope is known well enough to quote."""
    return _all_finite(slope, error) and error <= STEADY * max(abs(slope), FD_TINY)


def _settles(changes: list, norm: float) -> bool | None:
    """Whether the gradients on one side approach the gradient at the point (None: unclear)."""
    if not _all_finite(*changes[-2:]):
        return None
    before, after = changes[-2:]
    if after <= FD_TOLERANCE * norm or after <= STEADY * before:
        return True
    return False if after >= PERSISTS * before else None


def _both(a: bool | None, b: bool | None) -> bool | None:
    if a is False or b is False:
        return False
    return True if a and b else None


def _continuity_direction(value: float, raw: dict, floor: float, norm: float) -> dict:
    """What the stored sides and neighbouring gradients say about one direction."""
    steps, near = raw["steps"], raw["neighbours"]
    jump = offset = None
    if all(_all_finite(r["plus"], r["minus"]) for r in steps[-3:]):
        jump = _persists([abs(r["plus"] - r["minus"]) / 2 for r in steps[-3:]], floor)
        offset = _persists([abs((r["plus"] + r["minus"]) / 2 - value) for r in steps[-3:]], floor)
    forward, forward_error = _side_slope([r["plus"] for r in steps], 1.0, floor)
    backward, backward_error = _side_slope([r["minus"] for r in steps], -1.0, floor)
    kink = None
    if forward is not None and backward is not None:
        gap, error = abs(forward - backward), forward_error + backward_error
        size = max(abs(forward), abs(backward))
        # In a rough likelihood neither slope settles, and a gap between them means nothing.
        if max(forward_error, backward_error) <= max(STEADY * size, FD_TINY):
            kink = gap > error and gap > FD_TOLERANCE * max(size, FD_TINY)
    settles = _both(
        _settles([r["plus_change"] for r in near], norm),
        _settles([r["minus_change"] for r in near], norm),
    )
    known = _settled(forward, forward_error) and _settled(backward, backward_error)
    if jump or offset or kink or settles is False:
        agree = False
    else:
        smooth = known and (jump, offset, kink, settles) == (False, False, False, True)
        agree = True if smooth else None
    return {
        "neighbours": near,
        "forward_slope": forward,
        "forward_error": forward_error,
        "backward_slope": backward,
        "backward_error": backward_error,
        "jump": jump,
        "centre_offset": offset,
        "kink": kink,
        "settles": settles,
        "agree": agree,
    }


def _explained_by_the_sides(analytic: float, found: dict) -> bool:
    """Whether a break at the point explains the gradient there: it lies between the slopes of the
    two sides, and each side's slope is the gradient found just inside that side."""
    near = found["neighbours"][-1]
    low, high = math.inf, -math.inf
    for side, name in (("plus", "forward"), ("minus", "backward")):
        slope, error, gradient = found[f"{name}_slope"], found[f"{name}_error"], near[side]
        if not _all_finite(slope, error, gradient):
            return False
        if abs(slope - gradient) > error + STEADY * max(abs(slope), abs(gradient)):
            return False
        low, high = min(low, slope - error), max(high, slope + error)
    return low <= analytic <= high


def _a_side_excludes(analytic: float, found: dict) -> bool:
    """Whether a side has a clear slope that is not the gradient. A jump on the other side, or
    scatter, does not explain that."""
    for side in ("forward", "backward"):
        slope, error = found[f"{side}_slope"], found[f"{side}_error"]
        margin = FD_TOLERANCE * max(abs(analytic), FD_TINY)
        if _settled(slope, error) and abs(analytic - slope) > error + margin:
            return True
    return False


def _steady_error(errors, bounds, steps) -> tuple[int | None, int]:
    """The finest step where the error stands clear of the noise, and for how many steps, counting
    towards coarser ones, it stays the same. ``(None, 0)`` when a finer step contradicts it."""
    clear = [k for k, e in enumerate(errors) if bounds[k] <= STEADY * abs(e)]
    if not clear:
        return None, 0
    j = clear[-1]
    same = STEADY * abs(errors[j])
    if any(abs(errors[k] - errors[j]) > same + bounds[k] for k in range(j + 1, len(steps))):
        return None, 0
    run = 0
    while run <= j and abs(errors[j - run] - errors[j]) <= same:
        run += 1
    return j, run


def _cause(raw: dict, label: str, found: dict, floor: float) -> tuple[str | None, list[str]]:
    """The cause of one direction's class, and the signals it rests on."""
    if label == "agree":
        return None, []
    unsure = "insufficient_evidence"
    rows = []
    for r in reversed(raw["steps"]):
        if not _all_finite(r["plus"], r["minus"]):
            break
        rows.insert(0, r)
    if len(rows) < MIN_STEPS:
        return unsure, ["non_finite_values"]
    breaks = [name for name in ("jump", "kink") if found[name]]
    offset = ["centre_offset"] if found["centre_offset"] else []
    if breaks and _explained_by_the_sides(raw["analytic"], found):
        return "rough_function", [*breaks, *offset]

    analytic, steps = raw["analytic"], [r["step"] for r in rows]
    centrals = [_central(r) for r in rows]
    errors = [c - analytic for c in centrals]
    bounds = [NOISE_FACTOR * floor / h for h in steps]
    real = [abs(e) > b for e, b in zip(errors, bounds)]
    flat = [c == 0.0 for c in centrals]
    if (
        label == "zero"
        and all(flat[-SWEEP_RUN:])
        and sum(f and r for f, r in zip(flat, real)) >= SWEEP_RUN
    ):
        if any(abs(c) > b for c, b in zip(centrals, bounds)):
            return "rough_function", ["flat_between_steps"]
        # Flat steps wider than the sweep, or a gradient that should be zero: it cannot tell.
        return unsure, ["flat_at_every_step"]

    j, run = _steady_error(errors, bounds, steps)
    if run >= SWEEP_RUN:
        if steps[j] > FINE_STEP:
            return unsure, [*breaks, "steady_error_at_coarse_steps_only"]
        near = found["neighbours"][-1]
        signals = [*breaks, "steady_error", *offset]
        if _all_finite(near["plus"], near["minus"]):
            for target, name in (
                (centrals[j], "neighbours_match_the_differences"),
                (analytic, "neighbours_match_the_gradient"),
            ):
                if all(abs(near[s] - target) <= STEADY * abs(errors[j]) for s in ("plus", "minus")):
                    signals.append(name)
        # A wiggle finer than the steps averages out of the differences but not of the gradient,
        # which looks the same as a wrong gradient. Then a finer step may agree, or the gradients
        # near by do not settle. Only gradients that clearly settle, or that are the differences'
        # slope, are evidence of a wrong one.
        if any(abs(e) <= STEADY * abs(errors[j]) for e in errors[j + 1 :]):
            return unsure, [*signals, "a_finer_step_agrees"]
        if found["settles"] is not True and "neighbours_match_the_differences" not in signals:
            return unsure, [*signals, "neighbours_do_not_settle"]
        return "wrong_gradient", signals
    if breaks:
        return unsure, [*breaks, "gradient_not_between_the_sides"]

    growths = sum(
        real[k] and real[k + 1] and abs(errors[k + 1]) * PERSISTS >= abs(errors[k])
        for k in range(len(steps) - 1)
    )
    if growths >= IRREGULAR_GROWTHS:
        if _a_side_excludes(analytic, found):
            return unsure, ["irregular_error", "a_side_differs_from_the_gradient"]
        return "rough_function", ["irregular_error"]

    n = sum(real)
    last = [abs(e) for e in errors[max(0, n - SWEEP_RUN) : n]]
    widths = steps[max(0, n - SWEEP_RUN) : n]
    falling = all(real[:n]) and all(
        last[k + 1] * widths[k] <= last[k] * widths[k + 1] for k in range(len(last) - 1)
    )
    if not falling:
        return unsure, ["error_neither_steady_nor_falling"]
    if found["settles"] is False:
        return unsure, ["error_falls", "neighbours_do_not_settle"]
    testable = sum(b <= FD_TOLERANCE * max(abs(analytic), FD_TINY) for b in bounds)
    if testable < SWEEP_RUN:
        return "precision_limited", ["noise_above_the_tolerance"]
    return "high_curvature", ["error_falls"]


def _central(row: dict) -> float | None:
    if not _all_finite(row["plus"], row["minus"]):
        return None
    return (row["plus"] - row["minus"]) / (2 * row["step"])


def derive_point(value: float, norm: float, raw: list[dict]) -> tuple[dict, dict]:
    """The ``fd_sweep`` and ``continuity`` blocks of one point (version 3) from its measurements.

    ``value`` is f at the point and ``norm`` its gradient's length. Each entry of ``raw`` is one
    direction: ``analytic`` (``grad . v``), ``steps`` (``step``, ``plus``, ``minus`` over
    ``SWEEP_STEPS``) and ``neighbours`` (over ``NEIGHBOUR_STEPS``: the slope along ``v`` on each
    side, and the length of the gradient's change from the point). A number that was not finite is
    None. The class is version 2's, with a missing difference agreeing with nothing."""
    floor = _noise_floor(value, raw)
    sweep, continuity = [], []
    for d in raw:
        steps = [{**r, "central": _central(r)} for r in d["steps"]]
        label = sweep_class(
            d["analytic"], [math.nan if r["central"] is None else r["central"] for r in steps]
        )
        found = _continuity_direction(value, d, floor, norm)
        cause, signals = _cause(d, label, found, floor)
        sweep.append(
            {
                "analytic": d["analytic"],
                "steps": steps,
                "class": label,
                "cause": cause,
                "signals": signals,
            }
        )
        continuity.append(found)
    agrees = [c["agree"] for c in continuity]
    n = len(agrees)
    if all(agrees):
        status, reason = "passed", None
    elif False in agrees:
        status = "failed"
        reason = (
            f"The likelihood or its gradient changes suddenly in {agrees.count(False)} of {n} "
            "directions"
        )
    else:
        status = "inconclusive"
        reason = f"Not clear above the noise in {agrees.count(None)} of {n} directions"
    return (
        {
            "status": sweep_status([d["class"] for d in sweep]),
            "value": value,
            "directions": sweep,
        },
        {
            "status": status,
            "reason": reason,
            "smallest_spacing": SWEEP_STEPS[-1],
            "noise_floor": floor,
            "directions": continuity,
        },
    )


def modes_status(directions: list[dict], norm: float) -> str:
    """Whether forward and reverse mode give the same slope in every direction."""
    limit = MODES_TOLERANCE * max(norm, FD_TINY)
    same = all(
        _finite(d["forward"]) and abs(d["forward"] - d["reverse"]) <= limit for d in directions
    )
    return "agree" if same else "differ"


def ordinary_status(doc: dict) -> str:
    """The sweep status of a version-3 witness's second point."""
    ordinary = doc["ordinary_point"]
    return "not_assessed" if ordinary["status"] != "assessed" else ordinary["fd_sweep"]["status"]


def _points(doc: dict) -> list[tuple[str, dict]]:
    """``(name, block)`` of the two points; the first point's block is the witness itself."""
    return [
        (f"first point ({doc.get('point')})", doc),
        ("ordinary point (about 1% away)", doc["ordinary_point"]),
    ]


def _causes(sweep: dict) -> str:
    found = [d["cause"] for d in sweep["directions"] if d["cause"]]
    return "; ".join(
        f"{cause} in {found.count(cause)}/{len(sweep['directions'])}: {text}"
        for cause, text in CAUSES.items()
        if cause in found
    )


def point_notes(doc: dict) -> list[str]:
    """One line for each point of a version-3 witness: its verdict, classes and causes."""
    lines = []
    for name, block in _points(doc):
        sweep = block.get("fd_sweep") or {"status": "not_assessed", "reason": block.get("reason")}
        if not sweep.get("directions"):
            lines.append(f"{name}: {sweep['status']}, {sweep['reason']}")
            continue
        text = f"{name}: {sweep['status']} ({', '.join(d['class'] for d in sweep['directions'])})"
        causes = _causes(sweep)
        lines.append(
            text
            + (f"; likely cause: {causes}" if causes else "")
            + f"; continuity {block['continuity']['status']}"
            + f"; forward and reverse mode {block['modes']['status']}"
        )
    return lines


def not_assessed_reason(doc: dict) -> str:
    """Why a witness's verdict is not_assessed, naming the point in a version-3 witness."""
    sweep = doc.get("fd_sweep") or doc["fd"]
    if doc["version"] != 3 or sweep["status"] == "not_assessed":
        return sweep["reason"]
    return f"ordinary point (about 1% away): {doc['ordinary_point']['reason']}"


def exported_notes(doc: dict) -> list[str]:
    """What the catalogue says about a version-3 witness that Pulse's ``points`` cannot hold."""
    modes = "; ".join(
        f"{name}: {(block.get('modes') or {'status': 'not_measured'})['status']}"
        for name, block in _points(doc)
    )
    return [
        f"gradient_modes: forward against reverse mode, {modes}",
        "gradient_scope: a pass covers the gradient near two points. It does not show that the "
        "likelihood is suitable for a gradient-based search",
    ]


#: Where a cell's first point is, for a reader; any other label is shown as the cell wrote it.
FIRST_POINTS = {
    "prior_medians": "Every parameter at its prior median",
    "iid draw 0 of the seeded sequence": "The first random draw from the prior",
    "simulator truth (truth_vector)": "The model that made the simulated data",
}
ORDINARY_POINT = "Every parameter moved by 0.5% to 1.5% of its size, or of 1 if it is smaller"


def exported_points(doc: dict) -> list[dict]:
    """Both points of a version-3 witness in Pulse's ``points`` shape, the first point first.

    ``finite`` is null at an ordinary point that was not assessed: a likelihood that is not finite
    there says nothing about its gradient, and Pulse reads ``false`` as a failure."""
    label = str(doc.get("point") or "not recorded")
    out = []
    for ident, description, block in (
        ("first", FIRST_POINTS.get(label, f"The cell's test point: {label}"), doc),
        ("ordinary", ORDINARY_POINT, doc["ordinary_point"]),
    ):
        # An ordinary point that was not assessed carries its status and reason itself.
        sweep = block.get("fd_sweep") or {"status": "not_assessed", "reason": block.get("reason")}
        directions = sweep.get("directions") or []
        assessed = block is doc or sweep["status"] != "not_assessed"
        out.append(
            {
                "id": ident,
                "description": description,
                "status": sweep["status"],
                **({"reason": sweep["reason"]} if sweep.get("reason") else {}),
                "finite": block["gradient"]["finite"] if assessed else None,
                "sweep_classes": [d["class"] for d in directions] or None,
                "causes": [d["cause"] for d in directions] or None,
                **(
                    {"continuity": exported_continuity(block["continuity"])}
                    if block.get("continuity")
                    else {}
                ),
            }
        )
    return out


def exported_continuity(block: dict) -> dict:
    """A point's ``continuity`` block in the shape Pulse accepts. A one-sided slope that never
    settled is null with a reason: Pulse has no field for its error."""
    out = {"status": block["status"]}
    if block.get("reason"):
        out["reason"] = block["reason"]
    if block["status"] == "not_measured":
        return out
    directions = []
    for d in block["directions"]:
        row, missing = {}, {}
        for side in ("forward", "backward"):
            key, slope = f"{side}_slope", d[f"{side}_slope"]
            row[key] = slope if _settled(slope, d[f"{side}_error"]) else None
            if slope is None:
                missing[key] = "Too few finite values on this side"
            elif row[key] is None:
                missing[key] = "The slope on this side does not settle as the step shrinks"
        row["agree"] = d["agree"]
        if d["agree"] is None:
            missing["agree"] = "Not clear above the noise"
        directions.append({**row, "unknowns": missing} if missing else row)
    return {
        **out,
        "smallest_spacing": block["smallest_spacing"],
        "noise_floor": block["noise_floor"],
        "directions": directions,
    }


def _hazard_v3(ratio, doc: dict) -> dict:
    """The hazard of a version-3 witness: every failure names its point, and whether the other
    point failed too."""
    block = hazard(ratio, "pass")
    statuses = [doc["fd_sweep"]["status"], ordinary_status(doc)]
    for i, (name, point) in enumerate(_points(doc)):
        if statuses[i] != "fail":
            continue
        sweep = point["fd_sweep"]
        if not sweep["directions"]:
            block["reasons"].append(f"{name}: FD step sweep failed: {sweep['reason']}")
        else:
            classes = [d["class"] for d in sweep["directions"]]
            block["reasons"] += [f"{name}: {r}" for r in hazard(None, "fail", classes)["reasons"]]
            block["reasons"].append(f"{name}: likely cause: {_causes(sweep)}")
        if statuses[1 - i] == "pass":
            block["reasons"].append(f"only the {name} fails; the other point passes")
    block["flag"] = bool(block["reasons"])
    return block


def witness_hazard(doc: dict) -> dict:
    """The hazard block of a witness, by its version's rule."""
    ratio, sweep = doc["grad_over_forward"], doc.get("fd_sweep")
    if doc["version"] == 3:
        return _hazard_v3(ratio, doc)
    if sweep is None:
        return hazard(ratio, doc["fd"]["status"])
    return hazard(ratio, sweep["status"], [d["class"] for d in sweep.get("directions", [])])


def validate(doc) -> list[str]:
    """Errors in one gradient witness (empty when it is valid). Never raises."""
    try:
        return _validate(doc)
    except Exception as exc:  # a type no rule expected: an error to report, not a crash
        return [f"malformed ({type(exc).__name__}: {exc})"]


def _validate(doc) -> list[str]:
    if not isinstance(doc, dict):
        return ["not an object"]
    errors = []
    if doc.get("schema") != SCHEMA or doc.get("version") not in VERSIONS:
        errors.append(f"schema/version must be {SCHEMA}@{'/'.join(map(str, VERSIONS))}")
    for key in ("autolens_version", "measured_at", "setup_id", "point"):
        if not _text(doc.get(key)):
            errors.append(f"{key} is required")
    timings = doc.get("timings")
    if not isinstance(timings, dict):
        errors.append("timings must be an object")
        timings = {}
    for key in REQUIRED_TIMINGS:
        if not (_finite(timings.get(key)) and timings[key] > 0):
            errors.append(f"timings.{key} must be a positive number")
    for key, value in timings.items():
        if key not in TIMINGS:
            errors.append(f"timings.{key} is not a gradient timing")
        elif value is not None and not (_finite(value) and value > 0):
            errors.append(f"timings.{key} must be positive or null")
    if not (_finite(doc.get("log_likelihood"))):
        errors.append("log_likelihood must be a finite number")
    gradient = doc.get("gradient")
    if not isinstance(gradient, dict) or not isinstance(gradient.get("finite"), bool):
        errors.append("gradient.finite must be a boolean")
    fd = doc.get("fd")
    if not isinstance(fd, dict) or fd.get("status") not in FD_STATUSES:
        errors.append(f"fd.status must be one of {FD_STATUSES}")
        return errors
    if fd["status"] == "not_assessed":
        if not _text(fd.get("reason")):
            errors.append("fd.reason is required when fd.status is not_assessed")
    else:
        directions = fd.get("directions")
        if not isinstance(directions, list) or not all(
            isinstance(d, dict) and all(_finite(d.get(k)) for k in ("analytic", "fd", "rel_error"))
            for d in directions
        ):
            errors.append("fd.directions must list {analytic, fd, rel_error} numbers")
        else:
            for d in directions:
                if abs(d["rel_error"] - fd_relative_error(d["fd"], d["analytic"])) > 1e-12 * max(
                    1.0, d["rel_error"]
                ):
                    errors.append("fd.directions rel_error disagrees with fd and analytic")
                    break
            if fd_status(directions) != fd["status"]:
                errors.append(f"fd.status {fd['status']} disagrees with the pre-registered rule")
        if gradient and gradient.get("finite") is False and fd["status"] == "pass":
            errors.append("a non-finite gradient cannot pass the FD check")
    if doc.get("version") == 3:
        return errors + _ratio_errors(doc, timings) + _validate_v3(doc)
    if any(key in doc for key in V3_KEYS):
        errors.append(f"{', '.join(V3_KEYS)} belong to a version-3 witness")
    sweep_classes = None
    if doc.get("version") == 2:
        sweep_errors, sweep_classes = _validate_sweep(doc.get("fd_sweep"), gradient)
        errors.extend(sweep_errors)
    elif "fd_sweep" in doc:
        errors.append("fd_sweep belongs to a version-2 witness")
    errors.extend(_ratio_errors(doc, timings))
    ratio = doc.get("grad_over_forward")
    status = doc["fd_sweep"]["status"] if sweep_classes is not None else fd["status"]
    if doc.get("hazard") != hazard(ratio, status, sweep_classes):
        errors.append("hazard disagrees with the pre-registered rule")
    return errors


def _ratio_errors(doc, timings) -> list[str]:
    ratio = doc.get("grad_over_forward")
    expected_ratio = (
        timings[HEADLINE] / timings["forward.single_call_s"]
        if all(_finite(timings.get(k)) for k in REQUIRED_TIMINGS)
        else None
    )
    if expected_ratio is not None and not (
        _finite(ratio) and abs(ratio - expected_ratio) <= 1e-9 * expected_ratio
    ):
        return ["grad_over_forward must equal the single-call value_and_grad / forward"]
    return []


def _nullable(row: dict, *keys) -> bool:
    return all(k in row and (row[k] is None or _finite(row[k])) for k in keys)


def _raw_directions(sweep: dict, continuity: dict) -> list[dict] | None:
    """The measurements of a point's stored blocks, or None when they are malformed."""
    try:
        pairs = list(zip(sweep["directions"], continuity["directions"], strict=True))
        raw = [
            {
                "analytic": s["analytic"],
                "steps": [{k: r[k] for k in ("step", "plus", "minus")} for r in s["steps"]],
                "neighbours": c["neighbours"],
            }
            for s, c in pairs
        ]
        ok = len(raw) == FD_DIRECTIONS and all(
            _finite(d["analytic"])
            and [r["step"] for r in d["steps"]] == list(SWEEP_STEPS)
            and all(_nullable(r, "plus", "minus") for r in d["steps"])
            and [r["step"] for r in d["neighbours"]] == list(NEIGHBOUR_STEPS)
            and all(
                _nullable(r, "plus", "minus", "plus_change", "minus_change")
                for r in d["neighbours"]
            )
            for d in raw
        )
    except (KeyError, TypeError, ValueError):
        return None
    return raw if ok else None


def _validate_point(point: dict, name: str) -> list[str]:
    """Errors in one assessed point of a version-3 witness: every derived value is recomputed."""
    sweep, continuity, modes = (point.get(k) for k in ("fd_sweep", "continuity", "modes"))
    gradient = point.get("gradient")
    if not all(isinstance(b, dict) for b in (sweep, continuity, modes, gradient)):
        return [f"{name}: gradient, fd_sweep, continuity and modes are required"]
    if sweep.get("status") not in FD_STATUSES:
        return [f"{name}: fd_sweep.status must be one of {FD_STATUSES}"]
    if not sweep.get("directions"):
        # Nothing to difference: the gradient is not finite (fail), or not fp64 (not_assessed).
        errors = [
            f"{name}: {key}.reason is required when nothing was measured"
            for key, block in (("fd_sweep", sweep), ("continuity", continuity), ("modes", modes))
            if not _text(block.get("reason"))
        ]
        if sweep["status"] == "pass" or (gradient.get("finite") is False) != (
            sweep["status"] == "fail"
        ):
            errors.append(f"{name}: fd_sweep.status disagrees with the gradient")
        if continuity.get("status") != "not_measured" or modes.get("status") != "not_measured":
            errors.append(f"{name}: continuity and modes were not measured")
        return errors
    raw = _raw_directions(sweep, continuity)
    norm = gradient.get("l2_norm")
    if raw is None or not _finite(sweep.get("value")):
        return [f"{name}: fd_sweep or continuity lacks its measurements"]
    if gradient.get("finite") is not True or not _finite(norm) or norm < 0:
        return [f"{name}: a measured sweep needs a finite gradient and its l2_norm"]
    errors = []
    if point.get("log_likelihood") != sweep["value"]:
        errors.append(f"{name}: fd_sweep.value is not log_likelihood")
    slack = 1 + 1e-9
    for d in raw:
        if abs(d["analytic"]) > norm * slack:
            errors.append(f"{name}: a slope along a unit direction exceeds the gradient's length")
        for r in d["neighbours"]:
            for side in ("plus", "minus"):
                slope, change = r[side], r[f"{side}_change"]
                if (slope is None) != (change is None):
                    errors.append(f"{name}: a neighbour has a slope or a change, not both")
                elif slope is not None and abs(slope - d["analytic"]) > slack * change + 1e-12 * (
                    norm + abs(slope)
                ):
                    errors.append(f"{name}: a neighbour's slope moved by more than its gradient")
    derived = derive_point(sweep["value"], float(norm), raw)
    if [d.get("class") for d in sweep["directions"]] != [
        d["class"] for d in derived[0]["directions"]
    ]:
        errors.append(f"{name}: fd_sweep direction classes disagree with the sweep rule")
    for key, expected in zip(("fd_sweep", "continuity"), derived, strict=True):
        for field, value in expected.items():
            if point[key].get(field) != value:
                errors.append(f"{name}: {key}.{field} disagrees with the stored measurements")
    return errors + _validate_modes(modes, sweep, norm, name)


def _validate_modes(modes, sweep, norm, name) -> list[str]:
    if modes.get("status") not in MODES_STATUSES:
        return [f"{name}: modes.status must be one of {MODES_STATUSES}"]
    if modes["status"] in ("not_applicable", "not_measured"):
        missing = not _text(modes.get("reason"))
        return [f"{name}: modes.reason is required"] if missing else []
    rows = modes.get("directions")
    if (
        not isinstance(rows, list)
        or not all(isinstance(r, dict) and _nullable(r, "forward", "reverse") for r in rows)
        or [r["reverse"] for r in rows] != [d["analytic"] for d in sweep["directions"]]
    ):
        return [f"{name}: modes.directions must give forward beside each direction's slope"]
    if modes["status"] != modes_status(rows, norm):
        return [f"{name}: modes.status disagrees with its directions"]
    return []


def _validate_v3(doc) -> list[str]:
    """Errors in what a version-3 witness adds."""
    errors = _validate_point(doc, "first point")
    n, fd, sweep = doc.get("n_parameters"), doc["fd"], doc.get("fd_sweep")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        errors.append("n_parameters must be a positive integer")
    if fd["status"] != "not_assessed":
        largest = max((d["rel_error"] for d in fd["directions"]), default=None)
        if fd.get("max_rel_error") != largest:
            errors.append("fd.max_rel_error is not the largest rel_error")
        if fd.get("rule") != FD_RULE:
            errors.append("fd.rule is not the pre-registered rule")
        if isinstance(sweep, dict) and sweep.get("rule") != SWEEP_RULE:
            errors.append("fd_sweep.rule is not the pre-registered rule")
    ordinary = doc.get("ordinary_point")
    if not isinstance(ordinary, dict) or ordinary.get("status") not in ("assessed", "not_assessed"):
        return [*errors, "ordinary_point.status must be assessed or not_assessed"]
    if ordinary["status"] == "not_assessed":
        if not _text(ordinary.get("reason")):
            errors.append("ordinary_point.reason is required when it is not assessed")
        if any(k in ordinary for k in ("fd_sweep", "continuity", "modes")):
            errors.append("a not_assessed ordinary point carries no checks")
    else:
        errors += _validate_point(ordinary, "ordinary point")
        if ordinary.get("rule") != ORDINARY_RULE:
            errors.append("ordinary_point.rule is not the pre-registered rule")
        offset = ordinary.get("offset")
        low, high = (ORDINARY_SCALE * r for r in ORDINARY_RANGE)
        if not (
            isinstance(offset, dict)
            and _all_finite(offset.get("smallest"), offset.get("largest"))
            and low * (1 - 1e-6) <= offset["smallest"] <= offset["largest"] <= high * (1 + 1e-6)
        ):
            errors.append("ordinary_point.offset is off the pre-registered rule")
        sweep = ordinary.get("fd_sweep")
        if isinstance(sweep, dict) and sweep.get("status") == "not_assessed":
            errors.append("an assessed ordinary point has a step sweep verdict")
    if not errors and "grad_over_forward" in doc and doc.get("hazard") != witness_hazard(doc):
        errors.append("hazard disagrees with the pre-registered rule")
    return errors


def _validate_sweep(sweep, gradient) -> tuple[list[str], list[str] | None]:
    """Errors in a version-2 ``fd_sweep`` block, and its direction classes when it is sound."""
    if not isinstance(sweep, dict) or sweep.get("status") not in FD_STATUSES:
        return [f"fd_sweep.status must be one of {FD_STATUSES}"], None
    if sweep["status"] == "not_assessed":
        if not _text(sweep.get("reason")):
            return ["fd_sweep.reason is required when fd_sweep.status is not_assessed"], None
        return [], []
    directions = sweep.get("directions")
    if not isinstance(directions, list) or not all(
        isinstance(d, dict)
        and _finite(d.get("analytic"))
        and isinstance(d.get("steps"), list)
        and [r.get("step") for r in d["steps"] if isinstance(r, dict)] == list(SWEEP_STEPS)
        and all(_finite(r.get("central")) for r in d["steps"])
        for d in directions
    ):
        return [
            "fd_sweep.directions must list {analytic, steps: [{step, central}]} over SWEEP_STEPS"
        ], None
    errors = []
    classes = [sweep_class(d["analytic"], [r["central"] for r in d["steps"]]) for d in directions]
    if [d.get("class") for d in directions] != classes:
        errors.append("fd_sweep direction classes disagree with the sweep rule")
    if sweep_status(classes) != sweep["status"]:
        errors.append(f"fd_sweep.status {sweep['status']} disagrees with the sweep rule")
    if gradient and gradient.get("finite") is False and sweep["status"] == "pass":
        errors.append("a non-finite gradient cannot pass the FD step sweep")
    return errors, classes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    paths = sorted((args.root / "results").rglob("gradient.json"))
    bad = 0
    for path in paths:
        try:
            errors = validate(json.loads(path.read_text()))
        except ValueError as exc:
            errors = [f"unreadable ({exc})"]
        for error in errors:
            print(f"{path.relative_to(args.root)}: {error}")
        bad += bool(errors)
    print(f"gradient: {len(paths) - bad} witness(es) valid" + (f", {bad} invalid" if bad else ""))
    return 1 if (args.check and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
