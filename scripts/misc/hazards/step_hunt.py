"""Find steps in a likelihood along one parameter at a time, and measure them in log likelihood.

The ``smoothness`` check compares an irregularity with the range of its slice, so in a slice that spans
1000 in log likelihood it cannot see a step of 1. This hunt looks for steps of a fixed size instead.
Each parameter is walked over a window of its prior width. The intervals that differ most from their
neighbours are divided again and again: a smooth change shrinks with the interval, a step does not.

Run it with a runtime script's ``--properties --step-hunt``.
"""

from __future__ import annotations

import numpy as np

#: Half the walk, in prior widths, and its number of models (whole batches of 32).
REACH, POINTS = 1.0, 320
#: How many intervals of one walk are followed, and how many parts each is divided into per level.
FOLLOW, PARTS = 3, 31
#: The interval is divided until it is this fraction of a prior width.
FINEST = 1.0e-8
#: A step: an unusual change of at least this much in log likelihood ...
STEP = 1.0e-2
#: ... inside an interval no wider than this fraction of a prior width.
SHARP = 1.0e-5


def excess(values) -> np.ndarray:
    """How far each interval's change is from that of its neighbours (the median of five).

    The first and last intervals are compared with their neighbours reflected. Repeating them instead
    would make each its own median, and a step there would go unseen.
    """
    change = np.diff(values)
    padded = np.pad(change, 2, mode="reflect")
    local = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)
    return np.abs(change - local)


def excess_on_a_curve(values) -> np.ndarray:
    """``excess`` for the coarse walk: each change against the mean of the two beside it.

    The curve of the likelihood cancels, which matters where intervals are wide. The first and last
    interval have no such pair and count as 0.
    """
    change = np.diff(values)
    unusual = np.zeros(len(change))
    unusual[1:-1] = np.abs(change[1:-1] - (change[:-2] + change[2:]) / 2)
    return unusual


def follow(f, low: float, high: float) -> dict:
    """Divide ``(low, high)`` until it is ``FINEST`` wide, keeping the part with the most excess.

    ``trail`` has ``[width, change, excess]`` of the kept part at every level. ``step`` is the largest
    excess in a part no wider than ``SHARP``, and ``width`` the finest part that holds half of it: a
    fast but continuous change spreads over several parts below its own width.
    """
    trail = []
    while high - low > FINEST:
        xs = np.linspace(low, high, PARTS + 1)
        values = f(xs)
        if not np.isfinite(values).all():
            return {"at": float(low), "step": None, "width": None, "trail": trail}
        unusual = excess(values)
        i = int(np.argmax(unusual))
        low, high = float(xs[i]), float(xs[i + 1])
        trail.append([high - low, float(values[i + 1] - values[i]), float(unusual[i])])
    sharp = [(width, size) for width, _, size in trail if width <= SHARP]
    step = max(size for _, size in sharp)
    width = min(width for width, size in sharp if size >= step / 2)
    return {"at": low, "step": step, "width": width, "trail": trail}


def hunt(evaluate, theta, widths, names, only=None) -> list[dict]:
    """``evaluate`` maps an ``(n, d)`` array of models to ``n`` log likelihoods (NaN if it has none).

    ``only`` names the parameters to walk (all of them by default).
    """
    theta, rows = np.asarray(theta, dtype=float), []
    for i, name in enumerate(names):
        if only is not None and name not in only:
            continue

        def f(xs, i=i):
            models = np.repeat(theta[None], len(xs), axis=0)
            models[:, i] += np.asarray(xs) * widths[i]
            return np.asarray(evaluate(models), dtype=float)

        xs = np.linspace(-REACH, REACH, POINTS)
        values = f(xs)
        good = np.isfinite(values)
        unusual = excess_on_a_curve(np.where(good, values, 0.0))
        for k in np.flatnonzero(~good):  # a missing value disturbs the intervals around it
            unusual[max(0, k - 3) : k + 3] = 0.0
        found = [
            follow(f, float(xs[k]), float(xs[k + 1]))
            for k in sorted(np.argsort(unusual)[::-1][:FOLLOW])
        ]
        for row in found:
            row["is_step"] = row["step"] is not None and row["step"] >= STEP
        rows.append(
            {
                "parameter": name,
                "prior_width": float(widths[i]),
                "range": float(np.ptp(values[good])),
                "walk": [float(v) if g else None for v, g in zip(values, good)],
                "followed": found,
            }
        )
        steps = ", ".join(f"{r['step']:.2g} at {r['at']:+.5f}" for r in found if r["is_step"])
        print(f"  {name}: range {rows[-1]['range']:.4g}; steps: {steps or 'none'}", flush=True)
    return rows
