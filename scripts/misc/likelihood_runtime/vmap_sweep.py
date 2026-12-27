"""Time a likelihood at several vmap batch sizes and fit how much batching can gain.

A runtime cell calls :func:`run_sweep` when it is given ``--vmap-batches``::

    --vmap-batches 1,2,4,8,16   batch sizes to time and fit
    --vmap-holdout 6,12         batch sizes to time but leave out of the fit
    --vmap-draws 16             batch size of the leg with different models (0 skips it)
    --vmap-timed 50             timed calls per batch size, after the warm calls

The time of a batch of B likelihoods is fitted as ``fixed + extra * B``. ``fixed`` is overhead paid
once per batch, ``extra`` the cost of each additional likelihood, and ``gain`` the time of a batch of
one over ``extra``: the most that batching can speed up one likelihood.

Every fitted batch copies one model into all its lanes. The different-models leg shows whether that
flatters a batch (:func:`different_models`): a solver loop runs until its slowest lane finishes. The sweep
only measures: it applies no pass or fail rule. It writes its own JSON, never a cell's row of record.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

SCHEMA = "vmap-sweep@1"
#: Seed and unit-cube range of the different models, as the point-source ``gpu_bottleneck_map.py``.
DRAW_SEED = 315
DRAW_RANGE = (0.25, 0.75)
#: File names the lifecycle reads as a cell's own rows. A sweep never writes to one.
ROWS_OF_RECORD = frozenset(
    {"runtime.json", "breakdown.json", "gradient.json", "parity.json", "properties.json"}
)
#: Relative tolerance of a lane against the unbatched likelihood, as the runtime cell's vmap check.
LANE_RTOL = 1e-4


def _batches(text: str) -> tuple[int, ...]:
    """Distinct positive batch sizes in ascending order."""
    try:
        values = sorted({int(v) for v in text.split(",") if v.strip()})
    except ValueError:
        raise argparse.ArgumentTypeError("must be a comma-separated list of integers") from None
    if not values or values[0] < 1:
        raise argparse.ArgumentTypeError("must hold positive integers")
    return tuple(values)


def sweep_requested(argv: Sequence[str] | None = None) -> bool:
    """Whether the run was asked for the batch sweep instead of its timing row."""
    tokens = sys.argv[1:] if argv is None else argv
    return any(t == "--vmap-batches" or t.startswith("--vmap-batches=") for t in tokens)


def parse_sweep_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The sweep's own flags; the cell's other flags are left alone."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--vmap-batches", type=_batches, required=True)
    parser.add_argument("--vmap-holdout", type=_batches, default=())
    parser.add_argument("--vmap-draws", type=int, default=16)
    parser.add_argument("--vmap-timed", type=int, default=50)
    args, _unknown = parser.parse_known_args(argv)
    if len(args.vmap_batches) < 2:
        parser.error("--vmap-batches needs at least two batch sizes to fit a line")
    shared = sorted(set(args.vmap_batches) & set(args.vmap_holdout))
    if shared:
        parser.error(f"--vmap-holdout repeats fitted batch sizes: {shared}")
    if args.vmap_draws < 0:
        parser.error("--vmap-draws must be 0 or more")
    if args.vmap_timed < 1:
        parser.error("--vmap-timed must be positive")
    return args


def fit_batch_times(times_s: Mapping[int, float]) -> dict | None:
    """Least-squares line ``fixed + extra * B`` through ``{batch size: seconds}``.

    Residuals are relative to the measured time, so a small batch counts as much as a large one.
    ``None`` with fewer than two batch sizes. ``gain`` is ``None`` when ``extra`` is not positive.
    """
    if len(times_s) < 2:
        return None
    points = [(float(b), float(t), 1.0 / float(t) ** 2) for b, t in sorted(times_s.items())]
    total = math.fsum(w for _, _, w in points)
    mean_b = math.fsum(w * b for b, _, w in points) / total
    mean_t = math.fsum(w * t for _, t, w in points) / total
    extra = math.fsum(w * (b - mean_b) * (t - mean_t) for b, t, w in points) / math.fsum(
        w * (b - mean_b) ** 2 for b, _, w in points
    )
    fixed = mean_t - extra * mean_b
    return {
        "fixed_s": fixed,
        "extra_s": extra,
        "gain": (fixed + extra) / extra if extra > 0 else None,
        "batches": [int(b) for b, _, _ in points],
        "method": "least squares on relative residuals of the medians",
    }


def fit_error(fit: Mapping, batch: int, time_s: float) -> float:
    """The fitted time over the measured time, minus one."""
    return (fit["fixed_s"] + fit["extra_s"] * batch) / time_s - 1.0


def _is_oom(exc: Exception) -> bool:
    return "RESOURCE_EXHAUSTED" in str(exc) or "Out of memory" in str(exc)


def model_vectors(model, n: int, *, seed: int = DRAW_SEED):
    """``n`` different parameter vectors at fixed-seed unit-cube draws, as an ``(n, p)`` array."""
    import numpy as np

    rng = np.random.default_rng(seed)
    return np.stack(
        [
            np.asarray(
                model.vector_from_unit_vector(rng.uniform(*DRAW_RANGE, size=model.prior_count)),
                dtype=float,
            )
            for _ in range(n)
        ]
    )


def _compile_batch(f: Callable, batched) -> tuple[Callable, float]:
    """The compiled ``vmap(f)`` for one batch, and the seconds it took to lower and compile."""
    import jax

    start = time.perf_counter()
    compiled = jax.jit(jax.vmap(f)).lower(batched).compile()
    return compiled, time.perf_counter() - start


def _time_batch(f: Callable, batched, *, n_timed: int) -> tuple[dict, object]:
    """Compile ``vmap(f)`` for one batch and take the steady median of whole-batch calls."""
    from likelihood_breakdown.timing import block, steady_median_profile

    compiled, seconds = _compile_batch(f, batched)
    values = block(compiled(batched))
    steady = steady_median_profile(compiled, batched, n_timed=n_timed)
    return {"lower_and_compile_s": seconds, **steady}, values


def different_models(f_vector: Callable, vectors, *, n_timed: int) -> dict:
    """One compiled batch, timed on copies of the first model and on different models.

    ``f_vector`` maps a parameter vector to the likelihood, as a search does. The fitted batches
    cannot carry different models: parts of a model's pytree hold drawn values as static metadata.
    Both timings here use the same program, so only the inputs differ.
    """
    import jax.numpy as jnp
    import numpy as np
    from likelihood_breakdown.timing import block, steady_median_profile

    vectors = jnp.asarray(vectors)
    record = {"batch": int(vectors.shape[0]), "seed": DRAW_SEED}
    try:
        compiled, seconds = _compile_batch(f_vector, vectors)
        values = np.asarray(block(compiled(vectors)))
        copies = jnp.broadcast_to(vectors[0], vectors.shape)
        same = steady_median_profile(compiled, copies, n_timed=n_timed)
        different = steady_median_profile(compiled, vectors, n_timed=n_timed)
    except Exception as exc:  # noqa: BLE001
        if not _is_oom(exc):
            raise
        return {**record, "error": str(exc)[:500]}
    return {
        **record,
        "lower_and_compile_s": seconds,
        "n_non_finite": int(np.sum(~np.isfinite(values))),
        "n_distinct_values": int(np.unique(values).size),
        "copies": same,
        "different": different,
        "different_over_copies": different["median_s"] / same["median_s"],
    }


def measure(
    f: Callable,
    params,
    *,
    batches: Sequence[int],
    holdout: Sequence[int] = (),
    n_timed: int = 50,
) -> dict:
    """Time ``f`` under vmap at every batch size and fit the line.

    The first out-of-memory batch ends the sweep and is recorded; any other error is raised.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    if not jax.tree_util.tree_leaves(params):
        raise SystemExit("--vmap-batches: the model has no free parameters, so vmap has no axis")
    reference = float(jax.jit(f)(params))
    rows: dict[str, dict] = {}
    stopped_at = None
    for batch in sorted({*batches, *holdout}):
        batched = jax.tree_util.tree_map(
            lambda leaf, n=batch: jnp.broadcast_to(leaf, (n, *leaf.shape)), params
        )
        try:
            row, values = _time_batch(f, batched, n_timed=n_timed)
        except Exception as exc:  # noqa: BLE001
            if not _is_oom(exc):
                raise
            stopped_at = {"batch": batch, "error": str(exc)[:500]}
            print(f"  batch {batch}: out of memory, sweep stopped")
            break
        np.testing.assert_allclose(
            np.asarray(values), reference, rtol=LANE_RTOL, err_msg=f"vmap batch {batch} mismatch"
        )
        rows[str(batch)] = {"batch": batch, "fitted": batch in set(batches), **row}
        print(f"  batch {batch}: {row['median_s'] * 1e3:.4f} ms")

    fit = fit_batch_times({r["batch"]: r["median_s"] for r in rows.values() if r["fitted"]})
    if fit is not None:
        for row in rows.values():
            row["fit_error"] = fit_error(fit, row["batch"], row["median_s"])

    return {
        "reference_log_likelihood": reference,
        "rows": rows,
        "fit": fit,
        "stopped_at": stopped_at,
    }


def sweep_path(output_path: Path | None) -> Path:
    """The JSON a sweep writes. It must be named, and must not be a cell's row of record."""
    if output_path is None:
        raise SystemExit(
            "--vmap-batches needs --output-path, e.g. <cell>/experiments/vmap_sweep/vmap_sweep.json"
        )
    path = Path(output_path)
    if path.name in ROWS_OF_RECORD:
        raise SystemExit(f"--vmap-batches does not write {path.name}: it is a cell's row of record")
    return path


def run_sweep(
    f: Callable,
    params,
    *,
    model=None,
    instrument: str,
    configuration: dict,
    output_path: Path | None,
    argv: Sequence[str] | None = None,
) -> Path:
    """Run the sweep a cell was asked for on its own likelihood and write the JSON."""
    path = sweep_path(output_path)
    args = parse_sweep_args(argv)

    import autolens as al
    import jax.numpy as jnp

    from _profile_cli import device_info_dict, resources_dict

    print("\n--- vmap batch sweep ---")
    measured = measure(
        f,
        params,
        batches=args.vmap_batches,
        holdout=args.vmap_holdout,
        n_timed=args.vmap_timed,
    )
    different = None
    if model is not None and args.vmap_draws and measured["stopped_at"] is None:

        def f_vector(vector):
            return f(model.instance_from_vector(vector=vector, xp=jnp))

        different = different_models(
            f_vector, model_vectors(model, args.vmap_draws), n_timed=args.vmap_timed
        )
        if "error" not in different:
            print(
                f"  batch {args.vmap_draws}, different models: "
                f"{different['different_over_copies']:.3f}x the time of copies"
            )
    doc = {
        "schema": SCHEMA,
        "autolens_version": al.__version__,
        "device": device_info_dict(),
        "resources": resources_dict("jax"),
        "instrument": instrument,
        "configuration": configuration,
        "requested": {
            "batches": list(args.vmap_batches),
            "holdout": list(args.vmap_holdout),
            "draws": args.vmap_draws,
            "n_timed": args.vmap_timed,
        },
        **measured,
        "different_models": different,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")
    if (fit := doc["fit"]) is not None:
        gain = "undefined" if fit["gain"] is None else f"{fit['gain']:.1f}x"
        print(
            f"  fixed {fit['fixed_s'] * 1e3:.4f} ms, extra {fit['extra_s'] * 1e3:.4f} ms, "
            f"most that batching can gain {gain}"
        )
    print(f"  vmap sweep saved to: {path}")
    return path
