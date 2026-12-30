"""
The certified point solver on its live cells only, old against new, on the whole likelihood
===========================================================================================

A paired comparison for the image-plane likelihoods that use `CertifiedPointSolver`. At each level the solver splits
its 128 slots into 512 cells, although an ordinary model has 3 to 30 live cells. `new` (the PyAutoLens on the path,
branch `shift/points`) first runs a level on a quarter of the slots, and on all of them only if a source has more
live cells than that. `old` is the `search.py` given by `--old-search`, from PyAutoLens without the change. The plan
and the rule are in `wiki/research/adaptation_point_solver_breakdown.md`.

    python scripts/misc/likelihood_breakdown/point_solver_live_cells.py --cell cluster --models 100 \
        --old-search <PyAutoLens main>/autolens/point/solver/certified/search.py --draws 20 --seed 1 --output out.json

`--cell` is `cluster`, `pandora` or `point_certified`, `--models` the models per call, and `--gradient` times value
and gradient. The order of old and new is swapped every draw. After the timing, the images and the flag of every
solve are compared between old and new (not with `--gradient`, whose value call is another row). `--half-width 0.1
0.48 --draws 20 10` times two rows with the same compiled programs: 20 draws from the central 20% of every prior, and
10 from the central 96%.
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from mge_sub_pixel_layers import median_interval
from point_solver_parts import draw_vectors, load_likelihood
from psf_image_fft import paired_summary

SEARCH = "autolens.point.solver.certified.search"


def old_search_from(path):
    """The `search` function of another PyAutoLens checkout, loaded beside the installed one."""
    spec = importlib.util.spec_from_file_location(f"{SEARCH}_old", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert not hasattr(module, "FEW"), f"{path} already has the change"
    return module.search


def solves_from(model, analysis, vector):
    """`(positions, flag)` of every family, exactly as the likelihood of `vector` uses them."""
    import jax.numpy as jnp

    instance = model.instance_from_vector(vector, xp=jnp)
    shared = analysis.shared_state_from(instance)
    if shared is None:
        solves = [analysis.fit_from(instance).positions._solve]
    else:
        solves = [family["solve"] for family in shared.families.values()]
    return [(solve[0].array, solve[1]) for solve in solves]


def timing_row(timed, inputs, gradient):
    """Old and new on every input, the order swapped every time, and how far apart their answers are."""
    seconds = {"old": [], "new": []}
    values = {"old": [], "new": []}
    gradients = {"old": [], "new": []}
    reference = []
    for i, x in enumerate(inputs):
        for arm in ("old", "new") if i % 2 == 0 else ("new", "old"):
            call_s, reference_s, out = timed(arm, x)
            seconds[arm].append(call_s)
            reference.append(reference_s)
            if gradient:
                gradients[arm].append(np.asarray(out[1]))
                out = out[0]
            values[arm].append(np.asarray(out))

    old, new = (np.array(values[arm]) for arm in ("old", "new"))
    finite = np.isfinite(old)
    row = {
        **paired_summary(seconds["old"], seconds["new"], old, new, reference),
        "saving_median_95": median_interval(seconds["old"], seconds["new"]),
        # Each value against itself, not against the largest. A NaN only in `new` makes this NaN.
        "max_relative_difference": float(
            np.max(np.abs(new[finite] / old[finite] - 1.0), initial=0.0)
        ),
        "not_finite": {"old": int(np.sum(~finite)), "new": int(np.sum(~np.isfinite(new)))},
    }
    if gradient:
        old, new = (np.array(gradients[arm]) for arm in ("old", "new"))
        scale = np.max(np.abs(old), axis=-1, keepdims=True)
        row["gradient_max_relative_difference"] = float(np.max(np.abs(new - old) / scale))
    row["calls"] = {
        "seconds": seconds,
        "reference_s": reference,
        "log_likelihood": {arm: np.array(v).tolist() for arm, v in values.items()},
    }
    return row


def solves_row(solves, inputs):
    """How many images old and new find, and every solve where the images found or the flag differ."""
    counts, flagged, changed, moved = [], 0, 0, 0.0
    for x in inputs:
        for old, new in zip(solves["old"](x), solves["new"](x), strict=True):
            (old_xy, old_flag), (new_xy, new_flag) = (tuple(map(np.asarray, s)) for s in (old, new))
            old_found, new_found = (np.isfinite(xy).all(axis=-1) for xy in (old_xy, new_xy))
            counts.append(old_found.sum(axis=-1).ravel())
            flagged += int(old_flag.sum())
            changed += int(np.sum((old_found != new_found).any(axis=-1) | (old_flag != new_flag)))
            both = old_found & new_found
            moved = max(moved, float(np.max(np.abs(new_xy - old_xy)[both], initial=0.0)))
    counts = np.concatenate(counts)
    return {
        "compared": int(counts.size),
        "images": int(counts.sum()),
        "images_per_solve": [int(counts.min()), int(counts.max())],
        "flagged_old": flagged,
        "with_other_images_or_flag": changed,
        "largest_move_arcsec": moved,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--cell", choices=("cluster", "pandora", "point_certified"), required=True)
    parser.add_argument("--models", type=int, default=1)
    parser.add_argument("--gradient", action="store_true")
    parser.add_argument("--draws", type=int, nargs="+", default=[20])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--half-width", type=float, nargs="+", default=[0.1])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--old-search", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()

    import jax
    from autolens.point.solver.certified import search as installed

    assert hasattr(installed, "FEW"), f"{installed.__file__} does not have the change"
    searches = {"old": old_search_from(args.old_search), "new": installed.search}
    calls, solves, compile_s = {}, {}, {}
    rows = None
    for arm, search in searches.items():
        # A new solver and a new function for each arm: both keep what they compiled.
        installed.search = search
        model, likelihood, analysis = load_likelihood(args.cell)
        if rows is None:
            rows = [
                draw_vectors(model, count + 1, args.models, args.seed + i, half_width)
                for i, (count, half_width) in enumerate(
                    zip(args.draws, args.half_width, strict=True)
                )
            ]

        def one(vector, likelihood=likelihood):
            if args.gradient:
                return jax.value_and_grad(likelihood)(vector)
            return likelihood(vector)

        def images(vector, model=model, analysis=analysis):
            return solves_from(model, analysis, vector)

        jax.clear_caches()
        batched = jax.vmap if args.models > 1 else lambda function: function
        begin = time.perf_counter()
        calls[arm] = jax.jit(batched(one)).lower(rows[0][0]).compile()
        compile_s[arm] = time.perf_counter() - begin
        if not args.gradient:
            solves[arm] = jax.jit(batched(images)).lower(rows[0][0]).compile()

    block = np.random.default_rng(0).normal(size=(400, 400))
    block = block @ block.T + 400.0 * np.eye(400)

    def timed(arm, x):
        begin = time.perf_counter()
        for _ in range(3):
            np.linalg.cholesky(block)
        reference = time.perf_counter() - begin
        taken = []
        for _ in range(args.repeats):
            begin = time.perf_counter()
            out = jax.block_until_ready(calls[arm](x))
            taken.append(time.perf_counter() - begin)
        return float(np.median(taken)), reference, out

    results = []
    for i, inputs in enumerate(rows):
        result = {
            "cell": args.cell,
            "measure": "value and gradient" if args.gradient else "value",
            "models_per_call": args.models,
            "draws": args.draws[i],
            "repeats_per_draw": args.repeats,
            "half_width_of_draws": args.half_width[i],
            "seed": args.seed + i,
            "machine": "one core of a shared 4-core cloud container; not a reference machine",
            "jax": jax.__version__,
            "compile_s": compile_s,
        }
        for arm in ("old", "new") * 2:
            timed(arm, inputs[0])
        result.update(timing_row(timed, inputs[1:], args.gradient))
        if solves:
            result["solves"] = solves_row(solves, inputs[1:])
        print(json.dumps({k: v for k, v in result.items() if k != "calls"}, indent=2), flush=True)
        results.append(result)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(json.dumps(row) + "\n" for row in results))


if __name__ == "__main__":
    main()
