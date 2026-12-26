"""
The CPU positive-only solve inside a real Nautilus search
=========================================================

Tests PyAutoArray#788 on the models a search really tries. The plan and the rules are in
`wiki/research/adaptation_nnls_nautilus.md`.

`--step fit` runs one whole Nautilus search of the imaging Delaunay production cell with the PyAutoArray on
the path, and records every model, its log likelihood and how long it took. Run it once per library, with
the same seed.

`--step replay` takes blocks of consecutive models from a recorded search, spread evenly over it, and
times each model with three starts in rotating order: `main` (the solver's memory, else the sign of the
unconstrained solution), `block` (the block start, with the memory) and `block_fresh` (the block start with
the memory emptied before every model). It needs the library of PyAutoArray#788.

    python scripts/misc/likelihood_breakdown/nnls_nautilus_search.py --step fit --output fit.json
    python scripts/misc/likelihood_breakdown/nnls_nautilus_search.py --step replay --models fit.npz \
        --output replay.json
"""

import argparse
import json
import os
import time
from pathlib import Path

import nnls_block_start_wider as wider  # first: it pins the threads
import numpy as np

ARMS = ("main", "block", "block_fresh")
MEMORY_CALLS = 2


def cell():
    args = argparse.Namespace(
        cell="imaging_delaunay", instrument="euclid", memo="on", source_pixels=None
    )
    return wider.build(args)


def fit(args):
    import autofit as af
    from autofit.non_linear.parallel.context import fork_context
    from autofit.non_linear.search.nest.nautilus.search import _LikelihoodWorkerPool
    from nautilus import Sampler
    from nautilus.pool import initialize_worker

    model, likelihood = cell()
    failures = (ArithmeticError, ValueError, np.linalg.LinAlgError, af.exc.FitException)

    def timed(vector):
        begin = time.perf_counter()
        try:
            value = float(likelihood(model.instance_from_unit_vector(unit_vector=list(vector))))
        except failures:
            value = np.nan
        value = value if np.isfinite(value) else -1.0e99
        return value, time.perf_counter() - begin

    # Compiles the numba code once, before the workers are made.
    centre = np.full(model.prior_count, 0.5)
    timed(centre)
    timed(centre + 0.01)

    batches = []
    evaluate = Sampler.evaluate_likelihood

    def save():
        np.savez_compressed(
            args.output.with_suffix(".npz"),
            points=np.concatenate([b[0] for b in batches]),
            log_likelihood=np.concatenate([b[1] for b in batches]),
            seconds=np.concatenate([b[2] for b in batches]),
            sampling=np.concatenate([np.full(len(b[1]), b[4]) for b in batches]),
        )

    # A seeded search is deterministic, so an interrupted one is resumed by giving it the results it
    # already had. Models are only taken from the file while they are exactly the ones it asks for.
    known = dict(np.load(args.resume)) if args.resume else None
    resumed = {"models": 0}

    def recorded(self, points):
        begin = time.perf_counter()
        done = slice(resumed["models"], resumed["models"] + len(points))
        if known is not None and np.array_equal(known["points"][done], points):
            log_l, blobs = known["log_likelihood"][done], known["seconds"][done]
            self.blobs_dtype = blobs.dtype
            self.n_like += len(points)
            resumed["models"] += len(points)
        else:
            log_l, blobs = evaluate(self, points)
        wall = time.perf_counter() - begin
        batches.append((np.array(points), log_l, np.array(blobs), wall, self.explored))
        if len(batches) % 10 == 0:
            print(len(batches), self.n_like, len(self.bounds), self.explored, flush=True)
            if self.n_like > resumed["models"]:
                save()
        return log_l, blobs

    Sampler.evaluate_likelihood = recorded
    with _LikelihoodWorkerPool(
        fork_context().Pool(args.cores, initializer=initialize_worker, initargs=(timed,))
    ) as pool:
        # PyAutoFit's own Nautilus settings, apart from the number of live points.
        sampler = Sampler(
            prior=lambda u: u,
            likelihood=timed,
            n_dim=model.prior_count,
            pool=(pool, None),
            n_live=args.n_live,
            seed=args.seed,
        )
        begin = time.perf_counter()
        finished = sampler.run(f_live=0.01, n_eff=500, n_like_max=args.n_like_max)
        wall = time.perf_counter() - begin
    points, log_w, log_l, _ = sampler.posterior(return_blobs=True)
    weights = np.exp(log_w)
    mean = weights @ points
    result = {
        "step": "fit",
        "library": args.label,
        "finished": bool(finished),
        "models": int(sampler.n_like),
        "log_evidence": float(sampler.log_z),
        "n_eff": float(sampler.n_eff),
        "max_log_likelihood": float(log_l.max()),
        "posterior_mean_unit_cube": mean.tolist(),
        "posterior_sigma_unit_cube": np.sqrt(weights @ (points - mean) ** 2).tolist(),
        "models_from_an_interrupted_run": resumed["models"],
        "wall_seconds": None if args.resume else wall,
        "likelihood_cpu_seconds": float(sum(b[2].sum() for b in batches)),
        "models_before_sampling_phase": int(sum(len(b[1]) for b in batches if not b[4])),
        "n_live": args.n_live,
        "seed": args.seed,
        "cores": args.cores,
        "machine": "4-core cloud container; not a reference machine",
    }
    save()
    return result


def replay(args):
    from autoarray.inversion.inversion import nnls_memo
    from autoarray.inversion.inversion.imaging_numba import sparse
    from autoarray.util import fnnls
    from autogalaxy.operate import lens_calc
    from autogalaxy.profiles.mass.abstract import deflections_memo

    model, likelihood = cell()
    recorded = np.load(args.models)
    points, n = recorded["points"], len(recorded["points"])
    length = args.block + MEMORY_CALLS
    # `--offset` moves the blocks, so that a second replay uses other models.
    starts = ((np.arange(args.blocks) + args.offset) * n / args.blocks).astype(int)
    starts = np.minimum(starts, n - length)
    block_start = fnnls.initial_passive_set_from

    def sign_start(ZTZ, ZTx, guess=None):
        if guess is None:
            guess = np.linalg.solve(ZTZ, ZTx) > 0
        mask = np.zeros(len(ZTx), dtype=bool)
        mask[guess] = True
        return fnnls.InitialPassiveSet(guess, mask, None)

    names = [
        k
        for k, v in vars(nnls_memo).items()
        if k.startswith("_") and not k.startswith("__") and type(v) is dict
    ]
    memory = {arm: {} for arm in ARMS}
    matrix = np.random.default_rng(0).normal(size=(900, 900))
    matrix = matrix @ matrix.T + 900.0 * np.eye(900)
    reference = []

    def call(arm, vector):
        fnnls.initial_passive_set_from = sign_start if arm == "main" else block_start
        for key in names:
            store = getattr(nnls_memo, key)
            store.clear()
            store.update({} if arm == "block_fresh" else memory[arm].get(key, {}))
        deflections_memo.memo_clear()
        lens_calc.hessian_cache_clear()
        sparse._operated_mapping_matrix_memo.clear()
        instance = model.instance_from_unit_vector(unit_vector=list(vector))
        begin = time.perf_counter()
        for _ in range(3):
            np.linalg.cholesky(matrix)
        reference.append(time.perf_counter() - begin)
        begin = time.perf_counter()
        try:
            value = float(likelihood(instance))
        except Exception as e:  # noqa: BLE001 — a rejected model is timed too; all arms must agree
            value = type(e).__name__
        seconds = time.perf_counter() - begin
        memory[arm] = {key: dict(getattr(nnls_memo, key)) for key in names}
        return seconds, value

    for arm in (*ARMS, *ARMS):
        call(arm, points[0])
    reference.clear()
    seconds = {arm: np.zeros((args.blocks, args.block)) for arm in ARMS}
    difference = {arm: 0.0 for arm in ARMS[1:]}
    disagree = 0
    for b, start in enumerate(starts):
        for arm in ARMS:
            memory[arm] = {}
        for i in range(length):
            out = {}
            for j in range(len(ARMS)):
                arm = ARMS[(i + j) % len(ARMS)]
                out[arm] = call(arm, points[start + i])
            for arm in ARMS[1:]:
                x, y = out[arm][1], out["main"][1]
                if isinstance(x, str) or isinstance(y, str):
                    disagree += x != y
                else:
                    difference[arm] = max(difference[arm], abs(x / y - 1.0))
            if i >= MEMORY_CALLS:
                for arm in ARMS:
                    seconds[arm][b, i - MEMORY_CALLS] = out[arm][0]
        print(b, {arm: round(float(s[b].mean()), 3) for arm, s in seconds.items()}, flush=True)
    return {
        "step": "replay",
        "models_in_search": n,
        "block_starts": starts.tolist(),
        "block": args.block,
        "saving_total": {
            arm: float(1.0 - seconds[arm].sum() / seconds["main"].sum()) for arm in ARMS[1:]
        },
        "saving_per_block": {
            arm: (1.0 - seconds[arm].sum(axis=1) / seconds["main"].sum(axis=1)).tolist()
            for arm in ARMS[1:]
        },
        "mean_seconds": {arm: float(s.mean()) for arm, s in seconds.items()},
        "log_likelihood_max_relative_difference": difference,
        "rejected_by_one_start_only": int(disagree),
        "reference_p90_over_p10": float(
            np.percentile(reference, 90) / np.percentile(reference, 10)
        ),
        "seconds": {arm: s.tolist() for arm, s in seconds.items()},
        "machine": "4-core cloud container, one thread; not a reference machine",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--step", choices=("fit", "replay"), required=True)
    parser.add_argument("--label", default="", help="fit: which library is on the path")
    parser.add_argument("--n-live", type=int, default=150)
    parser.add_argument("--n-like-max", type=float, default=np.inf)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", type=Path, help="fit: the .npz of an interrupted run")
    parser.add_argument("--models", type=Path, help="replay: the .npz a fit wrote")
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--block", type=int, default=8)
    parser.add_argument("--offset", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.models = args.models and args.models.resolve()
    args.resume = args.resume and args.resume.resolve()
    os.chdir(wider.ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = fit(args) if args.step == "fit" else replay(args)
    print({k: v for k, v in result.items() if k != "seconds"}, flush=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
