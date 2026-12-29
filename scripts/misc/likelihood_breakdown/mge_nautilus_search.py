"""
Two speed-ups of the Gaussian-light likelihood on JAX CPU, inside a real Nautilus search
========================================================================================

Asks if the savings of `psf_image_fft.py` and `mge_sub_pixel_layers.py`, measured one model at a time on draws
from the middle of the prior, hold for the batches of models a search sends. The plan and the rule are in
`wiki/research/adaptation_mge_nautilus.md`.

`--step fit` runs one seeded PyAutoFit Nautilus search and records every batch, its log likelihoods and where the
wall time goes. It stops itself after `--minutes`; run the same command again to resume from the checkpoint.

`--step collect` adds up the parts. `--step widths` times recorded batches again, sent to JAX in groups of 1, 2, 5, 10, 25 and 50 models.

`--step replay` starts one worker process per version of the libraries, and has each time the same recorded
batches in turn, so that only one computes at a time. The versions are folders given as `name=path[:path]`, put
before the rest of `PYTHONPATH`.

    python scripts/misc/likelihood_breakdown/mge_nautilus_search.py --step fit --seed 1 --work work
    python scripts/misc/likelihood_breakdown/mge_nautilus_search.py --step replay --work work \
        --arm new= --arm old=../old-PyAutoArray:../old-PyAutoGalaxy --output replay.json
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "misc")]

N_LIVE = 100
N_BATCH = 50
QUICK_UPDATE = 10000
SINGLES = 4  # models of each batch also timed one at a time


class Paused(BaseException):
    """Ends one part of the search between two batches. The next part resumes from the checkpoint."""


def cell(instrument):
    """The imaging Gaussian-light cell, with the mass and shear free as they are in a real fit."""
    import autofit as af
    import autolens as al
    from cell_builders.imaging_mge import build_analysis, build_model
    from psf_image_fft import load_dataset

    dataset = load_dataset(instrument)
    model = build_model()
    model.galaxies.lens.mass = af.Model(al.mp.Isothermal)
    model.fields.shear = af.Model(al.mp.ExternalShear)
    return model, build_analysis(dataset)


def configure(work):
    """The settings of the libraries, not the overrides of this repository."""
    from autonerves import conf

    config = work / "config"
    config.mkdir(parents=True, exist_ok=True)
    (config / "general.yaml").write_text(
        "fits:\n  default_orientation: native\nversion:\n  workspace_version_check: false\n"
    )
    conf.instance.push(new_path=config, output_path=work / "output")


def fit(args):
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    configure(args.work)

    import autofit as af
    import jax
    from autofit.non_linear.fitness import Fitness
    from nautilus import Sampler

    model, analysis = cell(args.instrument)
    spans, batches = {}, []
    begin_part = time.perf_counter()
    stack = []

    def timed(owner, name, label):
        """Add the time in a method, without what is timed inside it, to `spans[label]`."""
        original = getattr(owner, name)

        def wrapper(*a, **k):
            stack.append(0.0)
            begin = time.perf_counter()
            try:
                return original(*a, **k)
            finally:
                total = time.perf_counter() - begin
                inside = stack.pop()
                spans[label] = spans.get(label, 0.0) + total - inside
                if stack:
                    stack[-1] += total

        setattr(owner, name, wrapper)

    call_wrap = Fitness.call_wrap

    def recorded(self, parameters):
        if time.perf_counter() - begin_part > 60 * args.minutes:
            raise Paused
        if not getattr(self, "_timed", False):
            inner = self._call

            def ready(x):
                begin = time.perf_counter()
                out = jax.block_until_ready(inner(x))
                self._seconds = time.perf_counter() - begin
                spans["likelihood"] = spans.get("likelihood", 0.0) + self._seconds
                if stack:
                    stack[-1] += self._seconds
                return out

            self._call, self._timed = ready, True
        values = call_wrap(self, parameters)
        batches.append((np.array(parameters), np.array(values), self._seconds))
        return values

    Fitness.call_wrap = recorded
    timed(Fitness, "call_wrap", "autofit_per_batch")
    timed(Fitness, "manage_quick_update", "autofit_quick_update")
    timed(Sampler, "run", "nautilus_rest_of_loop")
    timed(Sampler, "add_bound", "nautilus_new_bound")
    timed(Sampler, "sample_shell", "nautilus_draw_points")
    timed(Sampler, "print_status", "nautilus_print_status")
    timed(Sampler, "write", "nautilus_checkpoint")
    timed(Sampler, "write_shell_update", "nautilus_checkpoint")

    search = af.Nautilus(
        path_prefix="mge_nautilus",
        name=args.instrument,
        unique_tag=f"seed_{args.seed}",
        n_live=N_LIVE,
        n_batch=N_BATCH,
        iterations_per_quick_update=QUICK_UPDATE,
        n_like_max=args.max_models or float("inf"),
        seed=args.seed,
    )
    status, result = "finished", None
    begin = time.perf_counter()
    try:
        result = search.fit(model=model, analysis=analysis)
    except Paused:
        status = "paused"
    wall = time.perf_counter() - begin

    number = len(list(args.work.glob("part_*.json")))
    np.savez_compressed(
        args.work / f"part_{number}.npz",
        parameters=np.array([b[0] for b in batches if len(b[0]) == N_BATCH]),
        log_likelihood=np.array([b[1] for b in batches if len(b[0]) == N_BATCH]),
        seconds=np.array([b[2] for b in batches if len(b[0]) == N_BATCH]),
    )
    row = {
        "status": status,
        "instrument": args.instrument,
        "seed": args.seed,
        "n_live": N_LIVE,
        "n_batch": N_BATCH,
        "free_parameters": model.prior_count,
        "wall_s": wall,
        "calls": len(batches),
        "calls_of_other_sizes": [len(b[0]) for b in batches if len(b[0]) != N_BATCH],
        "first_call_s": batches[0][2] if batches else None,
        "spans_s": spans,
    }
    if result is not None:
        row["log_evidence"] = float(result.samples.log_evidence)
        row["max_log_likelihood"] = float(max(result.samples.log_likelihood_list))
        row["total_models"] = int(result.samples.total_samples)
    (args.work / f"part_{number}.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row))


def recorded_batches(work):
    parts = sorted(work.glob("part_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    loaded = [np.load(p) for p in parts]
    loaded = [p for p in loaded if len(p["parameters"])]
    return tuple(
        np.concatenate([p[key] for p in loaded]) for key in ("parameters", "log_likelihood")
    )


def collect(args):
    """Adds up the parts of the search: how much of its wall time each piece of work took."""
    files = sorted(args.work.glob("part_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    parts = [json.loads(p.read_text()) for p in files]
    seconds = [np.load(p.with_suffix(".npz"))["seconds"] for p in files]
    typical = float(np.median(np.concatenate(seconds)))

    spans, compiling = {}, 0.0
    for part in parts:
        if part["first_call_s"] is not None:
            compiling += max(part["first_call_s"] - typical, 0.0)
        for name, value in part["spans_s"].items():
            spans[name] = spans.get(name, 0.0) + value
    spans["likelihood"] -= compiling
    sampling = sum(spans.values())

    result = {k: parts[-1][k] for k in ("instrument", "seed", "n_live", "n_batch", "status")}
    result["free_parameters"] = parts[-1]["free_parameters"]
    result["parts"] = len(parts)
    result["batches"] = int(sum(len(s) for s in seconds))
    result.update({k: v for k, v in parts[-1].items() if k.startswith(("log_", "max_", "total"))})
    result["wall_s"] = sum(part["wall_s"] for part in parts)
    result["compiling_s"] = compiling
    result["start_and_end_s"] = result["wall_s"] - sampling - compiling
    result["sampling_s"] = sampling
    result["spans_s"] = spans
    result["share_of_sampling"] = {k: v / sampling for k, v in spans.items()}
    in_order = np.concatenate([s[1:] for s in seconds])
    result["ms_per_model_median_by_tenth"] = [
        1e3 * float(np.median(s)) / N_BATCH for s in np.array_split(in_order, 10)
    ]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def worker(args):
    """Reads `kind index` lines, answers with the seconds and the log likelihoods."""
    replies = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # nothing else may write to the driver
    configure(args.work / f"config_{os.getpid()}")

    import autoarray
    import autogalaxy
    import jax
    from autofit.non_linear.fitness import Fitness
    from autofit.non_linear.paths.null import NullPaths

    model, analysis = cell(args.instrument)
    fitness = Fitness(
        model=model,
        analysis=analysis,
        paths=NullPaths(),
        fom_is_log_likelihood=True,
        resample_figure_of_merit=-1.0e99,
        batched=True,
        batch_size=N_BATCH,
    )
    batch, one = fitness.objective("batched"), fitness.objective("scalar")
    inputs = np.load(args.work / "replay_inputs.npz")

    def answer(row):
        replies.write(json.dumps(row) + "\n")
        replies.flush()

    for x in (inputs["search"][0], inputs["prior"][0]):
        jax.block_until_ready(batch(x))
        jax.block_until_ready(one(x[0]))
    answer({"autoarray": autoarray.__file__, "autogalaxy": autogalaxy.__file__})

    for line in sys.stdin:
        kind, source, index = line.split()
        x = inputs[source][int(index)]
        begin = time.perf_counter()
        if kind == "batch":
            values = np.asarray(jax.block_until_ready(batch(x)))
        else:
            values = [float(jax.block_until_ready(one(v))) for v in x[:SINGLES]]
        seconds = time.perf_counter() - begin
        answer({"seconds": seconds, "values": np.asarray(values).tolist()})


def replay(args):
    parameters, recorded = recorded_batches(args.work)
    number = len(parameters)
    rng = np.random.default_rng(args.seed)

    # One batch at a random place in each of `--batches` equal stretches of the search.
    edges = np.linspace(0, number, args.batches + 1)
    picks = np.array(
        [rng.integers(int(a), max(int(b), int(a) + 1)) for a, b in zip(edges, edges[1:])]
    )
    configure(args.work / "config_driver")
    model, _ = cell(args.instrument)
    units = 0.4 + 0.2 * rng.random((args.prior_batches, N_BATCH, model.prior_count))
    prior = np.array([[model.vector_from_unit_vector(list(u)) for u in b] for b in units])
    np.savez(args.work / "replay_inputs.npz", search=parameters[picks], prior=prior)

    arms = dict(a.split("=", 1) for a in args.arm)
    workers, where = {}, {}
    for arm, folders in arms.items():
        env = dict(os.environ)
        paths = [str(Path(f).resolve()) for f in folders.split(":") if f]
        env["PYTHONPATH"] = os.pathsep.join([*paths, env["PYTHONPATH"]])
        workers[arm] = subprocess.Popen(
            [sys.executable, __file__, "--step", "worker", "--instrument", args.instrument]
            + ["--work", str(args.work)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        where[arm] = json.loads(workers[arm].stdout.readline())
        print(arm, where[arm], flush=True)

    def ask(arm, *what):
        workers[arm].stdin.write(" ".join(map(str, what)) + "\n")
        workers[arm].stdin.flush()
        return json.loads(workers[arm].stdout.readline())

    jobs = [("batch", "search", i) for i in range(args.batches)]
    jobs += [("single", "search", i) for i in range(args.batches)]
    jobs += [(k, "prior", i) for k in ("batch", "single") for i in range(args.prior_batches)]
    names, rows = list(arms), []
    for repeat in range(args.repeats):
        for j, job in enumerate(rng.permutation(len(jobs))):
            kind, source, index = jobs[job]
            turn = (j + repeat) % len(names)
            for arm in (
                names[turn:] + names[:turn] if j % 2 else (names[turn:] + names[:turn])[::-1]
            ):
                out = ask(arm, kind, source, index)
                rows.append({"repeat": repeat, "kind": kind, "source": source, "index": int(index)})
                rows[-1].update(arm=arm, **out)
    for process in workers.values():
        process.stdin.close()
        process.wait()

    result = {
        "instrument": args.instrument,
        "batches_in_search": number,
        "picked_batches": picks.tolist(),
        "seed": args.seed,
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "summary": summary(rows, names, recorded[picks]),
        "rows": [{k: v for k, v in r.items() if k != "values"} for r in rows],
    }
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps(result["summary"], indent=2))


def summary(rows, names, recorded):
    """Savings of `names[0]` against every other version. Each input counts with its fastest repeat."""
    out = {}
    rng = np.random.default_rng(0)
    for kind in ("batch", "single"):
        for source in ("search", "prior"):
            mine = [r for r in rows if r["kind"] == kind and r["source"] == source]
            if not mine:
                continue
            size, repeats = max(r["index"] for r in mine) + 1, max(r["repeat"] for r in mine) + 1
            models = N_BATCH if kind == "batch" else SINGLES
            seconds = {a: np.zeros((size, repeats)) for a in names}
            values = {a: np.zeros((size, models)) for a in names}
            for r in mine:
                seconds[r["arm"]][r["index"], r["repeat"]] = r["seconds"]
                values[r["arm"]][r["index"]] = r["values"]
            best = {a: s.min(axis=1) for a, s in seconds.items()}
            block = {"ms_per_model": {a: float(1e3 * b.mean() / models) for a, b in best.items()}}
            thirds = np.array_split(np.arange(size), 3)
            for arm in names[1:]:
                new, old = best[names[0]], best[arm]
                picks = rng.integers(0, size, size=(4000, size))
                total = 1.0 - new[picks].sum(axis=1) / old[picks].sum(axis=1)
                pairs = (1.0 - seconds[names[0]] / seconds[arm]).ravel()
                medians = np.median(pairs[rng.integers(0, pairs.size, (4000, pairs.size))], axis=1)
                difference = np.abs(values[names[0]] - values[arm]) / np.abs(values[arm])
                block[arm] = {
                    "saving_total": float(1.0 - new.sum() / old.sum()),
                    "saving_total_95": [float(x) for x in np.percentile(total, [2.5, 97.5])],
                    "saving_pair_median": float(np.median(pairs)),
                    "saving_pair_median_95": [
                        float(x) for x in np.percentile(medians, [2.5, 97.5])
                    ],
                    "max_relative_difference": float(difference.max()),
                    "median_relative_difference": float(np.median(difference)),
                }
                if source == "search":
                    block[arm]["saving_by_third"] = [
                        float(1.0 - new[t].sum() / old[t].sum()) for t in thirds
                    ]
            if source == "search":
                block["max_difference_from_the_search"] = float(
                    np.max(np.abs(values[names[0]] / recorded[:, :models] - 1.0))
                )
            out[f"{kind}_{source}"] = block
    return out


def widths(args):
    """The same batches of 50 models, sent to JAX in groups of 1 to 50, with the libraries on the path."""
    parameters, _ = recorded_batches(args.work)
    rng = np.random.default_rng(args.seed)
    picks = np.sort(rng.choice(len(parameters), size=args.batches, replace=False))
    configure(args.work / "config_widths")

    import jax
    import jax.numpy as jnp

    model, analysis = cell(args.instrument)

    def one(vector):
        return analysis.log_likelihood_function(model.instance_from_vector(vector, xp=jnp))

    call = jax.jit(jax.vmap(one))
    sizes = (1, 2, 5, 10, 25, N_BATCH)

    def timed(size, batch):
        groups = batch.reshape(-1, size, batch.shape[1])
        begin = time.perf_counter()
        values = np.concatenate([np.asarray(call(group)) for group in groups])
        return time.perf_counter() - begin, values

    for size in sizes * 2:
        call(parameters[0][:size]).block_until_ready()
    seconds, difference = {size: [] for size in sizes}, 0.0
    for i, pick in enumerate(picks):
        reference = None
        for size in np.roll(sizes, i):
            taken, values = timed(int(size), parameters[pick])
            seconds[int(size)].append(taken)
            reference = values if reference is None else reference
            difference = max(difference, float(np.max(np.abs(values / reference - 1.0))))
    result = {
        "instrument": args.instrument,
        "seed": args.seed,
        "picked_batches": picks.tolist(),
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "ms_per_model_median": {
            str(s): 1e3 * float(np.median(v)) / N_BATCH for s, v in seconds.items()
        },
        "max_relative_difference": difference,
        "seconds_per_50_models": {str(s): v for s, v in seconds.items()},
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--step", choices=("fit", "collect", "replay", "widths", "worker"), required=True
    )
    parser.add_argument("--instrument", default="hst")
    parser.add_argument("--work", type=Path, required=True, help="folder of the search")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=12.0)
    parser.add_argument("--max-models", type=int, default=0)
    parser.add_argument("--arm", action="append", default=[])
    parser.add_argument("--batches", type=int, default=48)
    parser.add_argument("--prior-batches", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    steps = {
        "fit": fit,
        "collect": collect,
        "replay": replay,
        "widths": widths,
        "worker": worker,
    }
    steps[args.step](args)


if __name__ == "__main__":
    main()
