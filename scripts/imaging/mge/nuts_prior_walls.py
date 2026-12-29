"""
Do BlackJAX NUTS trajectories diverge on the walls of a uniform prior, on the MGE imaging likelihood?

``af.BlackJAXNUTS`` samples the physical log posterior, which is ``-inf`` outside a uniform or truncated
prior. This script runs the same NUTS kernel and window adaptation (``blackjax`` 1.7, diagonal metric,
target acceptance 0.8), keeps what the library search throws away (the warm-up record and the two ends of
every trajectory) and gives each divergent trajectory a cause from the state it stopped at.

Three arms share one log posterior and its gradient:

* ``physical``: steps in the parameters themselves, as the library does;
* ``logit``: steps in ``af.BijectorLogit``'s unconstrained space, with its log-Jacobian;
* ``scaled``: steps in parameters divided by a quarter of the box width. That is the logit's slope at the
  middle of the box, with the walls kept, so it separates the change of scale from the loss of the walls.

The plan, rule and answer are in ``wiki/research/adaptation_nuts_prior_walls.md``. Run::

    python scripts/imaging/mge/nuts_prior_walls.py toy --output toy.json
    python scripts/imaging/mge/nuts_prior_walls.py run --instrument euclid --case shipped --arm physical \\
        --seed 0 --start start.json --work <scratch directory>
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np


def _profiling_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "ruff.toml").exists():
            return parent
    raise RuntimeError("autolens_profiling root (ruff.toml) not found")


for _path in (_profiling_root(), _profiling_root() / "scripts" / "misc"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

#: ``blackjax.nuts``'s limit on the energy error of a trajectory.
DIVERGENCE_THRESHOLD = 1000.0
ARMS = ("physical", "logit", "scaled")
#: The causes a divergent trajectory can have, see ``cause_from``.
CAUSES = ("wall", "wall_and_unstable", "invalid_model", "inside")


# --- the three spaces -------------------------------------------------------------------------------


class Space(NamedTuple):
    """The coordinates ``z`` an arm steps in: ``theta = to_physical(z)``."""

    to_physical: object
    from_physical: object
    log_det: object


def space_from(arm: str, model) -> Space:
    import jax.numpy as jnp
    from autofit.non_linear.bijector import BijectorLogit

    if arm == "physical":
        return Space(lambda z: z, np.asarray, lambda z: 0.0)
    if arm == "logit":
        bijector = BijectorLogit().from_model(model)
        return Space(
            lambda z: bijector.inverse(z, xp=jnp),
            lambda theta: np.asarray(bijector.forward(np.asarray(theta))),
            lambda z: bijector.log_det_jacobian(z, xp=jnp),
        )
    if arm == "scaled":
        lower, upper = limits_from(model)
        width = upper - lower
        scale = np.where(np.isfinite(width), width / 4.0, 1.0)
        return Space(lambda z: z * scale, lambda theta: np.asarray(theta) / scale, lambda z: 0.0)
    raise ValueError(f"unknown arm {arm!r}")


def metric_from(space: Space, z, physical_sd):
    """The diagonal inverse mass in an arm's space for standard deviations given in physical parameters."""
    import jax

    slope = np.diag(np.asarray(jax.jacobian(space.to_physical)(np.asarray(z, dtype=float))))
    return np.square(np.asarray(physical_sd) / slope)


def limits_from(model):
    priors = model.priors_ordered_by_id
    return (
        np.array([float(prior.lower_limit) for prior in priors]),
        np.array([float(prior.upper_limit) for prior in priors]),
    )


# --- why a trajectory diverged ----------------------------------------------------------------------


def cause_from(*, outside_box: bool, log_likelihood: float, error_without_walls: float) -> str:
    """The cause of one divergent trajectory, from the state it stopped at.

    ``error_without_walls`` is the energy error at that state with the ``-inf`` of the prior box taken
    away, so the likelihood and the shape of the priors carry on past the wall.

    * ``wall``: the state is outside the box, and without the wall the step would have been fine;
    * ``wall_and_unstable``: it is outside the box, but would have diverged there without a wall too;
    * ``invalid_model``: it is inside the box and the likelihood is not finite;
    * ``inside``: it is inside the box with a finite likelihood, so the steps were too long for the shape
      of the posterior (a kink, a bend, a narrow direction).
    """
    fine = np.isfinite(error_without_walls) and error_without_walls <= DIVERGENCE_THRESHOLD
    if outside_box:
        return "wall" if fine else "wall_and_unstable"
    return "inside" if np.isfinite(log_likelihood) else "invalid_model"


def log_prior_without_walls(model, theta) -> float:
    """The log prior with no box: a uniform prior is flat, a truncated Gaussian is its Gaussian."""
    total = 0.0
    for prior, value in zip(model.priors_ordered_by_id, theta):
        if hasattr(prior, "sigma"):
            total += -0.5 * ((float(value) - float(prior.mean)) / float(prior.sigma)) ** 2
    return total


def divergences_from(record: dict, model, space: Space, log_likelihood) -> list[dict]:
    """One row for each divergent trajectory of ``record`` (see ``sample``)."""
    lower, upper = limits_from(model)
    rows = []

    def energy(z, momentum, inverse_mass, *, walls: bool, log_density=None):
        kinetic = 0.5 * float(np.sum(np.square(momentum) * inverse_mass))
        if walls:
            return kinetic - float(log_density)
        theta = np.asarray(space.to_physical(z))
        log_posterior = float(log_likelihood(theta)) + log_prior_without_walls(model, theta)
        return kinetic - log_posterior - float(space.log_det(z))

    for i in np.flatnonzero(record["is_divergent"]):
        inverse_mass = record["inverse_mass"][i]
        start = (record["start"][i], record["momentum"][i], inverse_mass)
        initial = energy(*start, walls=True, log_density=record["start_log_density"][i])
        ends = []
        for side in ("left", "right"):
            end = (record[f"{side}_position"][i], record[f"{side}_momentum"][i], inverse_mass)
            error = energy(*end, walls=True, log_density=record[f"{side}_log_density"][i]) - initial
            ends.append((np.inf if np.isnan(error) else error, end))
        error, end = max(ends, key=lambda pair: pair[0])
        theta = np.asarray(space.to_physical(end[0]))
        outside = (theta < lower) | (theta > upper)
        value = float(log_likelihood(theta))
        without = energy(*end, walls=False) - energy(*start, walls=False)
        rows.append(
            {
                "draw": int(i),
                "warmup": bool(record["is_warmup"][i]),
                "cause": cause_from(
                    outside_box=bool(outside.any()),
                    log_likelihood=value,
                    error_without_walls=without,
                ),
                "energy_error": float(error),
                "energy_error_without_walls": float(without),
                "parameters_outside": np.flatnonzero(outside).tolist(),
                "steps": int(record["num_steps"][i]),
                "step_size": float(record["step_size"][i]),
                "theta": theta.tolist(),
            }
        )
    return rows


# --- the sampler ------------------------------------------------------------------------------------


def sample(
    log_density,
    start,
    *,
    seed: int,
    num_warmup: int,
    num_samples: int,
    max_num_doublings: int = 10,
    inverse_mass=None,
    checkpoint: Path | None = None,
    max_seconds: float = np.inf,
):
    """``blackjax.window_adaptation`` then NUTS, one chain, as ``af.BlackJAXNUTS`` runs them.

    Written as a Python loop over compiled draws so it can stop after ``max_seconds`` and go on from
    ``checkpoint`` later. ``inverse_mass`` is the diagonal metric the warm-up starts from, the identity if
    ``None`` (``af.BlackJAXNUTS``'s ``inverse_mass_matrix``). It returns ``None`` when it stopped early. The warm-up is the one of
    ``window_adaptation`` (``test_nuts_prior_walls.py`` compares them draw by draw).
    """
    import blackjax
    import jax
    import jax.numpy as jnp
    from blackjax.adaptation.metric_recipes import lookup_recipe
    from blackjax.adaptation.staged_adaptation import _make_engine, build_schedule

    kernel = blackjax.nuts.build_kernel()
    core = lookup_recipe("welford_diag").build_core(
        imm_shrinkage_to_previous=0.0, initial_inverse_mass_matrix=inverse_mass
    )
    adapt_init, adapt_step, adapt_final = _make_engine(core, target_acceptance_rate=0.8)

    @jax.jit
    def draw(key, state, step_size, inverse_mass):
        return kernel(key, state, log_density, step_size, inverse_mass, max_num_doublings)

    adapt_step = jax.jit(adapt_step)
    sample_key, warmup_key = jax.random.split(jax.random.PRNGKey(seed))
    keys = np.concatenate(
        [jax.random.split(warmup_key, num_warmup), jax.random.split(sample_key, num_samples)]
    )
    schedule = build_schedule(num_warmup)

    if checkpoint is not None and checkpoint.exists():
        i, state, adaptation, tuned, rows, seconds = pickle.loads(checkpoint.read_bytes())
    else:
        position = jnp.asarray(start, dtype=float)
        state = blackjax.nuts.init(position, log_density)
        adaptation = adapt_init(position, 1.0)
        i, tuned, rows, seconds = 0, None, [], 0.0

    begin = time.perf_counter()
    while i < num_warmup + num_samples:
        warmup = i < num_warmup
        if not warmup and tuned is None:
            tuned = adapt_final(adaptation)
        step_size, inverse_mass = (
            (adaptation.step_size, adaptation.inverse_mass_matrix) if warmup else tuned
        )
        new, info = draw(keys[i], state, step_size, inverse_mass)
        left, right = info.trajectory_leftmost_state, info.trajectory_rightmost_state
        rows.append(
            jax.tree_util.tree_map(
                np.asarray,
                {
                    "is_warmup": warmup,
                    "position": new.position,
                    "log_density": new.logdensity,
                    "start": state.position,
                    "start_log_density": state.logdensity,
                    "momentum": info.momentum,
                    "step_size": step_size,
                    "inverse_mass": inverse_mass,
                    "acceptance": info.acceptance_rate,
                    "num_steps": info.num_integration_steps,
                    "is_divergent": info.is_divergent,
                    "left_position": left.position,
                    "left_momentum": left.momentum,
                    "left_log_density": left.logdensity,
                    "right_position": right.position,
                    "right_momentum": right.momentum,
                    "right_log_density": right.logdensity,
                },
            )
        )
        if warmup:
            adaptation = adapt_step(
                adaptation, schedule[i], new.position, new.logdensity_grad, info.acceptance_rate, i
            )
        state = new
        i += 1
        if checkpoint is not None and i % 50 == 0:
            gradients = sum(int(row["num_steps"]) for row in rows)
            diverged = sum(bool(row["is_divergent"]) for row in rows)
            elapsed = time.perf_counter() - begin
            print(
                f"draw {i}: {gradients} gradients, {diverged} diverged, {elapsed:.0f} s", flush=True
            )
        if time.perf_counter() - begin > max_seconds and i < num_warmup + num_samples:
            if checkpoint is not None:
                seconds += time.perf_counter() - begin
                saved = jax.tree_util.tree_map(np.asarray, (state, adaptation, tuned))
                checkpoint.write_bytes(pickle.dumps((i, *saved, rows, seconds)))
            print(f"stopped at draw {i}, {sum(int(r['num_steps']) for r in rows)} gradients")
            return None

    record = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    record["seconds"] = seconds + time.perf_counter() - begin
    return record


def summary_from(record: dict, model, space: Space, log_likelihood) -> dict:
    """The numbers the note quotes, for one chain."""
    import jax
    from blackjax.diagnostics import ess_bulk, rhat

    theta = np.asarray(jax.vmap(space.to_physical)(record["position"]))
    warmup = record["is_warmup"]
    kept = theta[~warmup]
    ess = np.asarray(ess_bulk(kept[None]))
    steps = int(record["num_steps"][~warmup].sum())
    rows = divergences_from(record, model, space, log_likelihood)
    lower, upper = limits_from(model)

    def count(in_warmup: bool) -> dict:
        found = [row["cause"] for row in rows if row["warmup"] is in_warmup]
        return {cause: found.count(cause) for cause in CAUSES}

    with np.errstate(invalid="ignore"):
        sigma = kept.std(axis=0)
        distance = np.minimum(kept.mean(axis=0) - lower, upper - kept.mean(axis=0)) / sigma
    return {
        "num_warmup": int(warmup.sum()),
        "num_samples": int((~warmup).sum()),
        "divergent_warmup": count(True),
        "divergent_samples": count(False),
        "step_size": float(record["step_size"][-1]),
        "inverse_mass": record["inverse_mass"][-1].tolist(),
        "acceptance": float(record["acceptance"][~warmup].mean()),
        "gradients_warmup": int(record["num_steps"][warmup].sum()),
        "gradients_samples": steps,
        "steps_per_draw": steps / int((~warmup).sum()),
        "ess_bulk": ess.tolist(),
        "ess_min": float(ess.min()),
        "ess_min_per_1000_gradients": 1000.0 * float(ess.min()) / steps,
        "split_rhat_max": float(np.asarray(rhat(kept[None])).max()),
        "mean": kept.mean(axis=0).tolist(),
        "sd": sigma.tolist(),
        "nearest_wall_in_sd": [float(d) if np.isfinite(d) else None for d in distance],
        "log_density_best": float(record["log_density"][~warmup].max()),
        "seconds": float(record["seconds"]),
        "divergences": rows,
    }


# --- the known answer -------------------------------------------------------------------------------

TOY_SIGMA = (0.01, 0.01, 0.02, 0.05)
#: Mean of each Gaussian. The box is [-1, 1] in every parameter, so the first one is cut at its mean, the
#: second is pushed against its wall from 2 sigma outside, and the last two never see a wall.
TOY_MEAN = (1.0, 1.02, 0.1, 0.0)


def toy():
    import autofit as af
    import jax.numpy as jnp

    model = af.Collection(**{f"p{i}": af.UniformPrior(-1.0, 1.0) for i in range(len(TOY_MEAN))})
    mean, sigma = np.array(TOY_MEAN), np.array(TOY_SIGMA)

    def log_likelihood(theta):
        return -0.5 * jnp.sum(jnp.square((theta - mean) / sigma))

    return model, log_likelihood


def log_posterior_from(model, log_likelihood):
    import jax.numpy as jnp

    lower, upper = limits_from(model)

    def log_posterior(theta):
        inside = jnp.all((theta >= lower) & (theta <= upper))
        return jnp.where(inside, log_likelihood(theta), -jnp.inf)

    return log_posterior


def run_toy(arm: str, seed: int, num_warmup: int, num_samples: int) -> dict:
    """One chain on the toy, with the distance of its means from the known ones in standard errors."""
    from scipy.stats import truncnorm

    model, log_likelihood = toy()
    space = space_from(arm, model)
    log_posterior = log_posterior_from(model, log_likelihood)
    record = sample(
        lambda z: log_posterior(space.to_physical(z)) + space.log_det(z),
        space.from_physical([0.99, 0.995, 0.1, 0.0]),
        seed=seed,
        num_warmup=num_warmup,
        num_samples=num_samples,
    )
    summary = summary_from(record, model, space, log_likelihood)
    mean, sigma = np.array(TOY_MEAN), np.array(TOY_SIGMA)
    truth = truncnorm((-1 - mean) / sigma, (1 - mean) / sigma, loc=mean, scale=sigma)
    error = truth.std() / np.sqrt(np.array(summary["ess_bulk"]))
    summary["true_mean"] = truth.mean().tolist()
    summary["true_sd"] = truth.std().tolist()
    summary["mean_error_in_standard_errors"] = (
        (np.array(summary["mean"]) - truth.mean()) / error
    ).tolist()
    summary["sd_ratio"] = (np.array(summary["sd"]) / truth.std()).tolist()
    return summary


# --- the lens ---------------------------------------------------------------------------------------


def lens(instrument: str, upper_limit: float | None = None):
    """The model, log posterior and log likelihood of the ``imaging/mge`` cell.

    ``upper_limit`` moves the upper wall of the lens light's first centre parameter.
    """
    import autofit as af
    import autolens as al
    from autofit.non_linear.fitness import Fitness
    from cell_builders.imaging_mge import build_analysis, build_model, prepare_dataset
    from simulators.imaging import INSTRUMENTS

    from _profile_cli import auto_simulate_if_missing

    root = _profiling_root()
    path = root / "dataset" / "imaging" / instrument
    auto_simulate_if_missing(
        path, dataset_type="imaging", instrument=instrument, workspace_root=root
    )
    dataset = al.Imaging.from_fits(
        data_path=path / "data.fits",
        psf_path=path / "psf.fits",
        noise_map_path=path / "noise_map.fits",
        pixel_scales=INSTRUMENTS[instrument]["pixel_scale"],
    )
    model = build_model()
    if upper_limit is not None:
        old = model.priors_ordered_by_id[0]
        new = af.UniformPrior(old.lower_limit, upper_limit, id_=old.id)
        model = model.mapper_from_prior_arguments(
            {**{prior: prior for prior in model.priors_ordered_by_id}, old: new}
        )
    analysis = build_analysis(prepare_dataset(dataset))

    def fitness(is_log_likelihood):
        return Fitness(
            model=model,
            analysis=analysis,
            paths=None,
            fom_is_log_likelihood=is_log_likelihood,
            resample_figure_of_merit=-np.inf,
        ).objective("scalar")

    return model, fitness(False), fitness(True)


def run_lens(args) -> dict | None:
    """One chain on the lens; ``None`` if it has to go on in another call."""
    model, log_posterior, log_likelihood = lens(args.instrument, args.upper_limit)
    space = space_from(args.arm, model)
    given = json.loads(Path(args.start).read_text())
    start = given["start"]
    metric = None
    if args.metric == "laplace":
        metric = metric_from(space, space.from_physical(start), given["laplace_sd"])
    label = f"{args.instrument}_{args.case}_{args.arm}_seed{args.seed}"
    args.work.mkdir(parents=True, exist_ok=True)
    record = sample(
        lambda z: log_posterior(space.to_physical(z)) + space.log_det(z),
        space.from_physical(start),
        seed=args.seed,
        num_warmup=args.num_warmup,
        num_samples=args.num_samples,
        inverse_mass=metric,
        checkpoint=args.work / f"{label}.checkpoint",
        max_seconds=args.max_seconds,
    )
    if record is None:
        return None
    np.savez_compressed(args.work / f"{label}.npz", **record)
    summary = summary_from(record, model, space, log_likelihood)
    summary.update(start=start, metric=args.metric, upper_limit=args.upper_limit)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("toy", "run"))
    parser.add_argument("--instrument", default="euclid")
    parser.add_argument("--case", default="shipped", help="a name for the output only")
    parser.add_argument("--arm", choices=ARMS, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--num-warmup", type=int, default=300)
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument(
        "--upper-limit", type=float, help="the upper wall of the lens light's first centre"
    )
    parser.add_argument(
        "--start",
        help="a JSON file with the physical 'start', and 'laplace_sd' for --metric laplace",
    )
    parser.add_argument(
        "--metric",
        choices=("identity", "laplace"),
        default="identity",
        help="what the warm-up starts from; 'laplace' is the same physical scales in every arm",
    )
    parser.add_argument("--max-seconds", type=float, default=780.0, help="stop, to resume later")
    parser.add_argument("--work", type=Path, default=Path("output") / "nuts_prior_walls")
    parser.add_argument("--output", type=Path, help="a directory for the summary JSON files")
    args = parser.parse_args()

    if os.environ.get("AUTOLENS_PROFILING_SMOKE") == "1":
        print(f"[smoke] {Path(__file__).name}: imports + module setup OK; exiting.")
        return

    import blackjax
    import jax

    jax.config.update("jax_enable_x64", True)
    output = args.output or args.work
    output.mkdir(parents=True, exist_ok=True)
    deadline = time.perf_counter() + args.max_seconds
    arms, seeds = args.arm or ARMS, args.seed or (0, 1)
    for arm in arms:
        for seed in seeds:
            args.arm, args.seed = arm, seed
            args.max_seconds = deadline - time.perf_counter()
            name = "toy" if args.what == "toy" else f"{args.instrument}_{args.case}"
            path = output / f"{name}_{arm}_seed{seed}.json"
            if path.exists():
                print(f"{path.name} exists, skipped")
                continue
            if args.max_seconds <= 0:
                raise SystemExit("out of time; run the same command again to go on")
            if args.what == "toy":
                summary = run_toy(arm, seed, args.num_warmup, args.num_samples)
            else:
                summary = run_lens(args)
                if summary is None:
                    raise SystemExit("out of time; run the same command again to go on")
            header = {
                "case": name,
                "arm": arm,
                "seed": seed,
                "jax": jax.__version__,
                "blackjax": blackjax.__version__,
            }
            path.write_text(json.dumps({**header, **summary}, indent=1) + "\n")
            shown = {k: v for k, v in summary.items() if k != "divergences"}
            print(name, arm, seed, json.dumps(shown), flush=True)


if __name__ == "__main__":
    main()
