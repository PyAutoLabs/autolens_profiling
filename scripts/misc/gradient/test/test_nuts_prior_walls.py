"""``scripts/imaging/mge/nuts_prior_walls.py``: the sampler is blackjax's, and a divergence gets the right cause."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_mge = Path(__file__).resolve().parents[3] / "imaging" / "mge"
if str(_mge) not in sys.path:
    sys.path.insert(0, str(_mge))

import nuts_prior_walls as walls  # noqa: E402
import nuts_prior_walls_verdict as verdicts  # noqa: E402

jax = pytest.importorskip("jax")
blackjax = pytest.importorskip("blackjax")
af = pytest.importorskip("autofit")


@pytest.fixture(autouse=True)
def _fp64():
    jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize(
    "outside, log_likelihood, without, cause",
    [
        (True, 10.0, 3.0, "wall"),
        (True, -1e9, 2000.0, "wall_and_unstable"),
        (True, -np.inf, np.nan, "wall_and_unstable"),
        (False, -1e9, 2000.0, "inside"),
        (False, -np.inf, np.nan, "invalid_model"),
    ],
)
def test__cause_from(outside, log_likelihood, without, cause):
    assert cause == walls.cause_from(
        outside_box=outside, log_likelihood=log_likelihood, error_without_walls=without
    )


@pytest.mark.parametrize("inverse_mass", [None, np.array([0.02, 8.0])])
def test__sample__warm_up_is_the_one_of_window_adaptation(tmp_path, inverse_mass):
    def log_density(z):
        return -0.5 * jax.numpy.sum(jax.numpy.square(z / jax.numpy.array([0.1, 3.0])))

    kwargs = dict(seed=3, num_warmup=80, num_samples=5, inverse_mass=inverse_mass)
    record = walls.sample(log_density, [0.1, 1.0], **kwargs)

    _, key = jax.random.split(jax.random.PRNGKey(3))
    warmup = blackjax.window_adaptation(
        blackjax.nuts,
        log_density,
        target_acceptance_rate=0.8,
        initial_inverse_mass_matrix=inverse_mass,
    )
    (state, tuned), _ = warmup.run(key, jax.numpy.array([0.1, 1.0]), num_steps=80)

    np.testing.assert_allclose(record["position"][79], state.position, rtol=1e-8)
    np.testing.assert_allclose(record["step_size"][-1], tuned["step_size"], rtol=1e-8)
    np.testing.assert_allclose(record["inverse_mass"][-1], tuned["inverse_mass_matrix"], rtol=1e-8)

    # Stopping and going on again changes nothing.
    checkpoint = tmp_path / "checkpoint"
    start = [0.1, 1.0]
    assert walls.sample(log_density, start, checkpoint=checkpoint, max_seconds=0, **kwargs) is None
    resumed = walls.sample(log_density, start, checkpoint=checkpoint, **kwargs)
    np.testing.assert_array_equal(record["position"], resumed["position"])


def _causes(log_likelihood, start, arm="physical"):
    model = af.Collection(a=af.UniformPrior(-1.0, 1.0))
    space = walls.space_from(arm, model)
    log_posterior = walls.log_posterior_from(model, log_likelihood)
    record = walls.sample(
        lambda z: log_posterior(space.to_physical(z)) + space.log_det(z),
        space.from_physical(start),
        seed=0,
        num_warmup=60,
        num_samples=60,
    )
    rows = walls.divergences_from(record, model, space, log_likelihood)
    assert len(rows) == record["is_divergent"].sum()
    # The state blamed is the one which stopped the trajectory.
    assert all(row["energy_error"] > walls.DIVERGENCE_THRESHOLD for row in rows)
    return {row["cause"] for row in rows if not row["warmup"]}, record


def test__divergences_from__wall_through_the_peak():
    def log_likelihood(theta):
        return -0.5 * jax.numpy.sum(jax.numpy.square((theta - 1.0) / 0.1))

    assert _causes(log_likelihood, [0.9])[0] == {"wall"}
    assert _causes(log_likelihood, [0.9], arm="scaled")[0] == {"wall"}
    causes, record = _causes(log_likelihood, [0.9], arm="logit")
    assert causes == set()
    assert (record["position"][60:] != record["position"][60]).any()


def test__divergences_from__cliff_inside_the_box():
    def log_likelihood(theta):
        return -0.5 * theta[0] ** 2 - 1e6 * jax.numpy.maximum(theta[0] - 0.1, 0.0)

    assert "inside" in _causes(log_likelihood, [0.0])[0]


def test__space_from__round_trip():
    model = af.Collection(a=af.UniformPrior(-0.1, 0.1), b=af.GaussianPrior(0.0, 0.3))
    theta = np.array([0.03, 0.4])
    slopes = []
    for arm in walls.ARMS:
        space = walls.space_from(arm, model)
        z = space.from_physical(theta)
        np.testing.assert_allclose(space.to_physical(z), theta, rtol=1e-12)
        middle = space.from_physical([0.0, 0.0])
        slopes.append(np.diag(np.asarray(jax.jacobian(space.to_physical)(middle))))
    # At the middle of the box the scaled arm has the slope of the logit arm.
    np.testing.assert_allclose(slopes[1], slopes[2], rtol=1e-12)


def _chains(**changes):
    """Ten chains which answer no, no and yes, with ``changes`` to one kind of chain."""
    rng = np.random.default_rng(0)
    chains, draws = {}, {}
    for case, arm in [
        (c, a) for c in ("shipped", "cut") for a in walls.ARMS if (c, a) != ("shipped", "scaled")
    ]:
        for seed in verdicts.SEEDS:
            z = rng.normal(size=(2000, 8))
            if case == "cut":
                z[:, 0] = -np.abs(z[:, 0])
            stuck = case == "cut" and arm != "logit"
            chain = {
                "num_samples": 200,
                "divergent_samples": {**dict.fromkeys(walls.CAUSES, 0), "wall": 190 * stuck},
                "step_size": 0.02,
                "ess_min_per_1000_gradients": 1.0 if stuck else 10.0,
                "ess_bulk": [2000.0] * 8,
                "mean": z.mean(axis=0).tolist(),
                "sd": z.std(axis=0).tolist(),
            }
            chain.update(changes.get(f"{case}_{arm}", {}))
            chains[case, arm, seed], draws[case, arm, seed] = chain, z
    return chains, draws, 0.0


def _answers(**changes):
    verdict = verdicts.verdict_from(*_chains(**changes))
    return tuple(verdict[k] for k in ("walls_matter_when_shipped", "step_shrinks", "cure"))


def test__verdict_from():
    none = dict.fromkeys(walls.CAUSES, 0)
    assert _answers() == ("no", "no", "yes")
    assert _answers(shipped_physical={"divergent_samples": {**none, "wall": 2}})[0] == "yes"
    assert _answers(shipped_physical={"divergent_samples": {**none, "wall": 1}})[0] == "unclear"
    assert _answers(cut_physical={"step_size": 0.009})[1] == "yes"
    assert _answers(cut_logit={"divergent_samples": {**none, "inside": 10}})[2] == "no"
    assert _answers(cut_logit={"divergent_samples": {**none, "inside": 4}})[2] == "unclear"
    assert _answers(cut_logit={"ess_min_per_1000_gradients": 1.5})[2] == "unclear"
    assert _answers(cut_logit={"mean": [0.5] * 8})[2] == "no"


def test__verdict_from__missing_chain_is_unclear():
    chains, draws, limit = _chains()
    del chains["shipped", "logit", verdicts.SEEDS[1]]
    assert verdicts.verdict_from(chains, draws, limit)["cure"] == "unclear"


def test__physical_from__is_the_space_of_the_sampler():
    model = af.Collection(a=af.UniformPrior(-0.1, 0.05), b=af.GaussianPrior(0.0, 0.3))
    z = np.random.default_rng(1).normal(size=(5, 2))
    for arm in walls.ARMS:
        expected = np.asarray(jax.vmap(walls.space_from(arm, model).to_physical)(z))
        lower, upper = walls.limits_from(model)
        np.testing.assert_allclose(verdicts.physical_from(arm, z, lower, upper), expected)


def test__metric_from__is_the_same_physical_scale_in_every_arm():
    model = af.Collection(a=af.UniformPrior(-0.1, 0.05), b=af.GaussianPrior(0.0, 0.3))
    theta, sd = np.array([0.04, 0.2]), np.array([1e-5, 1e-3])
    for arm in walls.ARMS:
        space = walls.space_from(arm, model)
        z = space.from_physical(theta)
        step = np.sqrt(walls.metric_from(space, z, sd))
        moved = np.asarray(space.to_physical(z + step)) - theta
        np.testing.assert_allclose(moved, sd, rtol=1e-3)
