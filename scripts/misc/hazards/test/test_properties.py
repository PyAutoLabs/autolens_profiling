"""The six likelihood checks (autolens_profiling#570) on toy likelihoods, each told apart."""

from __future__ import annotations

import copy
import dataclasses
import json

import numpy as np
import pytest
from hazards import properties as pr
from hazards import property_cell
from hazards.properties import Likelihood, Mock, Parameters, pw

NAMES = ("a", "b", "c")
PARAMETERS = Parameters(
    names=NAMES,
    limits=((0.0, 1.0),) * 3,
    widths=(0.3413,) * 3,
    from_unit=lambda u: np.asarray(u, dtype=float),
)
THETA = np.array([0.5, 0.4, 0.6])


class Rejected(Exception):
    pass


def quadratic(x):
    return float(-0.5 * np.sum(((np.asarray(x) - 0.45) / 0.1) ** 2))


def jumping(x):
    return quadratic(x) + (0.2 if x[0] + x[1] + x[2] > THETA.sum() + 1e-9 else 0.0)


def kinked(x):
    return quadratic(x) - 20.0 * abs(x[0] - THETA[0])


def noisy(x):
    """Repeatable noise: each model has its own random offset."""
    seed = list(np.asarray(x, dtype=float).tobytes())
    return quadratic(x) + 0.02 * float(np.random.default_rng(seed).normal())


def flat(x):
    return -3.0


def nan_region(x):
    return float("nan") if x[0] > THETA[0] + 1e-7 else quadratic(x)


def rejecting(x):
    if x[0] > THETA[0] + 1e-7:
        raise Rejected("outside the domain")
    return quadratic(x)


def raising(x):
    if x[0] > THETA[0] + 1e-7:
        raise np.linalg.LinAlgError("not positive definite")
    return quadratic(x)


def wrapping(x):
    """An error dressed up as a rejection, as the NumPy analyses do."""
    try:
        return raising(x)
    except np.linalg.LinAlgError as exc:
        raise Rejected from exc


def likelihood(f, **kwargs):
    return Likelihood(call=f, rejection_types=(Rejected,), **kwargs)


def smooth_of(f, **kwargs):
    return pr.smoothness(likelihood(f, **kwargs), PARAMETERS, THETA, point="p")


def classes(probe):
    return {s["class"] for s in probe["details"]["slices"]}


@pytest.fixture
def agreed(monkeypatch):
    """Every tolerance agreed for every likelihood: the only change a human makes."""
    agree_all(monkeypatch)


def agree_all(monkeypatch):
    for row in pw.TOLERANCES.values():
        monkeypatch.setitem(row, "agreed", True)
        monkeypatch.setitem(row, "agreed_for", "all")
        monkeypatch.setitem(row, "agreed_on", "2026-12-22")
        monkeypatch.setitem(row, "ruling", "a test")


@pytest.fixture
def unagreed(monkeypatch):
    """The table before any ruling."""
    for tid, row in pw.TOLERANCES.items():
        old = {k: row[k] for k in ("value", "unit", "reason")}
        monkeypatch.setitem(pw.TOLERANCES, tid, {**old, "agreed": False})


# ---- each toy told apart --------------------------------------------------------------------


@pytest.mark.parametrize(
    "f, expected",
    [
        (quadratic, {"smooth"}),
        (jumping, {"jump"}),
        (kinked, {"kink"}),
        (flat, {"flat"}),
        (nan_region, {"broken"}),
        (raising, {"broken"}),
        (wrapping, {"broken"}),
        (rejecting, {"interrupted"}),
    ],
)
def test_every_slice_of_a_toy_is_told_apart(f, expected):
    assert classes(smooth_of(f)) == expected


def test_noise_shows_as_rough_in_the_window_where_it_dominates():
    probe = smooth_of(noisy)
    assert {s["class"] for s in probe["details"]["slices"] if s["window"] == "narrow"} == {"rough"}


@pytest.mark.parametrize(
    "f, smoothness, prior",
    [
        (quadratic, "passed", "passed"),
        (jumping, "failed", "passed"),
        (kinked, "failed", "passed"),
        (noisy, "failed", "passed"),
        (flat, "failed", "passed"),
        (nan_region, "failed", "failed"),
        (raising, "failed", "failed"),
        (wrapping, "failed", "failed"),
        (rejecting, "inconclusive", "passed"),
    ],
)
def test_verdicts_once_the_tolerances_are_agreed(agreed, f, smoothness, prior):
    assert smooth_of(f)["status"] == smoothness
    assert pr.prior_finite(likelihood(f), PARAMETERS)["status"] == prior


@pytest.mark.parametrize("f", [quadratic, jumping, kinked, noisy, flat])
def test_an_unagreed_tolerance_is_inconclusive_and_still_reports_the_value(unagreed, f):
    probe = smooth_of(f)
    assert probe["status"] == "inconclusive"
    assert "Not yet agreed: irregularity_v1" in probe["reason"]
    assert probe["value"] is not None and probe["threshold_id"] == "irregularity_v1"
    assert ("would pass" in probe["reason"]) == (f is quadratic)


@pytest.mark.parametrize("f, kind", [(nan_region, "nan"), (raising, "exceptions")])
def test_a_numerical_failure_decides_without_any_tolerance(unagreed, f, kind):
    assert not any(row["agreed"] for row in pw.TOLERANCES.values())
    for probe in (smooth_of(f), pr.prior_finite(likelihood(f), PARAMETERS)):
        assert probe["status"] == "failed" and "tolerance" not in probe
        assert probe["counts"][kind] == probe["counts"]["failures"] > 0
        assert probe["counts"]["rejected"] == 0


@pytest.mark.parametrize(
    "f, expected",
    [
        (quadratic, {"smooth": 3}),
        (jumping, {"jump": 3}),
        (kinked, {"rough": 3}),
        (noisy, {"rough": 3}),
        (flat, {"flat": 3}),
        (nan_region, {}),
        (raising, {}),
        (rejecting, {}),
    ],
)
def test_each_assessed_direction_is_counted_once(f, expected):
    """A failed or rejected model leaves its direction unassessed, and the reason says so."""
    probe = smooth_of(f)
    counts = {k: n for k, n in probe["counts"].items() if k.startswith("directions_")}
    assert counts == {
        f"directions_{c}": expected.get(c, 0) for c in ("smooth", "jump", "rough", "flat")
    }
    assert ("rough direction" in probe["reason"]) == (f is kinked)
    if f is rejecting:
        assert "Directions not assessed: 3 of 3" in probe["reason"]


@pytest.mark.parametrize(
    "classes, expected",
    [
        (("smooth", "flat"), "flat"),
        (("flat", "kink"), "rough"),
        (("spike", "jump"), "jump"),
        (("broken", "jump"), "jump"),
        (("interrupted", "rough"), "rough"),
        (("unresolved", "smooth"), None),
        (("broken", "flat"), None),
    ],
)
def test_the_most_serious_slice_decides_a_direction(classes, expected):
    assert pw.direction_class(classes) == pw.direction_class(classes[::-1]) == expected


# ---- slices ---------------------------------------------------------------------------------

T = np.linspace(-1.0, 1.0, 41)


def _class(values):
    return pw.slice_class([float(v) for v in values], 0, 0)


@pytest.mark.parametrize("at", [-0.51, -0.5, 0.0, 0.013, 0.42])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_jump_and_a_kink_are_located_and_told_apart(at, sign):
    curve = np.exp(-(T**2)) + 0.5 * T
    jump = _class(curve + sign * 0.1 * (T > at))
    kink = _class(curve + sign * 0.8 * np.abs(T - at))
    assert jump["class"] == "jump" and kink["class"] == "kink"
    [found] = jump["breaks"]
    assert found["size"] == pytest.approx(0.1, rel=0.05)
    assert T[found["after_point"]] <= at + 1e-12 and T[found["after_point"] + 1] > at - 1e-12


def test_a_narrow_dip_is_a_spike_and_not_called_a_jump():
    """A logarithmic dip, as where a critical curve crosses an image of a point source."""
    assert _class(np.log(np.abs(T - 0.013)) - T**2)["class"] == "spike"


def test_a_break_at_the_end_of_a_slice_is_a_spike():
    assert _class(T + 0.5 * (T > 0.88))["class"] == "spike"


def test_a_curve_too_fine_for_the_spacing_is_unresolved_not_rough():
    assert _class(np.sin(12.0 * T))["class"] == "unresolved"
    assert _class(np.random.default_rng(1).normal(size=41))["class"] == "rough"


def test_rounding_noise_is_not_roughness():
    noise = np.random.default_rng(2).normal(size=41) * 1.0e-12
    probe = _class(1.0e4 + 1.0e-9 * T + noise)
    assert probe["class"] in ("smooth", "flat")
    assert probe["irregularity"] == 0.0


# ---- counting -------------------------------------------------------------------------------


def test_a_rejected_model_is_never_a_failure():
    probe = pr.prior_finite(likelihood(rejecting), PARAMETERS)
    assert probe["counts"]["failures"] == 0 and probe["counts"]["rejected"] > 50
    assert probe["counts"]["evaluations"] == 256 and probe["value"] == 0.0
    assert "not counted as failures" in probe["reason"]


def test_a_rejection_is_an_assertion_or_a_declared_exception_type_and_nothing_else():
    declined = likelihood(quadratic, accepts=lambda x: x[0] < 0.5)
    assert declined.evaluate([0.6, 0, 0]).kind == pr.REJECTED
    assert declined.evaluate([0.4, 0, 0]).kind == pr.VALUE
    x = THETA + 0.1
    assert likelihood(rejecting).evaluate(x).kind == pr.REJECTED
    assert Likelihood(call=rejecting).evaluate(x).kind == pr.EXCEPTION
    wrapped = likelihood(wrapping).evaluate(x)
    assert wrapped.kind == pr.EXCEPTION and "LinAlgError" in wrapped.message
    for bad, kind in ((np.nan, pr.NAN), (np.inf, pr.INFINITE), (-np.inf, pr.INFINITE)):
        assert likelihood(lambda _, bad=bad: bad).evaluate(x).kind == kind


def test_a_likelihood_that_rejects_everything_is_inconclusive():
    probe = pr.prior_finite(likelihood(quadratic, accepts=lambda x: False), PARAMETERS)
    assert probe["status"] == "inconclusive" and "were rejected" in probe["reason"]


def test_a_batch_that_raises_is_asked_again_one_model_at_a_time():
    def batch(xs):
        return np.array([raising(x) for x in xs])

    alone = pr.prior_finite(likelihood(raising), PARAMETERS)
    batched = pr.prior_finite(likelihood(raising, batch=batch), PARAMETERS)
    assert alone["counts"] == batched["counts"]


# ---- repeatability --------------------------------------------------------------------------


def batch_of(f):
    return lambda xs: np.array([f(x) for x in xs])


def test_an_exact_repeat_passes_without_an_agreed_tolerance():
    f = likelihood(quadratic, batch=batch_of(quadratic), fresh=lambda: quadratic)
    probe = pr.repeatability(f, PARAMETERS, THETA, point="p")
    assert probe["status"] == "passed" and probe["value"] == 0.0
    assert probe["counts"]["evaluations"] == 30
    assert probe["details"]["routes"] == [
        "a second call",
        "a fresh compile",
        "a batch",
        "a reversed batch",
    ]


def test_a_small_batch_difference_needs_the_tolerance(agreed):
    for shift, status in ((1e-9, "passed"), (1e-3, "failed")):
        f = likelihood(quadratic, batch=batch_of(lambda x, s=shift: quadratic(x) + s))
        probe = pr.repeatability(f, PARAMETERS, THETA, point="p")
        assert probe["status"] == status and probe["value"] == pytest.approx(shift, rel=1e-3)


def test_a_value_alone_but_none_in_a_batch_fails():
    f = likelihood(quadratic, batch=lambda xs: np.full(len(xs), np.nan))
    probe = pr.repeatability(f, PARAMETERS, THETA, point="p")
    assert probe["status"] == "failed" and probe["details"]["disagreements"] == 12


def test_a_likelihood_that_remembers_its_last_model_does_not_repeat(agreed):
    last = [0.0]

    def warm(x):
        value = quadratic(x) + 1e-3 * last[0]
        last[0] = float(x[0])
        return value

    assert pr.repeatability(likelihood(warm), PARAMETERS, THETA, point="p")["status"] == "failed"


# ---- limits, mocks, local shape ---------------------------------------------------------------


def test_parameter_limits_tries_each_limit_and_just_inside():
    edge = likelihood(lambda x: float("nan") if min(x) <= 0 else float(np.sum(np.log(x))))
    probe = pr.parameter_limits(edge, PARAMETERS, THETA, point="p")
    assert probe["counts"]["evaluations"] == 12
    bad = [(r["side"], r["where"]) for r in probe["details"]["limits"] if r["outcome"] != "value"]
    assert bad == [("lower", "at")] * 3 and probe["status"] == "failed"
    assert (
        pr.parameter_limits(likelihood(quadratic), PARAMETERS, THETA, point="p")["status"]
        == "passed"
    )


def test_parameter_limits_is_unsupported_without_limits():
    free = Parameters(NAMES, ((-np.inf, np.inf),) * 3, (1.0,) * 3, PARAMETERS.from_unit)
    probe = pr.parameter_limits(likelihood(quadratic), free, THETA, point="p")
    assert probe["status"] == "unsupported" and "counts" not in probe


def gaussian_mock(factor=1.0, n=50):
    def realise(i):
        noise = np.random.default_rng(i).normal(size=n)
        chi_squared = factor * float(noise @ noise)
        return lambda: -0.5 * chi_squared, lambda: chi_squared

    return Mock(realise=realise, expected=n, description="n unit normals")


def test_mock_truth_reports_bias_and_scatter_with_errors(agreed):
    good = pr.mock_truth(likelihood(quadratic), gaussian_mock(), point="p")
    biased = pr.mock_truth(likelihood(quadratic), gaussian_mock(1.5), point="p")
    assert good["status"] == "passed" and biased["status"] == "failed"
    assert biased["value"] == pytest.approx(0.5, abs=3 * biased["uncertainty"])
    assert good["counts"]["evaluations"] == 32
    details = good["details"]
    assert details["scatter"] == pytest.approx(
        details["gaussian_noise_scatter"], abs=4 * details["scatter_uncertainty"]
    )


def test_mock_truth_failures_and_missing_simulators():
    broken = Mock(lambda i: (lambda: float("nan"), lambda: 1.0), 1.0, "nan")
    assert pr.mock_truth(likelihood(quadratic), broken, point="p")["status"] == "failed"
    assert pr.mock_truth(likelihood(quadratic), None, point="p")["status"] == "unsupported"
    no_data = Mock(lambda i: 1 / 0, 1.0, "no data")
    assert pr.mock_truth(likelihood(quadratic), no_data, point="p")["status"] == "not_measured"


def shape_of(f, backend="jax", gradient=None, smooth=None):
    return pr.local_shape(
        likelihood(f, gradient=gradient),
        PARAMETERS,
        THETA,
        point="p",
        smooth=smooth or smooth_of(quadratic),
        backend=backend,
    )


def curved(*widths):
    """The gradient of a Gaussian with these widths."""
    return lambda x: -(np.asarray(x) - 0.45) / np.array(widths) ** 2


def test_local_shape_finds_the_least_constrained_parameter(agreed):
    probe = shape_of(quadratic, gradient=curved(0.1, 1.0, 0.1))
    assert probe["value"] == pytest.approx(100.0, rel=1e-6)
    assert probe["details"]["softest_parameter"] == "b"
    assert probe["counts"]["evaluations"] == 6


@pytest.mark.parametrize("widths, ratio", [((0.1, 1.0, 0.1), 1e2), ((1e-3, 10.0, 0.1), 1e8)])
def test_local_shape_reports_the_ratio_and_never_passes_or_fails_on_it(agreed, widths, ratio):
    probe = shape_of(quadratic, gradient=curved(*widths))
    assert probe["value"] == pytest.approx(ratio, rel=1e-3) and "condition_v1" not in pw.TOLERANCES
    assert probe["status"] == "inconclusive" and "tolerance" not in probe
    assert "neither passes nor fails" in probe["reason"] and "b" in probe["reason"]


def test_local_shape_off_a_peak_or_with_a_bad_gradient(agreed):
    saddle = shape_of(quadratic, gradient=lambda x: np.array([1.0, -1.0, -1.0]) * x)
    assert saddle["status"] == "inconclusive" and saddle["value"] is None
    crooked = shape_of(quadratic, gradient=lambda x: -np.array([x[0] + x[1], x[1], x[2]]))
    assert crooked["status"] == "inconclusive" and "inexact" in crooked["reason"]
    broken = shape_of(quadratic, gradient=lambda x: np.full(3, np.nan))
    assert broken["status"] == "failed" and broken["counts"]["gradients"] == 6


@pytest.mark.parametrize(
    "backend, f, word", [("numba", quadratic, "numba"), ("jax", jumping, "jump")]
)
def test_local_shape_is_unsupported_off_smooth_jax(backend, f, word):
    probe = shape_of(f, backend=backend, gradient=curved(1, 1, 1), smooth=smooth_of(f))
    assert probe["status"] == "unsupported" and word in probe["reason"]


# ---- the witness ----------------------------------------------------------------------------


def witness(f=quadratic, backend="jax", **changes):
    smooth_jax = {"gradient": curved(0.1, 0.1, 0.1)} if backend == "jax" else {}
    probes = pr.run_checks(
        likelihood(f, batch=batch_of(f), **smooth_jax),
        PARAMETERS,
        THETA,
        point="toy",
        backend=backend,
        mock=gaussian_mock(),
    )
    return property_cell.witness(
        probes,
        parameters=PARAMETERS,
        theta=THETA,
        point="toy",
        point_description="A toy point",
        backend=backend,
        dataset_type="imaging",
        variant="delaunay",
        instrument="hst",
        setup_id=f"{backend}_cpu_dense_fp64",
        host="hpc_ral_cpu",
        autolens_version="2026.11.12.1",
        device={"backend": "cpu"},
        **changes,
    )


@pytest.mark.parametrize("f", [quadratic, jumping, kinked, noisy, nan_region, rejecting, raising])
def test_every_toy_writes_a_valid_witness(f):
    doc = json.loads(json.dumps(witness(f), allow_nan=False))
    assert pw.validate(doc) == [] and tuple(doc["probes"]) == pw.CHECKS


def test_the_witness_says_which_backend_and_which_rejection_rule():
    doc = witness(backend="numba")
    assert doc["backend"] == "numba" and "FitException" in doc["rejection_rule"]
    assert doc["probes"]["local_shape"]["status"] == "unsupported"
    doc["backend"] = "jax"
    assert any("match setup_id" in e for e in pw.validate(doc))


def test_a_witness_cannot_claim_a_tolerance_is_agreed_when_it_is_not(unagreed):
    assert not any(row["agreed"] for row in pw.TOLERANCES.values())
    doc = witness()
    doc["tolerances"]["irregularity_v1"]["agreed"] = True
    assert any("is not agreed" in e for e in pw.validate(doc))


def test_agreeing_the_tolerances_is_the_only_change_a_verdict_needs(unagreed, monkeypatch):
    before = witness()["probes"]
    agree_all(monkeypatch)
    after = witness()["probes"]
    open_checks = {n for n, p in before.items() if p["status"] == "inconclusive"}
    assert open_checks == {"smoothness", "mock_truth", "local_shape"}
    for name in open_checks:
        # local_shape has no limit, so it only ever reports.
        expected = "inconclusive" if name == "local_shape" else "passed"
        assert after[name]["status"] == expected and after[name]["value"] == before[name]["value"]


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda p: p["smoothness"].update(status="passed"), "verdict disagrees"),
        (lambda p: p["smoothness"]["details"]["slices"][0].update({"class": "jump"}), "slice rule"),
        (lambda p: p["prior_finite"]["counts"].update(failures=1), "do not add up"),
        (lambda p: p["prior_finite"].update(score=1), "grade of the whole"),
        (lambda p: p["smoothness"]["counts"].update(directions_smooth=2), "direction counts"),
        (lambda p: p["smoothness"]["counts"].update(directions_flat=1), "direction counts"),
        (lambda p: p["smoothness"]["counts"].pop("directions_flat"), "direction counts"),
        (lambda p: p.pop("mock_truth"), "exactly"),
        (lambda p: p["mock_truth"].update(point="elsewhere"), "point must name"),
        (lambda p: p["mock_truth"]["details"].pop("scatter"), "incomplete"),
    ],
)
def test_the_validator_refuses_a_tampered_witness(edit, message):
    doc = copy.deepcopy(witness())
    edit(doc["probes"])
    assert any(message in e for e in pw.validate(doc)), pw.validate(doc)


# ---- real PyAutoFit models --------------------------------------------------------------------


@pytest.fixture
def model():
    af = pytest.importorskip("autofit")
    model = af.Model(af.ex.Gaussian)
    model.centre = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)
    model.normalization = af.GaussianPrior(mean=2.0, sigma=0.5)
    model.sigma = af.UniformPrior(lower_limit=1.0, upper_limit=3.0)
    model.add_assertion(model.normalization > 1.5)
    return model


class Analysis:
    def __init__(self, error=None):
        self.error = error

    def log_likelihood_function(self, instance):
        if self.error is not None:
            raise self.error
        return -((instance.centre - 0.5) ** 2) - instance.normalization**2 * instance.sigma


def test_parameters_follow_the_models_vector_order(model):
    parameters = property_cell.parameters_from(model)
    assert parameters.names == ("centre", "normalization", "sigma")
    assert parameters.limits == ((0.0, 1.0), (-np.inf, np.inf), (1.0, 3.0))
    assert parameters.widths == pytest.approx((0.3413, 0.5, 0.6826), rel=1e-3)


@pytest.mark.parametrize("route", ["jax_likelihood", "host_likelihood"])
def test_a_broken_model_assertion_is_a_rejection_on_both_routes(model, route):
    if route == "jax_likelihood":
        pytest.importorskip("jax").config.update("jax_enable_x64", True)
    built = getattr(property_cell, route)(model, Analysis())
    good, bad = [0.5, 2.0, 2.0], [0.5, 1.0, 2.0]
    assert built.evaluate(good).value == pytest.approx(-8.0)
    assert built.evaluate(bad).kind == pr.REJECTED
    assert [o.kind for o in built.evaluate_many([good, bad])] == [pr.VALUE, pr.REJECTED]
    if built.fresh is not None:
        assert built.evaluate(good, built.fresh()).value == pytest.approx(-8.0)
        assert built.gradient(np.array(good)) == pytest.approx([0.0, -8.0, -4.0])


def test_a_fit_exception_is_a_rejection_unless_it_wraps_another_error(model):
    from autofit.exc import FitException

    theta = [0.5, 2.0, 2.0]
    plain = property_cell.host_likelihood(model, Analysis(FitException("no")))
    assert plain.evaluate(theta).kind == pr.REJECTED
    wrapped = FitException()
    wrapped.__cause__ = np.linalg.LinAlgError("singular")
    dressed = property_cell.host_likelihood(model, Analysis(wrapped))
    assert dressed.evaluate(theta).kind == pr.EXCEPTION


# ---- the phase-5 review (each with the reviewer's input) --------------------------------------


@pytest.fixture
def weak_cell(tmp_path):
    """The weak dataset (simulated here: it is not committed), with an Isothermal whose ell_comps reach +-1.5."""
    al = pytest.importorskip("autolens")
    af = pytest.importorskip("autofit")
    pytest.importorskip("jax").config.update("jax_enable_x64", True)
    from autofit.jax import register_model
    from simulators import weak

    dataset = al.from_json(file_path=weak.simulate("simple", tmp_path) / "dataset.json")
    model = weak.standard_model("simple")
    ell_comps = model.galaxies.lens.mass.ell_comps
    ell_comps.ell_comps_0 = af.UniformPrior(-1.5, 1.5)
    ell_comps.ell_comps_1 = af.UniformPrior(-1.5, 1.5)
    register_model(model)
    return model, al.AnalysisWeak(dataset=dataset, use_jax=True)


def test_h1_a_model_numpy_declines_to_build_is_rejected_on_jax(weak_cell):
    model, analysis = weak_cell
    built = property_cell.jax_likelihood(model, analysis)
    parameters = property_cell.parameters_from(model)
    draws = parameters.draws(64, np.random.default_rng(pr.SEED))
    ell = [i for i, name in enumerate(parameters.names) if "ell_comps" in name]
    assert np.abs(draws[:, ell]).max() < 1.5  # the names follow the vector's order
    outside = [float(np.hypot(*x[ell])) >= 1.0 for x in draws]
    assert 20 < sum(outside) < 60
    assert [o.kind == pr.REJECTED for o in built.evaluate_many(draws)] == outside
    theta = draws[outside.index(True)]
    assert built.evaluate(theta).kind == pr.REJECTED
    assert np.isfinite(float(built.call(theta)))  # what JAX says on its own
    assert "not noticed" in property_cell.REJECTION_RULES["jax"]


def raising_batch(xs):
    raise RuntimeError("no batch")


@pytest.mark.parametrize(
    "batch",
    [
        raising_batch,
        lambda xs: np.zeros(len(xs) + 1),
        lambda xs: np.zeros((len(xs), 1)),
        lambda xs: 0.0,
    ],
)
def test_h2_a_batch_that_raises_or_has_the_wrong_shape_fails(batch):
    f = likelihood(quadratic, batch=batch)
    repeat = pr.repeatability(f, PARAMETERS, THETA, point="p")
    assert repeat["status"] == "failed" and repeat["details"]["disagreements"] == 12
    assert repeat["counts"]["exceptions"] == 12
    prior = pr.prior_finite(f, PARAMETERS)
    assert prior["status"] == "failed" and prior["counts"]["exceptions"] == 256


def test_h2_a_batch_that_only_raises_on_mixed_models_fails():
    def batch(xs):
        if len({tuple(x) for x in xs}) > 1:
            raise RuntimeError("mixed")
        return np.array([quadratic(x) for x in xs])

    probe = pr.prior_finite(likelihood(quadratic, batch=batch), PARAMETERS)
    assert probe["counts"]["exceptions"] == 256


def test_h3_the_mocks_use_the_noise_of_the_dataset_the_cell_fits(tmp_path):
    al = pytest.importorskip("autolens")
    from simulators import point_source, weak

    root = point_source._REPO_ROOT / "dataset" / "point_source" / "simple"
    point = al.from_json(file_path=root / "point_dataset_positions_only.json")
    noise = property_cell.dataset_noise(point.positions_noise_map, "arcsec")
    assert noise["sigma"] == 0.05 != point_source.INSTRUMENTS["simple"]["position_noise_sigma"]
    realise = point_source.mock_datasets("simple", noise["sigma"])
    assert set(np.asarray(realise(0).positions_noise_map, dtype=float)) == {0.05}
    moved = np.array([np.asarray(realise(i).positions) for i in range(40)])
    assert moved.std(axis=0).mean() == pytest.approx(0.05, rel=0.15)
    shears = al.from_json(file_path=weak.simulate("simple", tmp_path) / "dataset.json")
    assert property_cell.dataset_noise(shears.noise_map, "shear")["sigma"] == 0.25
    with pytest.raises(ValueError, match="one noise level"):
        property_cell.dataset_noise([0.1, 0.2], "arcsec")


def test_h3_the_noise_level_is_in_the_witness():
    noise = {"sigma": 0.05, "unit": "arcsec", "source": "the dataset the cell fits"}
    mock = Mock(gaussian_mock().realise, 50, "toy", noise)
    assert pr.mock_truth(likelihood(quadratic), mock, point="p")["details"]["noise"] == noise


def examined(f, n=41):
    """The settled slice of ``f``, a function of the sample number."""
    row = {"values": [float(f(float(i))) for i in range(n)], "not_values": {}, "zooms": []}
    while (zoom := pw.examine(row)[1]) is not None:
        xs = [zoom["start"] + zoom["step"] * k for k in range(zoom["points"])]
        finer = {"values": [float(f(x)) for x in xs], "not_values": {}}
        row["zooms"].append({"start": zoom["start"], "step": zoom["step"], **finer})
    extra = sum(len(z["values"]) for z in row["zooms"])
    assert extra <= pw.MAX_EXTRA
    return {**pw.examine(row)[0], "extra": extra}


@pytest.mark.parametrize("centre", [9.0, 20.3, 20.5, 31.8])
@pytest.mark.parametrize("width", [1.0, 1.5, 2.0, 3.0, 4.0])
@pytest.mark.parametrize("shape", [lambda u: np.exp(-0.5 * u**2), np.tanh])
def test_m1_a_smooth_feature_a_few_samples_wide_is_smooth(shape, width, centre):
    found = examined(lambda x: -(((x - 18) / 20) ** 2) + 0.5 * shape((x - centre) / width))
    assert found["class"] == "smooth"
    assert found["irregularity"] <= pw.TOLERANCES["irregularity_v1"]["value"]


@pytest.mark.parametrize("centre", [9.0, 20.3, 20.5, 31.8])
@pytest.mark.parametrize(
    "feature, kinds",
    [
        (lambda u: 0.2 * (u > 0), {"jump"}),
        (lambda u: 0.1 * abs(u), {"kink"}),
        (lambda u: 0.2 * np.log(abs(u) + 1e-12), {"spike"}),
        (lambda u: 0.3 * np.sin(2 * np.pi * u / 2.3), {"unresolved"}),
    ],
)
def test_m1_a_break_outlasts_finer_sampling_and_the_undecided_is_unresolved(feature, kinds, centre):
    assert {examined(lambda x: -((x / 20) ** 2) + feature(x - centre))["class"]} <= kinds


def test_m1_the_extra_evaluations_are_counted():
    probe = smooth_of(kinked)
    extra = probe["counts"]["extra_evaluations"]
    assert probe["counts"]["evaluations"] == 246 + extra and 0 < extra <= 6 * pw.MAX_EXTRA
    assert f"{extra} extra evaluations" in probe["reason"]
    assert smooth_of(quadratic)["counts"]["extra_evaluations"] == 0


def test_m2_a_narrow_slice_below_rounding_is_not_flat(agreed):
    """A large constant hides the change of the narrow window, not of the wide one."""
    probe = smooth_of(lambda x: 1e7 - 0.5 * float(np.sum((np.asarray(x) - THETA) ** 2)))
    by_window = {(s["window"], s["class"]) for s in probe["details"]["slices"]}
    assert by_window == {("wide", "smooth"), ("narrow", "below_rounding")}
    assert probe["status"] == "passed" and "below_rounding in 3" in probe["reason"]
    assert probe["counts"]["directions_smooth"] == 3 and probe["counts"]["directions_flat"] == 0


def test_m2_the_rounding_of_large_terms_that_cancel_is_not_roughness(agreed):
    probe = smooth_of(lambda x: (1e6 - 0.5 * float(np.sum((np.asarray(x) - THETA) ** 2))) - 1e6)
    assert not set(pw.NOT_SMOOTH) & classes(probe)
    assert "unresolved" in classes(probe) and probe["status"] == "inconclusive"


def test_m3_the_reason_says_what_cannot_be_seen():
    reason = smooth_of(quadratic)["reason"]
    assert "at the sampled scale" in reason
    assert "narrower than the spacing (0.001 and 1e-05), or below 0.001 of a slice" in reason


@pytest.mark.parametrize("dof", [2, 6, 3000])
def test_m4_the_scatter_error_is_not_low_and_the_detectable_bias_is_recorded(dof):
    rng = np.random.default_rng(dof)
    runs = []
    for _ in range(300):
        x = rng.chisquare(dof, 32).tolist()
        sample = {"values": x, "not_values": {}}
        details = {"expected": dof, "simulator_failures": 0, "sample": sample, "chi_squareds": x}
        runs.append(pw.measured("mock_truth", details))
    scatters = [r["derived"]["scatter"] for r in runs]
    errors = np.array([r["derived"]["scatter_uncertainty"] for r in runs])
    assert np.sqrt(np.mean(errors**2)) == pytest.approx(np.std(scatters), rel=0.15)
    assert runs[0]["derived"]["detectable_bias"] == pytest.approx(4.28155 * runs[0]["uncertainty"])
    assert "1 in 97 at 6 and 1 in 51 at 2" in pw.TOLERANCES["mock_bias_se_v1"]["reason"]


@pytest.mark.parametrize("bad", [lambda: 1 / 0, lambda: float("nan")])
def test_m5_a_chi_squared_that_fails_is_a_recorded_failure(bad):
    good = gaussian_mock()

    def realise(i):
        log_likelihood, chi_squared = good.realise(i)
        return log_likelihood, bad if i == 3 else chi_squared

    probe = pr.mock_truth(likelihood(quadratic), Mock(realise, 50, "toy"), point="p")
    assert probe["status"] == "failed" and probe["counts"]["failures"] == 1
    assert len(probe["details"]["chi_squareds"]) == 31


def test_m5_a_simulator_that_fails_later_keeps_the_failures_before_it():
    def realise(i):
        if i >= 5:
            raise OSError("no data")
        return lambda: float("nan"), lambda: 1.0

    probe = pr.mock_truth(likelihood(quadratic), Mock(realise, 1.0, "toy"), point="p")
    assert probe["status"] == "failed" and probe["counts"]["nan"] == 5
    assert probe["details"]["simulator_failures"] == 27


def test_m5_a_fresh_compile_that_fails_is_a_failure_and_keeps_the_other_checks():
    f = likelihood(quadratic, batch=batch_of(quadratic), fresh=lambda: 1 / 0)
    probes = pr.run_checks(f, PARAMETERS, THETA, point="p", backend="numba")
    assert tuple(probes) == pw.CHECKS and probes["prior_finite"]["status"] == "passed"
    assert probes["repeatability"]["status"] == "failed"
    assert probes["repeatability"]["counts"]["exceptions"] == 6


def test_m5_a_check_that_stops_does_not_lose_the_others(monkeypatch):
    monkeypatch.setattr(pr, "smoothness", lambda *a, **k: 1 / 0)
    f = likelihood(quadratic, gradient=curved(1, 1, 1))
    probes = pr.run_checks(f, PARAMETERS, THETA, point="p", backend="jax")
    assert probes["smoothness"]["status"] == "not_measured"
    assert probes["local_shape"]["status"] == "unsupported"


@pytest.mark.parametrize("name", pw.CHECKS)
@pytest.mark.parametrize("key", ["value", "evaluations"])
def test_m6_the_validator_recomputes_every_value_and_count(name, key):
    doc = witness()
    probe = doc["probes"][name]
    if key == "value":
        probe["value"] += 1e-3
    else:
        probe["counts"]["evaluations"] += 1
    probe.update(pw.judge(name, probe, doc["tolerances"]))
    assert any("recorded outcomes" in e for e in pw.validate(doc))


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda d: d["likelihood"].pop("variant"), "likelihood must be"),
        (lambda d: d.update(likelihood=None), "likelihood must be"),
        (lambda d: d["parameterisation"].update(n_parameters=0), "at least 1"),
        (lambda d: d["probes"]["prior_finite"].update(uncertainty=-0.1), "not be negative"),
        (lambda d: d["probes"]["mock_truth"].update(value=10**400), "must be finite"),
        (lambda d: d["points"][0]["values"].update(a=10**400), "points must list"),
        (lambda d: d["probes"]["smoothness"].update(details="none"), "incomplete"),
        (lambda d: d["probes"]["smoothness"].update(unknowns="x", value=None), "malformed"),
        (lambda d: d["probes"]["smoothness"]["details"]["slices"][0].update(values=3), "incompl"),
        (lambda d: d["tolerances"].update(repeat_abs_v1=3), "must be {value"),
        (lambda d: d.update(tolerances=[]), "tolerances must hold"),
        (lambda d: d.update(probes=[]), "probes must hold"),
    ],
)
def test_m6_wrong_types_are_reported_and_never_crash(edit, message):
    doc = witness()
    edit(doc)
    assert any(message in e for e in pw.validate(doc)), pw.validate(doc)


def test_m7_a_new_tolerance_does_not_invalidate_an_old_witness(monkeypatch):
    doc = witness()
    new = {"value": 1.0, "unit": "x", "reason": "y", "agreed": True}
    monkeypatch.setitem(pw.TOLERANCES, "later_v1", new)
    assert pw.validate(doc) == []
    retired = copy.deepcopy(doc)
    retired["tolerances"]["retired_v1"] = {**new, "agreed": False}
    assert pw.validate(retired) == []
    del doc["tolerances"]["mock_bias_se_v1"]
    assert any("must hold" in e for e in pw.validate(doc))


def test_low_an_error_met_while_handling_another_is_a_failure():
    def handling(x):
        try:
            return raising(x)
        except np.linalg.LinAlgError:
            raise Rejected("declined")  # noqa: B904

    outcome = likelihood(handling).evaluate(THETA + 0.1)
    assert outcome.kind == pr.EXCEPTION and "LinAlgError" in outcome.message


def test_low_a_zero_hessian_does_not_curve_and_one_parameter_is_unsupported():
    zero = shape_of(quadratic, gradient=lambda x: np.zeros(3))
    assert zero["status"] == "inconclusive" and "does not curve at all" in zero["reason"]
    one = Parameters(("a",), ((0.0, 1.0),), (0.3,), PARAMETERS.from_unit)
    smooth = {"details": {"slices": [{"class": "smooth"}]}}
    f = likelihood(quadratic, gradient=lambda x: -x)
    probe = pr.local_shape(f, one, [0.5], point="p", smooth=smooth, backend="jax")
    assert probe["status"] == "unsupported" and "two or more" in probe["reason"]


def test_the_stdlib_copies_agree_with_numpy():
    from hazards._measure import wilson_interval

    for k, n in ((0, 256), (3, 256), (256, 256)):
        assert pw._wilson(k, n) == pytest.approx(wilson_interval(k, n))
    a = np.random.default_rng(0).normal(size=(7, 7))
    a = a + a.T
    pairs = pw._eigen(a.tolist())
    assert [p[0] for p in pairs] == pytest.approx(np.linalg.eigvalsh(a).tolist())
    for value, vector in pairs:
        assert a @ np.array(vector) == pytest.approx(value * np.array(vector), abs=1e-10)


# ---- the phase-5 recheck ------------------------------------------------------------------------


@pytest.mark.parametrize("n", [33, 256])
def test_n1_a_fit_exception_of_the_jax_likelihood_is_a_failure(model, n):
    """JAX runs Python only while tracing, so it cannot be about one model."""
    pytest.importorskip("jax").config.update("jax_enable_x64", True)
    from autofit.exc import FitException

    built = property_cell.jax_likelihood(model, Analysis(FitException("always")))
    built = dataclasses.replace(built, accepts=None)
    probe = pr.prior_finite(built, property_cell.parameters_from(model), draws=n)
    assert probe["status"] == "failed"
    assert (probe["counts"]["exceptions"], probe["counts"]["rejected"]) == (n, 0)
    assert built.evaluate([0.5, 2.0, 2.0]).kind == pr.EXCEPTION


def along(profile, declined=lambda t: False):
    """A likelihood of the distance from THETA, over which every slice looks the same."""

    def f(x):
        t = float(np.linalg.norm(np.asarray(x) - THETA))
        if declined(t):
            raise Rejected("outside")
        return profile(t)

    return f


def by_window(probe):
    return {(s["window"], s["class"]) for s in probe["details"]["slices"]}


def test_n2_a_flat_narrow_slice_beside_an_unjudged_wide_one_is_unjudged(agreed):
    probe = smooth_of(along(lambda t: -1e6 - 0.05 * t**2, declined=lambda t: t > 0.01))
    assert by_window(probe) == {("wide", "interrupted"), ("narrow", "unresolved")}
    assert probe["status"] == "inconclusive" and "3 of 3" in probe["reason"]


def test_n3_a_plateau_the_wide_slice_does_not_predict_is_flat(agreed):
    probe = smooth_of(along(lambda t: -1e4 * max(0.0, t - 3e-4) ** 2))
    assert by_window(probe) == {("wide", "smooth"), ("narrow", "flat")}
    assert probe["status"] == "failed" and probe["counts"]["directions_flat"] == 3


@pytest.mark.parametrize(
    "floors, expected", [(0.5, "below_rounding"), (1.5, "unresolved"), (4.0, "flat")]
)
def test_n3_the_predicted_change_decides(floors, expected):
    """The narrow slice is constant; the wide one predicts ``floors`` rounding floors of change."""
    floor = pw._rounding_floor([1.0], pw.TOLERANCES)
    wide = [-floors * floor * (i / 0.2) ** 2 for i in range(-20, 21)]
    slices = [
        {"direction": 0, "class": "smooth", "half_width": 2e-2, "values": wide},
        {"direction": 0, "class": "flat", "half_width": 2e-4, "values": [0.0] * 41},
    ]
    assert pw.pair_slices(slices) == ["smooth", expected]


def test_n4_and_n5_the_wording_gives_the_real_limits():
    probe = pr.mock_truth(likelihood(quadratic), gaussian_mock(), point="p")
    assert (
        "about 9 runs of 10 with many degrees of freedom, as few as half at 6, fewer below"
        in probe["reason"]
    )
    assert "a jump must be about 0.002 of it, and more on a slope" in smooth_of(quadratic)["reason"]
    assert "1 run in 22" in pw.TOLERANCES["mock_bias_se_v1"]["reason"]


def test_n4_underestimated_noise_is_found_less_often_at_few_degrees_of_freedom():
    """A likelihood whose chi-squared is too large by its own detectable bias."""
    rng, found = np.random.default_rng(4), {}
    for dof in (6, 3000):
        error = np.sqrt(2.0 / dof / 32)
        x = (1 + 4.28155 * error) * rng.chisquare(dof, (20000, 32)) / dof
        found[dof] = np.mean(x.mean(1) - 1 > 3 * x.std(1, ddof=1) / np.sqrt(32))
    assert found[3000] == pytest.approx(0.88, abs=0.04) and 0.4 < found[6] < 0.6


def test_n5_the_size_of_a_jump_that_is_seen():
    def jump(fraction):
        return examined(lambda i: -(((i - 20) / 20) ** 2) + fraction * (i > 20.5))["class"]

    assert jump(0.004) == "jump" and jump(0.001) == "smooth"


def test_n5_repeatability_is_24_evaluations_without_a_fresh_compile():
    probe = pr.repeatability(likelihood(quadratic), PARAMETERS, THETA, point="p")
    assert probe["counts"]["evaluations"] == 24


def without_a_slice(doc, **absent):
    probe = doc["probes"]["smoothness"]
    probe["details"]["slices"].pop()
    if absent:
        probe["details"]["absent_slices"] = [{"direction": 2, "window": "narrow", **absent}]
    try:
        found = pw.measured("smoothness", probe["details"], doc["tolerances"])
    except ValueError:
        return pw.validate(doc)
    probe.update(value=found["value"], counts=found["counts"])
    for key in ("tolerance", "threshold_id"):
        probe.pop(key, None)
    probe.update(pw.judge("smoothness", probe, doc["tolerances"]))
    return pw.validate(doc)


def test_n6_every_slice_is_present_or_its_absence_is_explained():
    assert any("the slices must be" in e for e in without_a_slice(witness()))
    assert any("needs a reason" in e for e in without_a_slice(witness(), reason=""))
    doc = witness()
    assert without_a_slice(doc, reason="out of time") == []
    assert doc["probes"]["smoothness"]["status"] == "inconclusive"
    assert "1 slice(s) absent: out of time" in doc["probes"]["smoothness"]["reason"]
    twice = witness()
    twice["probes"]["smoothness"]["details"]["slices"][1]["window"] = "wide"
    assert any("the slices must be" in e for e in pw.validate(twice))


def test_models_numpy_declines_but_jax_values_are_counted(weak_cell):
    model, analysis = weak_cell
    built = property_cell.jax_likelihood(model, analysis)
    counts = pr.prior_finite(built, property_cell.parameters_from(model), draws=64)["counts"]
    assert counts["declined_but_finite"] == counts["rejected"] > 20
    assert counts["evaluations"] == 64 and counts["failures"] == 0


# ---- the second recheck -------------------------------------------------------------------------


@pytest.mark.parametrize("offset", [0.0, -100.0, -1e6])
@pytest.mark.parametrize("width", [2e-3, 5e-3, 1.2e-2])
def test_f1_a_plateau_wider_than_the_middle_samples_never_passes(agreed, width, offset):
    probe = smooth_of(along(lambda t: offset - 1e4 * max(0.0, t - width) ** 2))
    assert {c for w, c in by_window(probe) if w == "narrow"} == {"unresolved"}
    assert probe["status"] == "inconclusive"


@pytest.mark.parametrize("offset", [0.0, -100.0, -1e6])
@pytest.mark.parametrize("curvature", [1.0, 100.0, 1e4])
def test_f1_a_smooth_peak_still_passes(agreed, curvature, offset):
    probe = smooth_of(along(lambda t: offset - curvature * t**2))
    assert probe["status"] == "passed", probe["reason"]


class CallbackAnalysis:
    """A JAX likelihood with a callback, as the qhull call of a Delaunay mesh."""

    def __init__(self, bad):
        self.bad = bad

    def log_likelihood_function(self, instance):
        import jax

        def host(centre):
            if any(np.isclose(centre, b, rtol=0, atol=1e-15) for b in self.bad):
                raise ValueError("qhull failed")
            return np.asarray(centre)

        value = jax.pure_callback(
            host, jax.ShapeDtypeStruct((), "float64"), instance.centre, vmap_method="sequential"
        )
        return -((value - 0.5) ** 2) - instance.normalization**2 * instance.sigma


def test_f2_a_callback_that_raises_fails_only_its_own_models(model):
    pytest.importorskip("jax").config.update("jax_enable_x64", True)
    parameters = property_cell.parameters_from(model)
    draws = parameters.draws(256, np.random.default_rng(pr.SEED))
    good = [i for i, x in enumerate(draws) if x[1] > 1.5]
    bad = {good[3], good[150]}
    analysis = CallbackAnalysis([draws[i][0] for i in bad])
    built = property_cell.jax_likelihood(model, analysis)
    outcomes = built.evaluate_many(draws)
    assert {i for i, o in enumerate(outcomes) if o.kind == pr.EXCEPTION} == bad
    assert sum(o.kind == pr.VALUE for o in outcomes) == len(good) - 2
    probe = pr.prior_finite(built, parameters)
    assert probe["status"] == "failed" and probe["counts"]["failures"] == 2


def test_f2_a_likelihood_that_cannot_be_traced_is_traced_once_a_batch(model):
    pytest.importorskip("jax").config.update("jax_enable_x64", True)
    traces = []

    class Broken:
        def log_likelihood_function(self, instance):
            traces.append(1)
            raise ValueError("bad code")

    built = dataclasses.replace(property_cell.jax_likelihood(model, Broken()), accepts=None)
    outcomes = built.evaluate_many(np.full((64, 3), [0.5, 2.0, 2.0]))
    assert {o.kind for o in outcomes} == {pr.EXCEPTION} and len(traces) == 2
    assert "bad code" in outcomes[0].message


@pytest.mark.parametrize(
    "listed, message",
    [
        ([-1], "must list rejected"),
        ([255, 255], "twice"),
        ([0], "must list rejected"),
        ([256], "must list rejected"),
        (None, "must list declined_but_finite"),
    ],
)
def test_declined_but_finite_is_checked(listed, message):
    doc = witness()
    probe = doc["probes"]["prior_finite"]
    details = probe["details"]
    details["sample"]["values"][255] = None
    details["sample"]["not_values"] = {"rejected": [255]}
    details["declined_but_finite"] = [255]
    probe["counts"] = pw.measured("prior_finite", details)["counts"]
    probe.update(pw.judge("prior_finite", probe))
    assert "JAX gives 1 of the rejected models a finite value" in probe["reason"]
    assert pw.validate(doc) == []
    details["declined_but_finite"] = listed
    assert any(message in e for e in pw.validate(doc)), pw.validate(doc)


def test_every_fixed_constant_is_listed_with_its_value():
    names = "MAX_BREAKS _MIN_POINTS _MIN_SIDE _MEET ZOOM LEVELS MAX_SUSPECTS _FIRST_WIDTH _WIDTH"
    names += " _SMOOTH_FALL _KINK_FALL _ROUGH_LEVEL _BESIDE_LEVEL _STEP_MATCH _CLEARLY_ABOVE"
    for name in names.split():
        assert f"``{name}`` ({getattr(pw, name):g}" in " ".join(pw.__doc__.split()), name


# ---- the ruling of 2026-12-22: what is agreed, and for which likelihoods ------------------------

SCOPES = {
    "irregularity_v1": "all",
    "rounding_floor_v1": "all",
    "hessian_asymmetry_v1": "all",
    "repeat_abs_v1": ["weak", "point_source_source"],
    "mock_bias_se_v1": ["weak"],
}


def test_the_ruling_is_recorded_with_its_scope_and_changes_no_value():
    assert {t: row["agreed_for"] for t, row in pw.TOLERANCES.items()} == SCOPES
    values = {t: row["value"] for t, row in pw.TOLERANCES.items()}
    assert values == {
        "repeat_abs_v1": 1e-6,
        "irregularity_v1": 1e-3,
        "rounding_floor_v1": 64.0,
        "mock_bias_se_v1": 3.0,
        "hessian_asymmetry_v1": 1e-3,
    }
    for row in pw.TOLERANCES.values():
        assert row["agreed"] and row["agreed_on"] == "2026-12-22"
        assert row["ruling"] == "agree the limits the reviewer agrees with"


@pytest.mark.parametrize("tid", SCOPES)
@pytest.mark.parametrize(
    "family",
    [
        "weak",
        "point_source_source",
        "point_source_image",
        "cluster",
        "imaging",
        "a_new_family",
        None,
    ],
)
def test_each_tolerance_is_agreed_only_inside_its_scope(tid, family):
    expected = SCOPES[tid] == "all" or family in SCOPES[tid]
    assert pw.agreed_for(pw.TOLERANCES[tid], family) == expected


def family_witness(family, f=quadratic):
    """A toy witness of one family, whose batch differs a little from its calls."""
    toy = likelihood(f, batch=batch_of(lambda x: f(x) + 1e-9), gradient=curved(0.1, 0.1, 0.1))
    probes = pr.run_checks(
        toy, PARAMETERS, THETA, point="toy", backend="jax", mock=gaussian_mock(), family=family
    )
    doc = witness()
    doc["likelihood"]["dataset_type"] = family
    doc["probes"] = probes
    assert pw.validate(doc) == [], pw.validate(doc)
    return doc


@pytest.mark.parametrize(
    "family, repeat, smooth, mocks",
    [
        ("weak", "passed", "passed", "passed"),
        ("point_source_source", "passed", "passed", "inconclusive"),
        ("point_source_image", "inconclusive", "inconclusive", "inconclusive"),
        ("cluster", "inconclusive", "inconclusive", "inconclusive"),
        ("imaging", "inconclusive", "inconclusive", "inconclusive"),
        ("a_new_family", "inconclusive", "inconclusive", "inconclusive"),
    ],
)
def test_the_verdicts_follow_the_likelihoods_family(family, repeat, smooth, mocks):
    probes = family_witness(family)["probes"]
    found = [probes[n]["status"] for n in ("repeatability", "smoothness", "mock_truth")]
    assert found == [repeat, smooth, mocks]
    if mocks == "inconclusive":
        reason = probes["mock_truth"]["reason"]
        assert "Not agreed for this likelihood: mock_bias_se_v1 = 3 (only for weak)" in reason
        assert "would pass" in reason
    assert "not yet agreed" not in probes["local_shape"]["reason"]


def test_a_rough_likelihood_fails_only_where_its_tolerances_are_agreed():
    assert family_witness("weak", jumping)["probes"]["smoothness"]["status"] == "failed"
    other = family_witness("imaging", jumping)["probes"]["smoothness"]
    assert other["status"] == "inconclusive" and "would fail" in other["reason"]


def test_a_witness_from_before_the_ruling_stays_valid(monkeypatch):
    with monkeypatch.context() as before:
        for tid, row in pw.TOLERANCES.items():
            old = {k: row[k] for k in ("value", "unit", "reason")}
            before.setitem(pw.TOLERANCES, tid, {**old, "agreed": False})
        doc = family_witness("weak")
    assert doc["probes"]["smoothness"]["status"] == "inconclusive"
    assert "Not yet agreed: irregularity_v1" in doc["probes"]["smoothness"]["reason"]
    assert pw.TOLERANCES["irregularity_v1"]["agreed"] and pw.validate(doc) == []


@pytest.mark.parametrize(
    "tid, change, message",
    [
        ("mock_bias_se_v1", {"agreed_for": ["weak", "imaging"]}, "is not agreed for"),
        ("mock_bias_se_v1", {"agreed_for": "all"}, "is not agreed for"),
        ("repeat_abs_v1", {"agreed_for": ["imaging"]}, "is not agreed for"),
        ("repeat_abs_v1", {"agreed_for": ["weak", "point_source_image"]}, "is not agreed for"),
        ("repeat_abs_v1", {"agreed_for": None}, "must be 'all' or a list"),
        ("repeat_abs_v1", {"agreed_for": []}, "must be 'all' or a list"),
        ("repeat_abs_v1", {"value": 1.0}, "is not agreed at 1"),
        ("irregularity_v1", {"ruling": ""}, "in what words"),
        ("irregularity_v1", {"agreed_for": ["weak"]}, "verdict disagrees"),
    ],
)
def test_a_witness_cannot_change_the_scope_of_an_agreement(tid, change, message):
    doc = family_witness("point_source_source")
    doc["tolerances"][tid].update(change)
    assert any(message in e for e in pw.validate(doc)), pw.validate(doc)


def test_a_witness_cannot_borrow_another_familys_verdict():
    doc = family_witness("weak")
    doc["likelihood"]["dataset_type"] = "imaging"
    assert sum("verdict disagrees" in e for e in pw.validate(doc)) == 3
