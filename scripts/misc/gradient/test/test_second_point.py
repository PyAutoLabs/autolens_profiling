"""Witness version 3 (autolens_profiling#579) on toy likelihoods: a second point, one-sided slopes,
nearby gradients, forward mode and the likely cause of each failure. No dataset is read."""

from __future__ import annotations

import json

import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from gradient import harness  # noqa: E402

gw = harness.gw

THETA = jnp.array([0.3, -0.7, 1.1, 0.45])
SLOPE = jnp.array([1.0, -2.0, 0.5, 3.0])


def smooth(x):
    return 7.0 - 0.5 * jnp.sum((x - 2.0) ** 2) + jnp.sum(jnp.sin(x))


def _doc(f, theta=THETA, **kwargs):
    measured = harness.measure(f, theta, n_repeats=1, vmap_batch=None, **kwargs)
    doc = harness.witness(
        measured,
        dataset_type="imaging",
        variant="mge",
        instrument="hst",
        setup_id="jax_cpu_dense_fp64",
        host="hpc_ral_cpu",
        autolens_version="2026.12.14.1",
        device={"backend": "cpu"},
    )
    # What a file holds, and what the validator will read.
    return json.loads(json.dumps(doc, allow_nan=False))


def _causes(point):
    return [d["cause"] for d in point["fd_sweep"]["directions"]]


def _classes(point):
    return [d["class"] for d in point["fd_sweep"]["directions"]]


def _with_gradient(value, gradient, offset_only_at=None):
    """``value`` with a hand-written reverse-mode gradient (and so no forward mode)."""

    @jax.custom_vjp
    def f(x):
        return value(x)

    f.defvjp(lambda x: (value(x), x), lambda x, g: (g * gradient(x),))
    return f


def test_a_smooth_likelihood_passes_at_both_points():
    doc = _doc(smooth)
    ordinary = doc["ordinary_point"]
    assert doc["version"] == 3 and gw.fd_verdict(doc) == "pass"
    for point in (doc, ordinary):
        assert _classes(point) == ["agree"] * 3 and _causes(point) == [None] * 3
        assert point["continuity"]["status"] == "passed"
        assert 0 < point["continuity"]["noise_floor"] < 1e-12
        assert point["modes"]["status"] == "agree"
        for d in point["continuity"]["directions"]:
            assert d["forward_slope"] == pytest.approx(d["backward_slope"], rel=1e-3)
    assert ordinary["status"] == "assessed"
    assert ordinary["log_likelihood"] != doc["log_likelihood"]
    assert doc["hazard"]["reasons"] == [] or all("costs" in r for r in doc["hazard"]["reasons"])


def test_the_ordinary_point_moves_every_parameter_by_about_one_percent():
    theta = np.array([0.0, 1e-9, 0.5, -40.0, 3000.0])
    moved = np.abs(harness.ordinary_theta(theta) - theta) / np.maximum(np.abs(theta), 1.0)
    assert (moved >= 0.0049).all() and (moved <= 0.0151).all()
    assert np.array_equal(harness.ordinary_theta(theta), harness.ordinary_theta(theta))


def test_the_ordinary_point_never_changes_a_parameters_sign():
    theta = np.concatenate([10.0 ** np.linspace(-9, 3, 200), -(10.0 ** np.linspace(-9, 3, 200))])
    moved = harness.ordinary_theta(theta)
    assert (np.sign(moved) == np.sign(theta)).all()
    # Exact zeros go either way, and values well away from zero still do.
    assert set(np.sign(harness.ordinary_theta(np.zeros(50)))) == {-1.0, 1.0}
    assert set(np.sign(harness.ordinary_theta(np.ones(50)) - 1.0)) == {-1.0, 1.0}


def test_a_flat_likelihood_agrees_with_its_zero_gradient():
    doc = _doc(lambda x: 5.0 + 0.0 * jnp.sum(x))
    assert _classes(doc) == ["agree"] * 3 and gw.fd_verdict(doc) == "pass"
    assert [d["forward_slope"] for d in doc["continuity"]["directions"]] == [0.0] * 3
    assert doc["continuity"]["status"] == "passed"


def test_a_slope_below_the_noise_is_precision_limited():
    # At the peak the slope is ~1e-9, and one rounding unit of 1e6 is 1e-10.
    doc = _doc(lambda x: 1e6 + 1e-9 * jnp.sum(SLOPE * x) - 0.5 * jnp.sum((x - THETA) ** 2))
    assert gw.fd_verdict(doc) == "fail"
    assert _causes(doc) == ["precision_limited"] * 3
    # Off the peak the slope is measurable, so only the first point fails.
    assert doc["ordinary_point"]["fd_sweep"]["status"] == "pass"


def test_a_kink_at_the_point_is_a_rough_function():
    doc = _doc(lambda x: smooth(x) + 3.0 * jnp.abs(jnp.sum(SLOPE * (x - THETA))))
    assert _classes(doc) != ["agree"] * 3
    assert set(_causes(doc)) <= {"rough_function", None}
    assert "rough_function" in _causes(doc)
    for d, c in zip(doc["fd_sweep"]["directions"], doc["continuity"]["directions"]):
        assert c["kink"] is True and c["jump"] is False and c["agree"] is False
        assert d["cause"] is None or d["signals"] == ["kink"]
    assert doc["continuity"]["status"] == "failed"
    assert doc["ordinary_point"]["fd_sweep"]["status"] == "pass"


def test_a_jump_at_the_point_is_a_rough_function():
    doc = _doc(lambda x: smooth(x) + jnp.where(jnp.sum(SLOPE * (x - THETA)) > 0, 0.5, 0.0))
    assert _causes(doc) == ["rough_function"] * 3
    assert all(d["signals"][0] == "jump" for d in doc["fd_sweep"]["directions"])
    assert all(c["jump"] is True for c in doc["continuity"]["directions"])
    # The slope on either side is still measured, because the value at the point is not used.
    grad = np.asarray(jax.grad(smooth)(THETA))
    for v, c in zip(harness.unit_directions(np.asarray(THETA), gw.FD_SEED), _directions(doc)):
        assert c["forward_slope"] == pytest.approx(float(grad @ v), rel=1e-2, abs=1e-2)


def _directions(point):
    return point["continuity"]["directions"]


def test_a_likelihood_made_of_flat_steps_is_a_rough_function():
    steps = _with_gradient(
        lambda x: jnp.sum(jnp.round(x * 300.0 + 0.2) / 300.0), lambda x: jnp.ones_like(x)
    )
    doc = _doc(steps)
    assert _classes(doc) == ["zero"] * 3
    assert _causes(doc) == ["rough_function"] * 3
    assert doc["fd_sweep"]["directions"][0]["signals"] == ["flat_between_steps"]


def test_a_likelihood_flat_at_every_step_with_a_slope_is_not_settled():
    # Steps wider than the sweep, or a wrong gradient: the numbers are the same.
    doc = _doc(_with_gradient(lambda x: 5.0 + 0.0 * jnp.sum(x), lambda x: jnp.ones_like(x)))
    assert _classes(doc) == ["zero"] * 3
    assert _causes(doc) == ["insufficient_evidence"] * 3
    assert doc["fd_sweep"]["directions"][0]["signals"] == ["flat_at_every_step"]


def test_dense_jumps_are_a_rough_function():
    # Jumps on every scale the sweep covers, with the right slope between them.
    def f(x):
        t = jnp.sum(SLOPE * (x - THETA))
        cells = sum(jnp.sin(37.0 * jnp.floor(t * k + 0.31)) * 0.02 for k in (3e1, 1e3, 3e4, 1e6))
        return smooth(x) + cells

    doc = _doc(f)
    assert "rough_function" in _causes(doc)
    assert set(_causes(doc)) <= {"rough_function", "insufficient_evidence", None}


def test_noise_is_precision_limited_and_sets_the_noise_floor():
    def f(x):
        # Deterministic, but unrelated from one evaluation to the next: noise of ~7e-4.
        return smooth(x) + 1e-3 * jnp.sin(1e13 * jnp.sum(x * jnp.array([1.0, 1.7, 2.3, 3.1])))

    # The gradient a noisy solver reports: that of the smooth part.
    doc = _doc(_with_gradient(f, jax.grad(smooth)))
    for point in (doc, doc["ordinary_point"]):
        assert 5e-5 < point["continuity"]["noise_floor"] < 5e-3
        assert _causes(point) == ["precision_limited"] * 3
        assert point["continuity"]["status"] != "passed"


def test_high_curvature_is_told_from_a_wrong_gradient():
    k = 1e5
    doc = _doc(lambda x: jnp.sin(k * jnp.sum(SLOPE * x) / 5.0) * 1e-2)
    for point in (doc, doc["ordinary_point"]):
        assert point["fd_sweep"]["status"] == "fail"
        assert set(_causes(point)) <= {"high_curvature", None}
    assert "high_curvature" in _causes(doc)


def test_a_wrong_gradient_is_named_at_both_points():
    doc = _doc(_with_gradient(smooth, lambda x: 1.01 * jax.grad(smooth)(x)))
    for point in (doc, doc["ordinary_point"]):
        assert _causes(point) == ["wrong_gradient"] * 3
        for d in point["fd_sweep"]["directions"]:
            assert d["signals"] == ["steady_error", "neighbours_match_the_gradient"]
    reasons = doc["hazard"]["reasons"]
    assert any(r.startswith("first point (prior_medians): FD step sweep") for r in reasons)
    assert any(r.startswith("ordinary point") for r in reasons)
    assert not any(r.startswith("only the") for r in reasons)


def _causes_of(rng, offset=0.0, wiggle=0.0, wavenumber=1e7, jump=0.0, jump_at=1e-4):
    """The causes at a random point of a random smooth function, in plain NumPy: ``offset`` is the
    gradient's relative error, ``wiggle`` the slope of a fine sine over the gradient."""
    theta, centre, w, e = rng.normal(size=(4, 4))
    w, e, phase = w / np.linalg.norm(w), e / np.linalg.norm(e), rng.uniform(0, 6)

    def smooth_gradient(x):
        return -(x - centre) + np.cos(x)

    size = np.linalg.norm(smooth_gradient(theta))

    def value(x):
        u = w @ (x - theta)
        fine = wiggle * size / wavenumber * np.sin(wavenumber * u + phase)
        return -0.5 * np.sum((x - centre) ** 2) + np.sum(np.sin(x)) + fine + jump * (u > jump_at)

    def gradient(x):
        fine = wiggle * size * w * np.cos(wavenumber * (w @ (x - theta)) + phase)
        return smooth_gradient(x) + fine + offset * size * e

    here, raw = gradient(theta), []
    for v in harness.unit_directions(theta, int(rng.integers(1 << 30))):
        near = []
        for s in gw.NEIGHBOUR_STEPS:
            row = {"step": s}
            for side, sign in (("plus", 1), ("minus", -1)):
                there = gradient(theta + sign * s * v)
                row[side] = float(there @ v)
                row[f"{side}_change"] = float(np.linalg.norm(there - here))
            near.append(row)
        steps = [
            {"step": h, "plus": float(value(theta + h * v)), "minus": float(value(theta - h * v))}
            for h in gw.SWEEP_STEPS
        ]
        raw.append({"analytic": float(here @ v), "steps": steps, "neighbours": near})
    sweep, _ = gw.derive_point(float(value(theta)), float(np.linalg.norm(here)), raw)
    return [d["cause"] for d in sweep["directions"]]


def test_a_right_gradient_of_a_finely_wiggling_function_is_not_called_wrong():
    # The wiggle is finer than most steps, so the differences settle on the slope without it.
    rng = np.random.default_rng(3)
    causes = [c for _ in range(300) for c in _causes_of(rng, wiggle=0.1, wavenumber=8.1e6)]
    assert causes.count("wrong_gradient") == 0
    assert causes.count("insufficient_evidence") > 0


def test_a_wrong_gradient_of_a_smooth_function_is_still_caught():
    rng = np.random.default_rng(4)
    causes = [c for _ in range(300) for c in _causes_of(rng, offset=10 ** rng.uniform(-2, 0))]
    assert causes.count("wrong_gradient") >= 0.99 * len(causes)


def test_a_wrong_gradient_beside_a_jump_is_not_called_rough():
    # The side without the jump has a clear slope, and the gradient is not it.
    rng = np.random.default_rng(5)
    causes = [c for _ in range(200) for c in _causes_of(rng, offset=0.3, jump=1e-3, jump_at=3e-7)]
    assert set(causes) == {"insufficient_evidence", "wrong_gradient"}
    # With the right gradient, the same jump is all there is to find.
    causes = [c for _ in range(200) for c in _causes_of(rng, jump=1e-3, jump_at=3e-7)]
    assert set(causes) == {"rough_function", None}


def test_agreement_needs_both_slopes_to_settle():
    for d in _directions(_doc(smooth)):
        assert d["agree"] is True
        for side in ("forward", "backward"):
            assert d[f"{side}_error"] <= gw.STEADY * abs(d[f"{side}_slope"])


def test_a_huge_gradient_still_has_a_length():
    assert harness._length(np.array([3e200, 4e200])) == pytest.approx(5e200)
    small = np.array([0.3, -0.7, 1.1])
    assert harness._length(small) == float(np.linalg.norm(small))


def test_a_gradient_wrong_only_at_a_special_point_says_so():
    def gradient(x):
        special = jnp.all(x == THETA)
        return jax.grad(smooth)(x) * jnp.where(special, 1.01, 1.0)

    doc = _doc(_with_gradient(smooth, gradient))
    assert _causes(doc) == ["wrong_gradient"] * 3
    for d in doc["fd_sweep"]["directions"]:
        assert d["signals"] == ["steady_error", "neighbours_match_the_differences"]
    assert doc["ordinary_point"]["fd_sweep"]["status"] == "pass"
    assert gw.fd_verdict(doc) == "fail"
    assert (
        "only the first point (prior_medians) fails; the other point passes"
        in doc["hazard"]["reasons"]
    )


def test_a_failure_only_at_the_ordinary_point_fails_the_witness():
    def gradient(x):
        return jax.grad(smooth)(x) * jnp.where(jnp.all(jnp.abs(x - THETA) < 4e-3), 1.0, 1.01)

    doc = _doc(_with_gradient(smooth, gradient))
    assert doc["fd_sweep"]["status"] == "pass"
    assert gw.fd_verdict(doc) == "fail" and doc["hazard"]["flag"] is True
    assert any(r.startswith("only the ordinary point") for r in doc["hazard"]["reasons"])
    first, ordinary = gw.exported_points(doc)
    assert (first["status"], ordinary["status"]) == ("pass", "fail")
    assert first["causes"] == [None] * 3 and None not in ordinary["causes"]


def _away(x):
    return jnp.any(jnp.abs(x - THETA) > 4e-3)


def _nan_away(f):
    return lambda x: f(x) + jnp.where(_away(x), jnp.nan, 0.0)


def test_an_ordinary_point_whose_likelihood_is_not_finite_is_not_a_pass():
    doc = _doc(_nan_away(smooth))
    # The large steps leave the finite region too: they are recorded as missing.
    assert doc["fd_sweep"]["directions"][0]["steps"][0]["plus"] is None
    assert doc["fd_sweep"]["status"] == "pass"
    ordinary = doc["ordinary_point"]
    assert ordinary["status"] == "not_assessed"
    assert ordinary["reason"] == "the likelihood is not finite there"
    assert gw.fd_verdict(doc) == "not_assessed"
    assert "ordinary point" in gw.not_assessed_reason(doc)


def test_a_point_that_was_not_assessed_exports_no_word_on_its_gradient():
    """Its gradient is NaN as well, and the witness keeps that. Pulse would read it as a failure."""
    doc = _doc(_with_gradient(_nan_away(smooth), _nan_away(jax.grad(smooth))))
    assert gw.validate(doc) == [] and doc["ordinary_point"]["gradient"]["finite"] is False
    assert gw.exported_points(doc)[1] == {
        "id": "ordinary",
        "description": gw.ORDINARY_POINT,
        "status": "not_assessed",
        "reason": "the likelihood is not finite there",
        "finite": None,
        "sweep_classes": None,
        "causes": None,
    }


def test_a_gradient_that_is_not_finite_at_the_ordinary_point_fails():
    doc = _doc(_with_gradient(smooth, _nan_away(jax.grad(smooth))))
    assert gw.validate(doc) == [] and doc["fd_sweep"]["status"] == "pass"
    ordinary = doc["ordinary_point"]
    assert ordinary["status"] == "assessed" and ordinary["gradient"]["finite"] is False
    assert ordinary["fd_sweep"]["reason"] == "non-finite gradient"
    assert gw.fd_verdict(doc) == "fail" and doc["hazard"]["flag"] is True
    assert any(
        r.startswith("ordinary point") and "non-finite gradient" in r
        for r in doc["hazard"]["reasons"]
    )


def test_an_error_at_the_ordinary_point_does_not_lose_the_run(monkeypatch):
    def broken(*args):
        raise ValueError("no solution there")

    monkeypatch.setattr(harness, "ordinary_point", broken)
    doc = _doc(smooth)
    assert gw.validate(doc) == [] and doc["fd_sweep"]["status"] == "pass"
    assert doc["ordinary_point"] == {
        "status": "not_assessed",
        "reason": "the check raised ValueError: no solution there",
    }
    assert gw.fd_verdict(doc) == "not_assessed" and doc["grad_over_forward"] > 0
    ordinary = gw.exported_points(doc)[1]
    assert ordinary["finite"] is None and ordinary["reason"].startswith("the check raised")


def test_a_failed_first_point_stays_a_failure_when_the_second_cannot_be_assessed():
    wrong = _with_gradient(smooth, lambda x: 1.01 * jax.grad(smooth)(x))
    doc = _doc(_nan_away(wrong))
    assert doc["ordinary_point"]["status"] == "not_assessed" and gw.fd_verdict(doc) == "fail"


def test_a_gradient_that_is_not_finite_at_the_first_point_fails():
    def gradient(x):
        return jax.grad(smooth)(x) + jnp.where(jnp.all(x == THETA), jnp.nan, 0.0)

    doc = _doc(_with_gradient(smooth, gradient))
    assert doc["gradient"]["finite"] is False and gw.fd_verdict(doc) == "fail"
    assert doc["continuity"]["status"] == doc["modes"]["status"] == "not_measured"
    assert doc["ordinary_point"]["fd_sweep"]["status"] == "pass"
    assert any("non-finite gradient" in r for r in doc["hazard"]["reasons"])


def test_a_likelihood_without_a_forward_mode_is_still_measured():
    doc = _doc(_with_gradient(smooth, jax.grad(smooth)))
    for point in (doc, doc["ordinary_point"]):
        assert point["modes"]["status"] == "not_applicable"
        assert "custom_vjp" in point["modes"]["reason"]
    assert gw.fd_verdict(doc) == "pass"


def test_forward_mode_can_be_switched_off():
    assert harness.forward_mode_requested(["x.py", "--gradient"])
    assert not harness.forward_mode_requested(["x.py", "--gradient", "--no-forward-mode"])
    doc = _doc(smooth, forward_mode=False)
    assert doc["modes"]["status"] == "not_measured" and gw.fd_verdict(doc) == "pass"


def test_disagreeing_modes_are_recorded_and_change_no_verdict():
    rows = [{"forward": 1.0, "reverse": 1.0 + 1e-9}, {"forward": 2.0, "reverse": 2.0}]
    assert gw.modes_status(rows, 3.0) == "agree"
    rows[0]["forward"] = 1.1
    assert gw.modes_status(rows, 3.0) == "differ"
    rows[0]["forward"] = None
    assert gw.modes_status(rows, 3.0) == "differ"


def _steps(doc, i=0):
    return doc["fd_sweep"]["directions"][i]["steps"]


TAMPERS = {
    "a side": lambda d: _steps(d)[3].update(plus=_steps(d)[3]["plus"] + 1e-3),
    "a central difference": lambda d: _steps(d)[3].update(central=1.0),
    "a missing step": lambda d: _steps(d).pop(),
    "a class": lambda d: d["fd_sweep"]["directions"][0].update({"class": "agree"}),
    "a cause": lambda d: d["fd_sweep"]["directions"][0].update(cause="rough_function"),
    "a signal": lambda d: d["fd_sweep"]["directions"][0].update(signals=[]),
    "the sweep status": lambda d: d["fd_sweep"].update(status="pass"),
    "the noise floor": lambda d: d["continuity"].update(noise_floor=1.0),
    "the continuity status": lambda d: d["continuity"].update(status="failed"),
    "a one-sided slope": lambda d: _directions(d)[1].update(forward_slope=0.0),
    "a neighbour": lambda d: _directions(d)[1]["neighbours"][2].update(plus=1e3),
    "the value": lambda d: d["fd_sweep"].update(value=0.0),
    "the gradient's length": lambda d: d["gradient"].update(l2_norm=1e-3),
    "the second point's class": lambda d: d["ordinary_point"]["fd_sweep"]["directions"][0].update(
        {"class": "agree"}
    ),
    "the second point": lambda d: d.pop("ordinary_point"),
    "the second point's offset": lambda d: d["ordinary_point"]["offset"].update(smallest=0.0),
    "a silent second point": lambda d: d["ordinary_point"].update(status="not_assessed"),
    "the modes": lambda d: d["modes"].update(status="agree", directions=[]),
    "a negative error": lambda d: d["fd"].update(max_rel_error=-1.0),
    "no parameters": lambda d: d.update(n_parameters=0),
    "the fd rule": lambda d: d["fd"]["rule"].update(tolerance=1.0),
    "the sweep rule": lambda d: d["fd_sweep"]["rule"].update(run=1),
    "the second point's rule": lambda d: d["ordinary_point"]["rule"].update(scale=1.0),
    "the hazard": lambda d: d["hazard"]["reasons"].pop(),
}


@pytest.fixture(scope="module")
def wrong_doc():
    return _doc(_with_gradient(smooth, lambda x: 1.01 * jax.grad(smooth)(x)))


@pytest.mark.parametrize("what", TAMPERS)
def test_a_tampered_witness_is_refused(wrong_doc, what):
    assert gw.validate(wrong_doc) == []
    bad = json.loads(json.dumps(wrong_doc))
    TAMPERS[what](bad)
    assert gw.validate(bad) != []


def _places(node, path=()):
    """Every key path in a witness (the first two entries of each list are enough)."""
    items = node.items() if isinstance(node, dict) else list(enumerate(node))[:2]
    for key, child in items:
        yield (*path, key)
        if isinstance(child, dict | list):
            yield from _places(child, (*path, key))


def test_a_malformed_witness_is_refused_without_an_exception(wrong_doc):
    v2 = {k: v for k, v in wrong_doc.items() if k not in gw.V3_KEYS} | {"version": 2}
    v2["hazard"] = gw.hazard(v2["grad_over_forward"], "fail", _classes(v2))
    for doc in (wrong_doc, v2):
        assert gw.validate(doc) == []
        for path in _places(doc):
            for new in ("remove", None, "text", 3, [], {}, [1]):
                bad = json.loads(json.dumps(doc))
                node = bad
                for key in path[:-1]:
                    node = node[key]
                if new == "remove":
                    del node[path[-1]]
                else:
                    node[path[-1]] = new
                assert isinstance(gw.validate(bad), list)
    for key in ("grad_over_forward", "gradient", "fd", "fd_sweep"):
        assert gw.validate({k: v for k, v in wrong_doc.items() if k != key}) != []
    for bad in (
        {"gradient": 3},
        {"ordinary_point": {**wrong_doc["ordinary_point"], "fd_sweep": 3}},
    ):
        assert gw.validate({**wrong_doc, **bad}) != []


def test_an_older_version_cannot_carry_the_new_blocks(wrong_doc):
    old = {**wrong_doc, "version": 2}
    old["hazard"] = gw.hazard(old["grad_over_forward"], "fail", _classes(old))
    assert any("version-3" in e for e in gw.validate(old))
    old = {k: v for k, v in old.items() if k not in gw.V3_KEYS}
    assert gw.validate(old) == [] and gw.fd_verdict(old) == "fail"


def test_run_gradient_places_a_solver_variant_in_its_own_folder(tmp_path, monkeypatch):
    # Another test file sets it for the whole run, and a smoke run writes no witness.
    monkeypatch.delenv("AUTOLENS_PROFILING_SMOKE", raising=False)
    pytest.importorskip("autolens")
    cell = tmp_path / "results/point_source_image/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu"
    kwargs = {
        "dataset_type": "point_source_image",
        "variant": "image_plane",
        "instrument": "simple",
        "setup_id": "jax_cpu_na_fp64",
        "point": harness.POINT_PRIOR_MEDIANS,
        "n_repeats": 1,
        "vmap_batch": None,
        "model_variant": "certified",
    }
    written = harness.run_gradient(
        smooth, THETA, path=cell / "certified" / "gradient.json", **kwargs
    )
    assert written == cell / "certified" / "gradient.json"
    doc = json.loads(written.read_text())
    assert doc["host_class"] == "hpc_ral_cpu" and doc["resources"]["engine"] == "jax"
    with pytest.raises(SystemExit, match="certified model variant"):
        harness.run_gradient(smooth, THETA, path=cell / "gradient.json", **kwargs)


def test_a_recorded_exception_has_no_traceback_and_no_local_path():
    def callback(x):
        raise ValueError(f"solver failed in {__file__}")

    @jax.jit
    def f(x):
        return jax.pure_callback(callback, jax.ShapeDtypeStruct((), jnp.float64), x)

    with pytest.raises(Exception) as caught:
        f(jnp.float64(1.0)).block_until_ready()
    text = harness._exception_text(caught.value)
    assert text.endswith("ValueError: solver failed in test_second_point.py")
    assert "Traceback" not in text and "/" not in text and "\n" not in text
    assert harness._exception_text(TypeError("no forward rule: a/b\nmore")) == (
        "TypeError: no forward rule: a/b"
    )
    assert harness._exception_text(RuntimeError()) == "RuntimeError"


def test_a_result_does_not_share_the_rule_constants():
    doc = harness.measure(lambda x: -jnp.sum(x**2), jnp.ones(2), n_repeats=1, vmap_batch=None)
    for block, rule in (
        (doc["fd"], gw.FD_RULE),
        (doc["fd_sweep"], gw.SWEEP_RULE),
        (doc["ordinary_point"], gw.ORDINARY_RULE),
    ):
        assert block["rule"] == rule and block["rule"] is not rule
