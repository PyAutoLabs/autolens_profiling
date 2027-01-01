"""``step_hunt`` on functions whose steps are known."""

import numpy as np
import pytest
from hazards import step_hunt


def hunt(f):
    return step_hunt.hunt(lambda models: [f(x) for x in models[:, 0]], [0.0], [1.0], ["x"])[0]


def test_a_small_step_on_a_large_range_is_found_and_measured():
    row = hunt(lambda x: -1000 * x**2 + (0.05 if x > 0.1234567 else 0.0))
    steps = [r for r in row["followed"] if r["is_step"]]
    assert steps and all(r["at"] == pytest.approx(0.1234567, abs=1e-7) for r in steps)
    assert steps[0]["step"] == pytest.approx(0.05, rel=1e-2)
    assert steps[0]["width"] < 1e-8


def test_a_steep_smooth_function_and_a_kink_have_no_step():
    assert not any(r["is_step"] for r in hunt(lambda x: -1e4 * (x - 0.3) ** 2)["followed"])
    assert not any(r["is_step"] for r in hunt(lambda x: -100 * abs(x - 0.3))["followed"])


def test_a_fast_continuous_change_reports_its_width():
    row = hunt(lambda x: np.tanh((x - 0.2) / 1e-6))
    step = max(row["followed"], key=lambda r: r["step"])
    assert step["is_step"] and 1e-7 < step["width"] < 1e-5


def test_a_model_without_a_value_is_not_a_step():
    row = hunt(lambda x: np.nan if x > 0.5 else -(x**2))
    assert row["walk"][-1] is None
    assert not any(r["is_step"] for r in row["followed"])


@pytest.mark.parametrize("interval", range(8))
def test_a_step_is_seen_in_every_interval(interval):
    values = np.where(np.arange(9) > interval, 1.0, 0.0)
    assert np.argmax(step_hunt.excess(values)) == interval
    assert step_hunt.excess(values)[interval] == pytest.approx(1.0)
