"""The bisection of ``point_source_image_loss``."""

import pytest
from hazards.point_source_image_loss import crossing


def test_crossing_brackets_the_change_of_the_count():
    low, high = crossing(lambda t: 4 if t < 0.3 else 2, 0.0, 1.0)
    assert low < 0.3 <= high and high - low <= 1e-10


def test_crossing_refuses_an_interval_without_one():
    with pytest.raises(ValueError, match="does not change"):
        crossing(lambda t: 4, 0.0, 1.0)
