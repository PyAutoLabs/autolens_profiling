"""The gradient comparison behind the decision of `mge_gradient.py`."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from likelihood_breakdown.mge_gradient import gradient_difference  # noqa: E402


def test_each_gradient_is_judged_against_its_own_largest_component():
    old = np.array([[1.0e6, 1.0], [2.0, -4.0]])
    new = np.array([[1.0e6, 2.0], [2.0, -5.0]])

    assert gradient_difference(old, new) == pytest.approx([1.0e-6, 0.25])
