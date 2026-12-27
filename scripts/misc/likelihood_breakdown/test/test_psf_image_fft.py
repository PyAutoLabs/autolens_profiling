"""The paired summary that decides `psf_image_fft.py`, on hand-made timings."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psf_image_fft


def test_paired_summary_takes_the_median_over_draws_not_the_ratio_of_medians():
    out = psf_image_fft.paired_summary(
        old=[1.0, 2.0, 10.0],
        new=[0.5, 1.8, 11.0],
        old_values=[-100.0, 200.0, 50.0],
        new_values=[-100.0, 200.0, 50.002],
        reference=[1.0] * 9 + [2.0],
    )
    assert out["saving_median"] == pytest.approx(0.1)
    assert out["saving_worst_draw"] == pytest.approx(-0.1)
    assert out["whole_call_ms_median"] == {"old": 2000.0, "new": 1800.0}
    assert out["max_relative_difference"] == pytest.approx(1e-5)
    assert out["reference_p90_over_p10"] == pytest.approx(1.1)
