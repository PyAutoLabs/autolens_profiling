"""A simulated interferometer dataset is simulated again if its preset has another noise level now."""

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_ROOT))

import _profile_cli  # noqa: E402
from instruments.interferometer import INSTRUMENTS  # noqa: E402


@pytest.mark.parametrize(
    "instrument, noise, expected",
    [
        ("sma", INSTRUMENTS["sma"]["noise_sigma"], []),
        ("sma", 1000.0, ["sma"]),
        ("hannah", 1000.0, []),  # not a preset, so there is nothing to compare with
    ],
)
def test_an_old_noise_level_is_simulated_again(tmp_path, monkeypatch, instrument, noise, expected):
    from astropy.io import fits

    monkeypatch.delenv("PYAUTO_SMALL_DATASETS", raising=False)
    fits.writeto(tmp_path / "noise_map.fits", np.full((190, 2), noise))
    simulated = []
    monkeypatch.setattr(
        _profile_cli, "_run_simulator", lambda *args, **kwargs: simulated.append(args[2])
    )
    _profile_cli.auto_simulate_if_missing(
        tmp_path, dataset_type="interferometer", instrument=instrument, workspace_root=_ROOT
    )
    assert simulated == expected
