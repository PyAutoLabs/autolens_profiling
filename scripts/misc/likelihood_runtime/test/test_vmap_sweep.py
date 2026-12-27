"""Tests for the vmap batch sweep (autolens_profiling#596)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


def _profiling_root() -> Path:
    for path in Path(__file__).resolve().parents:
        if (path / "ruff.toml").is_file():
            return path
    raise RuntimeError("autolens_profiling root (ruff.toml) not found")


ROOT = _profiling_root()
for _path in (ROOT, ROOT / "scripts" / "misc"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from likelihood_runtime import vmap_sweep as vs  # noqa: E402

POINT_SOURCE_MAP = (
    ROOT / "results/misc/likelihood_breakdown/point_source_image"
    "/gpu_bottleneck_map_hpc_ral_a100_fp64.json"
)


def _likelihood(params):
    return -0.5 * ((params["a"] - 1.0) ** 2 + (params["b"] ** 2).sum())


def _params():
    import jax.numpy as jnp

    return {"a": jnp.asarray(2.0), "b": jnp.arange(3.0)}


class _Model:
    """The two calls the sweep makes on a PyAutoFit model."""

    prior_count = 2

    def vector_from_unit_vector(self, unit):
        return [10.0 * u for u in unit]


def test_fit_recovers_a_known_line():
    fit = vs.fit_batch_times({b: 0.010 + 0.002 * b for b in (1, 2, 4, 8, 16)})
    assert fit["fixed_s"] == pytest.approx(0.010)
    assert fit["extra_s"] == pytest.approx(0.002)
    assert fit["gain"] == pytest.approx(6.0)
    assert vs.fit_error(fit, 12, 0.034) == pytest.approx(0.0, abs=1e-12)
    assert vs.fit_error(fit, 12, 0.017) == pytest.approx(1.0)


def test_fit_reproduces_the_point_source_estimate():
    rows = json.loads(POINT_SOURCE_MAP.read_text())["vmap"]["rows"]
    fit = vs.fit_batch_times(
        {int(b): row["stats_per_batch"]["median_ms"] / 1e3 for b, row in rows.items()}
    )
    assert fit["batches"] == [1, 4, 16, 64, 256]
    assert fit["fixed_s"] * 1e3 == pytest.approx(1.04, abs=0.01)
    assert fit["extra_s"] * 1e6 == pytest.approx(8.2, abs=0.1)
    assert fit["gain"] == pytest.approx(126, abs=2)


def test_fit_without_a_usable_slope():
    assert vs.fit_batch_times({1: 0.1}) is None
    assert vs.fit_batch_times({1: 0.2, 2: 0.1})["gain"] is None


def test_flags_are_read_beside_the_cells_own():
    argv = ["--instrument", "hst", "--vmap-batches", "8,1,2", "--vmap-holdout=6"]
    assert vs.sweep_requested(argv)
    args = vs.parse_sweep_args(argv)
    assert args.vmap_batches == (1, 2, 8)
    assert args.vmap_holdout == (6,)
    assert args.vmap_timed == 50
    assert not vs.sweep_requested(["--instrument", "hst", "--vmap-probe"])


@pytest.mark.parametrize(
    "argv",
    [
        ["--vmap-batches", "4"],
        ["--vmap-batches", "0,4"],
        ["--vmap-batches", "a,4"],
        ["--vmap-batches", "1,4", "--vmap-holdout", "4"],
        ["--vmap-batches", "1,4", "--vmap-timed", "0"],
        ["--vmap-batches", "1,4", "--vmap-draws", "-1"],
    ],
)
def test_bad_flags_are_refused(argv):
    with pytest.raises(SystemExit):
        vs.parse_sweep_args(argv)


@pytest.mark.parametrize("name", sorted(vs.ROWS_OF_RECORD))
def test_a_row_of_record_is_never_written(tmp_path, name):
    with pytest.raises(SystemExit, match="row of record"):
        vs.sweep_path(tmp_path / name)


def test_the_output_must_be_named():
    with pytest.raises(SystemExit, match="--output-path"):
        vs.sweep_path(None)


def test_measure_times_every_batch_and_fits_only_the_fitted_ones():
    doc = vs.measure(
        _likelihood,
        _params(),
        batches=(1, 2, 4),
        holdout=(3,),
        n_timed=3,
    )
    assert list(doc["rows"]) == ["1", "2", "3", "4"]
    assert [r["fitted"] for r in doc["rows"].values()] == [True, True, False, True]
    assert doc["fit"]["batches"] == [1, 2, 4]
    assert all("fit_error" in r and r["n_timed"] == 3 for r in doc["rows"].values())
    assert doc["reference_log_likelihood"] == pytest.approx(-3.0)
    assert doc["stopped_at"] is None


def test_different_models_share_one_program_with_the_copies():
    vectors = vs.model_vectors(_Model(), 4)
    assert vectors.shape == (4, 2)
    assert (vectors == vs.model_vectors(_Model(), 4)).all()
    assert ((vectors >= 2.5) & (vectors <= 7.5)).all()
    doc = vs.different_models(lambda v: -(v**2).sum(), vectors, n_timed=3)
    assert doc["batch"] == doc["n_distinct_values"] == 4
    assert doc["n_non_finite"] == 0
    assert doc["copies"]["n_timed"] == doc["different"]["n_timed"] == 3
    assert doc["different_over_copies"] > 0


def test_different_models_record_running_out_of_memory(monkeypatch):
    def full(f, batched):
        raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")

    monkeypatch.setattr(vs, "_compile_batch", full)
    doc = vs.different_models(lambda v: v.sum(), vs.model_vectors(_Model(), 2), n_timed=1)
    assert doc["batch"] == 2
    assert "RESOURCE_EXHAUSTED" in doc["error"]


def test_out_of_memory_ends_the_sweep_and_keeps_the_smaller_batches(monkeypatch):
    real = vs._time_batch

    def limited(f, batched, *, n_timed):
        if batched["a"].shape[0] >= 4:
            raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")
        return real(f, batched, n_timed=n_timed)

    monkeypatch.setattr(vs, "_time_batch", limited)
    doc = vs.measure(_likelihood, _params(), batches=(1, 2, 4, 8), n_timed=2)
    assert list(doc["rows"]) == ["1", "2"]
    assert doc["stopped_at"]["batch"] == 4
    assert doc["fit"]["batches"] == [1, 2]


def test_other_errors_are_raised(monkeypatch):
    def broken(f, batched, *, n_timed):
        raise ValueError("not a memory error")

    monkeypatch.setattr(vs, "_time_batch", broken)
    with pytest.raises(ValueError, match="not a memory error"):
        vs.measure(_likelihood, _params(), batches=(1, 2), n_timed=1)
