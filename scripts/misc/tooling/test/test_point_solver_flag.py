"""``--point-solver`` (autolens_profiling#545): the certified solver as a point / cluster cell option.

The flag defaults to the triangle ``PointSolver`` (every committed canonical row keeps its name and
place); ``certified`` appends ``_certsolver`` and the row is placed as the cell's ``certified``
model variant, which the catalogue keys separately. Older legacy stems that merely contain the word
``certified`` keep their day-zero placement. Fixtures only: no cell script is run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "misc"))
sys.path.insert(0, str(ROOT / "scripts" / "misc" / "tooling"))
import build_migration_map as mm  # noqa: E402
import catalogue_lifecycle as lc  # noqa: E402
from likelihood_breakdown import point_solvers  # noqa: E402

import _profile_cli as pc  # noqa: E402

CELL_SCRIPTS = (
    "scripts/point_source_image/image_plane/likelihood_runtime.py",
    "scripts/point_source_image/image_plane/likelihood_breakdown.py",
    "scripts/cluster/image_plane/likelihood_breakdown.py",
    "scripts/misc/likelihood_breakdown/cluster_standard.py",
)


def test_the_flag_defaults_to_the_triangle_solver():
    assert pc.parse_profile_cli(argv=[]).point_solver == "triangle"
    assert pc.parse_profile_cli(argv=["--point-solver", "certified"]).point_solver == "certified"
    assert pc.POINT_SOLVERS[0] == "triangle"
    assert set(pc.POINT_SOLVERS) == set(point_solvers.SOLVER_CLASSES)


def test_an_unknown_solver_is_refused(capsys):
    with pytest.raises(SystemExit):
        pc.parse_profile_cli(argv=["--point-solver", "grid"])
    assert "invalid choice" in capsys.readouterr().err


def test_certified_rows_are_suffixed_and_triangle_rows_keep_their_name(tmp_path):
    triangle = pc.parse_profile_cli(argv=["--output-dir", str(tmp_path)])
    path, _ = pc.resolve_output_paths(triangle, tmp_path, "image_plane_summary_v1")
    assert path.name == "image_plane_summary_v1.json"
    certified = pc.parse_profile_cli(
        argv=["--output-dir", str(tmp_path), "--point-solver", "certified"]
    )
    path, png = pc.resolve_output_paths(
        certified, tmp_path, "image_plane_summary_v1", solves_points=True
    )
    assert path.name == "image_plane_summary_v1_certsolver.json"
    assert png.name == "image_plane_summary_v1_certsolver.png"
    named = pc.parse_profile_cli(
        argv=[
            "--output-dir",
            str(tmp_path),
            "--config-name",
            "hpc_ral_cpu_fp64",
            "--point-solver",
            "certified",
        ]
    )
    path, _ = pc.resolve_output_paths(
        named, tmp_path, "image_plane_summary_v1", cell="image_plane", solves_points=True
    )
    assert path.name == "image_plane_hpc_ral_cpu_fp64_certsolver.json"


def test_a_cell_without_a_point_solver_refuses_certified(tmp_path):
    # A source-plane / imaging cell would otherwise write its normal likelihood as a
    # mislabelled ``certified`` row.
    certified = pc.parse_profile_cli(
        argv=["--output-dir", str(tmp_path), "--point-solver", "certified"]
    )
    with pytest.raises(SystemExit, match="no image-plane point solver"):
        pc.resolve_output_paths(certified, tmp_path, "source_plane_summary_v1")
    explicit = pc.parse_profile_cli(
        argv=["--output-path", str(tmp_path / "row.json"), "--point-solver", "certified"]
    )
    with pytest.raises(SystemExit, match="no image-plane point solver"):
        pc.resolve_output_paths(explicit, tmp_path, "source_plane_summary_v1")
    # The triangle default needs no opt-in.
    pc.resolve_output_paths(
        pc.parse_profile_cli(argv=["--output-dir", str(tmp_path)]), tmp_path, "x_v1"
    )


@pytest.mark.parametrize(
    "legacy, expected",
    [
        (
            "results/runtime/cluster/image_plane/simple/image_plane_hpc_ral_cpu_fp64_certsolver.json",
            "results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/certified/runtime.json",
        ),
        (
            "results/runtime/cluster/image_plane/simple/image_plane_hpc_ral_cpu_fp64.json",
            "results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/runtime.json",
        ),
        (
            "results/breakdown/point_source_image/image_plane_hpc_a100_fp64_certsolver.json",
            "results/point_source_image/image_plane/simple/jax_gpu_na_fp64/hpc_a100/certified/"
            "breakdown.json",
        ),
    ],
)
def test_certified_rows_are_the_certified_model_variant(legacy, expected):
    new, kind = mm.destination(ROOT, legacy, {"instrument": "simple", "use_mixed_precision": False})
    assert (kind, new) == ("mirrored", expected)
    facts = lc.mirrored(new)
    assert facts["model_variant"] == ("certified" if "certsolver" in legacy else "default")


def test_older_stems_with_the_word_certified_keep_their_day_zero_placement():
    # The token is ``certsolver``: ``certified`` alone appears in legacy imaging stems.
    assert "certified" not in mm.MODEL_VARIANT_TOKENS
    assert mm.MODEL_VARIANT_TOKENS["certsolver"] == "certified"


def test_certified_refuses_mixed_precision():
    cli = pc.parse_profile_cli(argv=["--point-solver", "certified", "--use-mixed-precision"])
    assert point_solvers.CANNOT_RUN["mixed precision"] in point_solvers.precision_refusals(cli)
    with pytest.raises(SystemExit, match="cannot run this cell"):
        point_solvers.refuse_if_needed(cli)
    # The triangle default is never refused.
    point_solvers.refuse_if_needed(pc.parse_profile_cli(argv=["--use-mixed-precision"]))


def test_unknown_solver_kinds_raise():
    class _Cli:
        point_solver = "grid"

    with pytest.raises(ValueError):
        point_solvers.solver_kind(_Cli())
    assert point_solvers.solver_kind(object()) == "triangle"


@pytest.mark.parametrize("script", CELL_SCRIPTS)
def test_every_wired_cell_builds_its_solver_through_point_solvers(script):
    text = (ROOT / script).read_text()
    assert "point_solvers" in text
    assert "solves_points=" in text
    assert "al.PointSolver.for_grid(" not in text
