"""``--point-solver`` (autolens_profiling#545): the certified solver as a point / cluster cell option.

Without the flag a cell runs its canonical solver (``catalogue/solver_changes.json``: the cluster
image-plane cell is ``certified`` since 2026-12-06, the point-source image-plane cell ``triangle``);
that solver's row keeps the cell's name and default place. The other solver appends
``_certsolver`` / ``_trisolver`` and is placed as its ``certified`` / ``triangle`` model variant,
which the catalogue keys separately. Older legacy stems that merely contain the word ``certified``
keep their day-zero placement. Fixtures only: no cell script is run.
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
    "scripts/point_source_image/image_plane/likelihood_runtime_solved.py",
    "scripts/point_source_image/image_plane/likelihood_breakdown.py",
    "scripts/cluster/image_plane/likelihood_breakdown.py",
    "scripts/misc/likelihood_breakdown/cluster_standard.py",
)


def test_without_the_flag_each_cell_runs_its_canonical_solver():
    assert pc.parse_profile_cli(argv=[]).point_solver is None
    assert pc.parse_profile_cli(argv=["--point-solver", "certified"]).point_solver == "certified"
    assert set(pc.POINT_SOLVERS) == set(point_solvers.SOLVER_CLASSES)
    assert set(pc.POINT_SOLVER_TOKENS) == set(point_solvers.SOLVER_CLASSES)
    assert point_solvers.canonical("cluster/image_plane") == "certified"
    assert point_solvers.canonical("point_source_image/image_plane") == "triangle"
    assert point_solvers.canonical("imaging/mge") == "triangle"
    default = pc.parse_profile_cli(argv=[])
    assert point_solvers.resolve(default, "cluster/image_plane").point_solver == "certified"
    assert (
        point_solvers.resolve(default, "point_source_image/image_plane").point_solver == "triangle"
    )
    explicit = pc.parse_profile_cli(argv=["--point-solver", "triangle"])
    assert point_solvers.resolve(explicit, "cluster/image_plane").point_solver == "triangle"


def test_the_solver_change_is_declared_and_noted():
    import build_dashboard as bd

    (change,) = [c for c in lc.SOLVER_CHANGE_ENTRIES if c["dataset_type"] == "cluster"]
    assert (change["variant"], change["from"], change["to"]) == (
        "image_plane",
        "triangle",
        "certified",
    )
    assert change["date"] == "2026-12-06"
    default = lc.solver_change_notes("cluster", "image_plane", "default")
    assert len(default) == 1 and default[0].startswith("point_solver_change: 2026-12-06")
    assert lc.solver_change_notes("cluster", "image_plane", "triangle")[0].startswith(
        "point_solver_variant:"
    )
    assert lc.solver_change_notes("cluster", "image_plane", "certified") == []
    assert lc.solver_change_notes("point_source_image", "image_plane", "default") == []
    identity = {"likelihood": "cluster/image_plane", "model_variant": "default"}
    assert bd.solver_change_notes(identity) == default
    assert bd.solver_change_notes(None) == []


def test_an_unknown_solver_is_refused(capsys):
    with pytest.raises(SystemExit):
        pc.parse_profile_cli(argv=["--point-solver", "grid"])
    assert "invalid choice" in capsys.readouterr().err


def test_the_non_canonical_solver_is_suffixed_and_the_canonical_keeps_the_name(tmp_path):
    triangle = pc.parse_profile_cli(argv=["--output-dir", str(tmp_path)])
    path, _ = pc.resolve_output_paths(
        triangle, tmp_path, "image_plane_summary_v1", canonical_solver="triangle"
    )
    assert path.name == "image_plane_summary_v1.json"
    certified = pc.parse_profile_cli(
        argv=["--output-dir", str(tmp_path), "--point-solver", "certified"]
    )
    path, _ = pc.resolve_output_paths(
        certified, tmp_path, "image_plane_summary_v1", canonical_solver="certified"
    )
    assert path.name == "image_plane_summary_v1.json"
    explicit_triangle = pc.parse_profile_cli(
        argv=["--output-dir", str(tmp_path), "--point-solver", "triangle"]
    )
    path, _ = pc.resolve_output_paths(
        explicit_triangle, tmp_path, "image_plane_summary_v1", canonical_solver="certified"
    )
    assert path.name == "image_plane_summary_v1_trisolver.json"
    path, png = pc.resolve_output_paths(
        certified, tmp_path, "image_plane_summary_v1", canonical_solver="triangle"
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
        named, tmp_path, "image_plane_summary_v1", cell="image_plane", canonical_solver="triangle"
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
            "results/runtime/cluster/image_plane/simple/image_plane_hpc_ral_cpu_fp64_trisolver.json",
            "results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/triangle/runtime.json",
        ),
        (
            "results/runtime/point_source_image/image_plane_solved/"
            "image_plane_solved_hpc_ral_cpu_fp64_certsolver.json",
            "results/point_source_image/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/certified/"
            "runtime.json",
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
    expected = (
        "certified"
        if "certsolver" in legacy
        else "triangle"
        if "trisolver" in legacy
        else "default"
    )
    assert facts["model_variant"] == expected


def test_older_stems_with_the_word_certified_keep_their_day_zero_placement():
    # The token is ``certsolver``: ``certified`` alone appears in legacy imaging stems.
    assert "certified" not in mm.MODEL_VARIANT_TOKENS
    assert mm.MODEL_VARIANT_TOKENS["certsolver"] == "certified"
    assert mm.MODEL_VARIANT_TOKENS["trisolver"] == "triangle"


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
    assert "canonical_solver=" in text
    assert "point_solvers.resolve(" in text
    assert "al.PointSolver.for_grid(" not in text


def test_a_gradient_of_the_other_solver_is_that_solvers_model_variant():
    """``--gradient --point-solver`` (#579): the canonical solver's row is the cell's default."""
    assert point_solvers.model_variant("certified", "point_source_image/image_plane") == "certified"
    assert point_solvers.model_variant("triangle", "point_source_image/image_plane") is None
    # The cluster's canonical solver is the certified one.
    assert point_solvers.model_variant("certified", "cluster/image_plane") is None
    assert point_solvers.model_variant("triangle", "cluster/image_plane") == "triangle"


@pytest.mark.parametrize(
    "script",
    (
        "scripts/point_source_image/image_plane/likelihood_runtime_solved.py",
        "scripts/misc/likelihood_breakdown/cluster_standard.py",
    ),
)
def test_every_wired_gradient_builds_and_places_its_solver_through_point_solvers(script):
    text = (ROOT / script).read_text()
    assert "point_solvers.resolve(" in text and "point_solvers.build(" in text
    assert "model_variant=point_solvers.model_variant(" in text
    assert "al.PointSolver.for_grid(" not in text


def test_the_solved_cell_times_the_certified_solver_beside_the_triangle_one(tmp_path, monkeypatch):
    """Without any x64 setting of its own, it writes the certified row under its own name and pin."""
    import json
    import subprocess

    # In smoke mode a cell exits before it reads its options; other test files switch it on.
    monkeypatch.delenv("AUTOLENS_PROFILING_SMOKE", raising=False)
    monkeypatch.delenv("JAX_ENABLE_X64", raising=False)
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/point_source_image/image_plane/likelihood_runtime_solved.py"),
            "--point-solver",
            "certified",
            "--no-fit-png",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    (row,) = tmp_path.glob("image_plane_solved_summary_*_certsolver.json")
    doc = json.loads(row.read_text())
    assert doc["point_solver"]["class"] == "CertifiedPointSolver"
    assert doc["fit_positions_cls"] == "FitPositionsImagePairAllSolved"
    assert doc["pinned_expected"] == pytest.approx(7.73349934893062, rel=1e-12)
    assert doc["pinned_drift"] == []


# --------------------------------------------------- --certified-settings (autolens_profiling#551)


def test_certified_settings_default_is_unchanged(tmp_path):
    assert pc.parse_profile_cli(argv=[]).certified_settings == "default"
    assert set(pc.CERTIFIED_SETTINGS) == set(point_solvers.CERTIFIED_SETTINGS_SOURCES)
    # A default row keeps its name (and so its place) whether or not the cell passes settings.
    cli = pc.parse_profile_cli(argv=["--output-dir", str(tmp_path)])
    for passed in (None, "default"):
        path, _ = pc.resolve_output_paths(
            cli,
            tmp_path,
            "image_plane_summary_v1",
            canonical_solver="certified",
            certified_settings=passed,
        )
        assert path.name == "image_plane_summary_v1.json"


def test_fallback_settings_are_their_own_model_variant(tmp_path):
    cli = pc.parse_profile_cli(
        argv=["--output-dir", str(tmp_path), "--certified-settings", "fallback"]
    )
    path, _ = pc.resolve_output_paths(
        cli,
        tmp_path,
        "image_plane_summary_v1",
        canonical_solver="certified",
        certified_settings="fallback",
    )
    assert path.name == "image_plane_summary_v1_certfallback.json"
    # On a canonical-triangle cell the settings token replaces the solver token.
    explicit = pc.parse_profile_cli(
        argv=[
            "--output-dir",
            str(tmp_path),
            "--point-solver",
            "certified",
            "--certified-settings",
            "fallback",
        ]
    )
    path, _ = pc.resolve_output_paths(
        explicit,
        tmp_path,
        "image_plane_summary_v1",
        canonical_solver="triangle",
        certified_settings="fallback",
    )
    assert path.name == "image_plane_summary_v1_certfallback.json"
    assert mm.MODEL_VARIANT_TOKENS["certfallback"] == "certified_fallback"
    legacy = (
        "results/runtime/cluster/image_plane/simple/image_plane_hpc_ral_cpu_fp64_certfallback.json"
    )
    new, kind = mm.destination(ROOT, legacy, {"instrument": "simple", "use_mixed_precision": False})
    assert kind == "mirrored"
    assert new == (
        "results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/certified_fallback/"
        "runtime.json"
    )
    assert lc.mirrored(new)["model_variant"] == "certified_fallback"


def test_a_cell_that_does_not_build_fallback_settings_refuses_them(tmp_path):
    cli = pc.parse_profile_cli(
        argv=["--output-dir", str(tmp_path), "--certified-settings", "fallback"]
    )
    with pytest.raises(SystemExit, match="does not build the certified solver"):
        pc.resolve_output_paths(
            cli, tmp_path, "image_plane_summary_v1", canonical_solver="certified"
        )
    with pytest.raises(SystemExit, match="does not build the certified solver"):
        point_solvers.refuse_if_needed(point_solvers.resolve(cli, "cluster/image_plane"))
    # The triangle solver has no certified settings.
    triangle = pc.parse_profile_cli(
        argv=["--point-solver", "triangle", "--certified-settings", "fallback"]
    )
    with pytest.raises(SystemExit, match="needs the certified solver"):
        point_solvers.refuse_settings_if_unsupported(triangle, supported=True)
    point_solvers.refuse_settings_if_unsupported(
        point_solvers.resolve(cli, "cluster/image_plane"), supported=True
    )


def test_fallback_settings_are_built_by_the_library_fallback():
    import autolens as al

    grid = al.Grid2D.uniform(shape_native=(20, 20), pixel_scales=1.0)
    default = point_solvers.build(
        "certified", grid, triangle_kwargs={}, magnification_threshold=0.1
    )
    fallback = point_solvers.build(
        "certified",
        grid,
        triangle_kwargs={},
        magnification_threshold=0.1,
        certified_settings="fallback",
    )
    assert fallback.tree_flatten()[1] == default.fallback().tree_flatten()[1]
    assert fallback.stop_scale == pytest.approx(default.stop_scale / 4.0)
    assert (fallback.slot_rule, fallback.repair) == ("R7B", False)
    assert (fallback.scale, fallback.magnification_threshold) == (
        default.scale,
        default.magnification_threshold,
    )
    block = point_solvers.record(
        "certified", fallback, revision=False, certified_settings="fallback"
    )
    assert block["certified_settings"] == "fallback"
    assert block["settings"]["slot_rule"] == "R7B"
    assert "fallback()" in block["settings"]["defaults"]
    # Default rows keep their pre-#551 block.
    assert "certified_settings" not in point_solvers.record("certified", default, revision=False)
    with pytest.raises(ValueError):
        point_solvers.build(
            "triangle",
            grid,
            triangle_kwargs={},
            magnification_threshold=0.1,
            certified_settings="fallback",
        )
