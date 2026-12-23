"""The image-plane point solvers a point-source / cluster cell can time (autolens_profiling#545).

``--point-solver`` (``_profile_cli.POINT_SOLVERS``) picks one:

- ``triangle``: ``al.PointSolver``, the triangle-tiling solver; its settings are the cell's own,
  unchanged.
- ``certified``: ``al.CertifiedPointSolver`` (PyAutoLens#910), the certified image finder: every
  image above the magnification threshold inside the field box is returned, or the solve is
  flagged. Its field box is the triangle solver's grid extent (``for_grid``) and every other
  setting is the library default, recorded in the row. Its contract is fp64 JAX and one massive
  lens plane, so a cell under ``--use-mixed-precision``, with x64 off, or whose tracer has mass
  in more than one plane in front of a source refuses with the reason instead of running.

Each cell has a **canonical** solver (:func:`canonical`): the latest dated change for the cell in
``catalogue/solver_changes.json``, otherwise ``triangle``. Without ``--point-solver`` a cell runs
its canonical solver, and that solver's rows are the cell's default model variant. The other
solver's rows are its labelled variant: ``_profile_cli.resolve_output_paths`` appends
``_certsolver`` / ``_trisolver`` and ``build_migration_map.MODEL_VARIANT_TOKENS`` places them
under ``<host_class>/certified/`` / ``<host_class>/triangle/``. Since 2026-12-06 the cluster
image-plane cell is canonically ``certified`` (the triangle solver loses one of ``point_0``'s
five images there); the point-source image-plane cell stays ``triangle`` (it finds all four).

``--certified-settings`` (``_profile_cli.CERTIFIED_SETTINGS``, autolens_profiling#551) picks the
certified solver's settings: ``default`` (above) or ``fallback``, the default solver's own
``fallback()`` run as the primary solver (stop scale / 4, slot rule ``R7B``, repair off; the same
field box, scale and magnification threshold). The solver is built by calling ``fallback()``, so
its settings follow the library rather than numbers copied here. A ``fallback`` row is the
``certified_fallback`` model variant (``_certfallback``). Only a cell that passes the settings to
:func:`build` and ``resolve_output_paths`` accepts it (today the cluster image-plane runtime);
:func:`refuse_settings_if_unsupported` stops every other cell before it runs.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

#: The dated canonical-solver changes (one source of truth for scripts and catalogue tooling).
SOLVER_CHANGES = Path(__file__).resolve().parents[3] / "catalogue" / "solver_changes.json"

#: ``--point-solver`` value -> the ``autolens`` class it builds.
SOLVER_CLASSES = {"triangle": "PointSolver", "certified": "CertifiedPointSolver"}

#: The cells a certified row cannot exist for, and why (the cell docs and the campaign page
#: quote this; the cells themselves refuse at run time).
CANNOT_RUN = {
    "mixed precision": "--use-mixed-precision: the certified solver's contract is fp64",
    "x64 off": "jax_enable_x64 is off: the certified solver's contract is fp64",
    "multi-plane lens": "mass in more than one plane in front of a source (one lens plane only)",
    "no solver": "source-plane likelihoods (point_source_source, cluster/source_plane) solve nothing",
}


def solver_changes() -> list[dict]:
    """The entries of ``catalogue/solver_changes.json``, oldest first."""
    doc = json.loads(SOLVER_CHANGES.read_text())
    if doc.get("schema") != "solver-changes" or doc.get("version") != 1:
        raise ValueError(f"unsupported {SOLVER_CHANGES}")
    return sorted(doc["changes"], key=lambda c: c["date"])


def canonical(cell: str) -> str:
    """The canonical solver of ``cell`` (``"<dataset_type>/<variant>"``, e.g.
    ``"cluster/image_plane"``): its latest dated change, otherwise ``triangle``."""
    kind = "triangle"
    for change in solver_changes():
        if f"{change['dataset_type']}/{change['variant']}" == cell:
            kind = change["to"]
    if kind not in SOLVER_CLASSES:
        raise ValueError(f"{SOLVER_CHANGES}: unknown solver {kind!r} for {cell}")
    return kind


def resolve(cli, cell: str):
    """``cli`` with ``point_solver`` filled in: the explicit ``--point-solver``, otherwise the
    cell's canonical solver."""
    kind = getattr(cli, "point_solver", None) or canonical(cell)
    return dataclasses.replace(cli, point_solver=kind)


def solver_kind(cli) -> str:
    """The ``point_solver`` of ``cli`` (``triangle`` for a CLI object without the field; a cell
    calls :func:`resolve` first, so its canonical solver is filled in)."""
    kind = getattr(cli, "point_solver", "triangle") or "triangle"
    if kind not in SOLVER_CLASSES:
        raise ValueError(f"unknown point solver {kind!r}; expected one of {tuple(SOLVER_CLASSES)}")
    return kind


def is_certified(cli) -> bool:
    return solver_kind(cli) == "certified"


#: ``--certified-settings`` value -> how the certified solver is built (the row records it).
CERTIFIED_SETTINGS_SOURCES = {
    "default": "library defaults except the field box and magnification_threshold",
    "fallback": (
        "CertifiedPointSolver.for_grid(...).fallback(): the default solver's fallback run as "
        "the primary solver (stop_scale / 4, slot_rule R7B, repair off; field box, scale and "
        "magnification_threshold unchanged; autolens_profiling#551)"
    ),
}


def certified_settings(cli) -> str:
    """The ``--certified-settings`` of ``cli`` (``default`` for a CLI object without the field)."""
    name = getattr(cli, "certified_settings", "default") or "default"
    if name not in CERTIFIED_SETTINGS_SOURCES:
        raise ValueError(
            f"unknown certified settings {name!r}; expected one of "
            f"{tuple(CERTIFIED_SETTINGS_SOURCES)}"
        )
    return name


def model_variant(kind: str, cell: str) -> str | None:
    """The model variant a default-settings row of solver ``kind`` belongs to in ``cell``: None for
    the cell's canonical solver, otherwise the solver's own name (its folder under the host)."""
    return None if kind == canonical(cell) else kind


def refuse_settings_if_unsupported(cli, *, supported: bool) -> None:
    """Exit before a run whose ``--certified-settings`` the cell cannot honour: non-default
    settings on a cell that does not build them (``supported=False``) or with the triangle
    solver."""
    name = certified_settings(cli)
    if name == "default":
        return
    if not supported:
        raise SystemExit(
            f"--certified-settings {name}: this cell does not build the certified solver with "
            "those settings (autolens_profiling#551; no row written)"
        )
    if not is_certified(cli):
        raise SystemExit(
            f"--certified-settings {name} needs the certified solver, not "
            f"--point-solver {solver_kind(cli)} (autolens_profiling#551; no row written)"
        )


def precision_refusals(cli) -> list[str]:
    """Reasons the certified solver cannot run under this CLI / JAX configuration."""
    import jax

    reasons = []
    if getattr(cli, "use_mixed_precision", False):
        reasons.append(CANNOT_RUN["mixed precision"])
    if not jax.config.jax_enable_x64:
        reasons.append(CANNOT_RUN["x64 off"])
    return reasons


def model_refusals(solver, tracer, plane_redshifts=(None,)) -> list[str]:
    """The certified solver's static refusal reasons for ``tracer`` at each source plane."""
    reasons: list[str] = []
    for z in plane_redshifts:
        for reason in solver.refusal_reasons_from(tracer=tracer, plane_redshift=z):
            text = f"plane z={z}: {reason}" if z is not None else str(reason)
            if text not in reasons:
                reasons.append(text)
    return reasons


def refuse_if_needed(
    cli,
    solver=None,
    tracer=None,
    plane_redshifts=(None,),
    *,
    certified_settings_supported: bool = False,
) -> None:
    """Exit with every reason when a certified cell cannot run (a no-op for ``triangle``), or
    when ``--certified-settings`` is not ``default`` and the cell does not build those settings
    (``certified_settings_supported``, #551)."""
    refuse_settings_if_unsupported(cli, supported=certified_settings_supported)
    if not is_certified(cli):
        return
    reasons = precision_refusals(cli)
    if solver is not None and tracer is not None:
        reasons += model_refusals(solver, tracer, plane_redshifts)
    if reasons:
        raise SystemExit(
            "--point-solver certified cannot run this cell: "
            + "; ".join(reasons)
            + " (autolens_profiling#545; no row written)"
        )


def build(
    kind: str,
    grid,
    *,
    triangle_kwargs: dict,
    magnification_threshold: float,
    certified_settings: str = "default",
):
    """The cell's point solver: ``al.PointSolver.for_grid(grid, **triangle_kwargs)`` for
    ``triangle``; ``al.CertifiedPointSolver.for_grid(grid, magnification_threshold=...)`` (field
    box = the grid's extent, every other setting the library default) for ``certified``, or that
    solver's ``fallback()`` for ``certified_settings="fallback"`` (#551)."""
    import autolens as al

    if certified_settings not in CERTIFIED_SETTINGS_SOURCES:
        raise ValueError(f"unknown certified settings {certified_settings!r}")
    if kind == "triangle":
        if certified_settings != "default":
            raise ValueError("certified settings apply to the certified solver only")
        return al.PointSolver.for_grid(grid=grid, **triangle_kwargs)
    if kind == "certified":
        solver = al.CertifiedPointSolver.for_grid(
            grid=grid, magnification_threshold=magnification_threshold
        )
        return solver.fallback() if certified_settings == "fallback" else solver
    raise ValueError(f"unknown point solver {kind!r}")


def settings(
    kind: str,
    solver,
    triangle_settings: dict | None = None,
    *,
    certified_settings: str = "default",
) -> dict | None:
    """The settings of the solver that ran (the row's ``configuration.solver``): the certified
    solver's own for ``certified``, ``triangle_settings`` for ``triangle``."""
    return record(
        kind,
        solver,
        triangle_settings,
        revision=False,
        certified_settings=certified_settings,
    ).get("settings")


def record(
    kind: str,
    solver,
    triangle_settings: dict | None = None,
    *,
    cell: str | None = None,
    revision: bool = True,
    certified_settings: str = "default",
) -> dict:
    """The row's ``point_solver`` block: which solver ran, its settings, the PyAutoLens commit,
    and (given ``cell``) the cell's canonical solver."""
    import autolens as al

    from .provenance import git_revision

    block = {
        "kind": kind,
        "class": SOLVER_CLASSES[kind],
        "issue": "PyAutoLabs/autolens_profiling#545",
    }
    if revision:
        block["pyautolens_revision"] = git_revision(Path(al.__file__).resolve().parent.parent)
    if cell is not None:
        block["canonical"] = canonical(cell)
        block["canonical_source"] = "catalogue/solver_changes.json"
    if kind == "certified":
        block["settings"] = {
            "field_box": {
                "y_min": solver.y_min,
                "y_max": solver.y_max,
                "x_min": solver.x_min,
                "x_max": solver.x_max,
            },
            "field_box_source": "CertifiedPointSolver.for_grid on the triangle solver's grid",
            "scale": solver.scale,
            "start_scale": solver.start_scale,
            "stop_scale": solver.stop_scale,
            "magnification_threshold": solver.magnification_threshold,
            "slot_rule": solver.slot_rule,
            "repair": solver.repair,
            "defaults": CERTIFIED_SETTINGS_SOURCES[certified_settings],
        }
        if certified_settings != "default":
            # Default rows keep their pre-#551 block unchanged.
            block["settings"]["certified_settings"] = certified_settings
            block["certified_settings"] = certified_settings
    elif triangle_settings is not None:
        block["settings"] = triangle_settings
    return block
