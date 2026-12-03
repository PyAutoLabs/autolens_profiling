"""Path roots of the point-solver harness (one place; replaces the research project's PROJECT / RESULTS roots).

The harness was written in the research folder ``point_solver_robust`` (2026-11-28 to 2026-12-03), where every
script found its results as ``<project>/results`` and its data through ``PSR_*`` environment variables with
machine-specific defaults. Here every root resolves inside this repository:

    RESULTS   results/cluster/image_plane/point_solver/                 summaries, tables, truth (committed) and run outputs
                                                            (per-problem files, NumPy caches, bound tables: ignored
                                                            by results/cluster/image_plane/point_solver/.gitignore)
    TRUTH     RESULTS/truth/                                oracle truth, one file per set
    SOURCES   RESULTS/truth/sources/<origin>/               frozen source positions the loaders read
              (wild = phase-4 wild sets, elliptical, phase6, phase7, phase8)
    LIBTRUTH  RESULTS/truth/libtruth_67fcc7fc/              ral1 lattice oracle on the library tracer (PyAutoGalaxy
                                                            67fcc7fc) for the sets with no or partial stored truth
    DATA      RESULTS/data/                                 small datasets: a2744, smacs0723, pandora, viz_cluster
    EXT_DIR   output/point_solver/external/                 builds of Lenstool, glafic2, lenstronomy (gitignored;
                                                            ``bash external/build.sh`` fills it)

Environment overrides (all optional): ``PSR_RESULTS`` (RESULTS root), ``PSR_DATA`` (DATA root),
``PSR_A2744_DATASET``, ``PSR_SMACS_DATASET``, ``PSR_PANDORA_DIR``, ``PSR_GRID_LIB``, ``PSR_SWEEP_JSON``,
``PSR_EXT_DIR``, ``PSR_RAL1_OUT`` (ral1_run.py output), ``PSR_GALAXY_COMMIT`` (provenance string when git cannot
read the PyAutoGalaxy checkout, e.g. on RAL compute nodes).

Importing this module also puts the harness folder, ``prototype/`` and ``scripts/cluster/image_plane/`` (the
shared ``_oracle.py``) on ``sys.path``, so every script imports its siblings, the prototypes and ``_oracle`` by
their bare names.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOTYPE = HERE / "prototype"
IMAGE_PLANE = HERE.parent


def _repo_root() -> Path:
    for parent in HERE.parents:
        if (parent / "ruff.toml").exists():
            return parent
    raise RuntimeError("autolens_profiling root (ruff.toml) not found")


ROOT = _repo_root()
RESULTS = Path(
    os.environ.get(
        "PSR_RESULTS", str(ROOT / "results" / "cluster" / "image_plane" / "point_solver")
    )
)
TRUTH = RESULTS / "truth"
SOURCES = TRUTH / "sources"
LIBTRUTH = TRUTH / "libtruth_67fcc7fc"
DATA = Path(os.environ.get("PSR_DATA", str(RESULTS / "data")))
A2744_DATASET = Path(os.environ.get("PSR_A2744_DATASET", str(DATA / "a2744")))
SMACS_DATASET = Path(os.environ.get("PSR_SMACS_DATASET", str(DATA / "smacs0723")))
PANDORA_DIR = Path(os.environ.get("PSR_PANDORA_DIR", str(DATA / "pandora")))
GRID_LIB = os.environ.get("PSR_GRID_LIB", str(DATA / "pandora"))
VIZ_DIR = DATA / "viz_cluster"
# Read only when TRUTH/simple_sweep_inputs.json (committed) is missing.
SWEEP_JSON = Path(
    os.environ.get(
        "PSR_SWEEP_JSON",
        str(
            ROOT
            / "results/cluster/image_plane/simple/jax_cpu_na_fp64/hpc_ral_cpu/experiments"
            / "robust_settings_sweep/breakdown.json"
        ),
    )
)
EXT_DIR = Path(os.environ.get("PSR_EXT_DIR", str(ROOT / "output" / "point_solver" / "external")))


def _galaxy_repo() -> str:
    """The PyAutoGalaxy checkout on PYTHONPATH (found without importing it)."""
    spec = importlib.util.find_spec("autogalaxy")
    if spec is None or spec.origin is None:
        return ""
    return str(Path(spec.origin).resolve().parents[1])


GALAXY_REPO = _galaxy_repo()


def galaxy_head() -> str:
    """Short PyAutoGalaxy commit for provenance; $PSR_GALAXY_COMMIT when git cannot read the checkout."""
    h = ""
    if GALAXY_REPO:
        try:
            h = subprocess.run(
                ["git", "-C", GALAXY_REPO, "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        except OSError:
            h = ""
    return h or os.environ.get("PSR_GALAXY_COMMIT", "?")


for _p in (str(IMAGE_PLANE), str(PROTOTYPE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
