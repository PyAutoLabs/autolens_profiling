"""
JAX Profiling: Joint Multi-Wavelength Delaunay Likelihood (Runtime, standard size)
==================================================================================

``jax.jit`` of the joint log likelihood of HST F814W and F160W, their sources linked by a colour
regularization: lower / compile / first call /
steady state, its steady median and the vmap per call, on the dense mapping route (setup
``jax_gpu_dense_fp64``) or the JAX w-tilde operator (``--sparse``, setup ``jax_*_sparse_fp64``).

The cell and its driver are described in
``scripts/misc/likelihood_breakdown/multi_dataset_joint_colour_standard.py``.

Output: the mirrored cell named by ``--output-path``.
"""

import sys as _sys
from pathlib import Path as _Path


def _profiling_root() -> _Path:
    for _p in _Path(__file__).resolve().parents:
        if (_p / "ruff.toml").exists():
            return _p
    raise RuntimeError("autolens_profiling root (ruff.toml) not found")


_misc_dir = str(_profiling_root() / "scripts" / "misc")
if _misc_dir not in _sys.path:
    _sys.path.insert(0, _misc_dir)
_sys.path.insert(0, str(_profiling_root()))

import os as _smoke_os  # noqa: E402

if _smoke_os.environ.get("AUTOLENS_PROFILING_SMOKE") == "1":
    print(f"[smoke] {__file__}: imports + module setup OK; exiting.")
    _sys.exit(0)

from likelihood_breakdown.multi_dataset_joint_colour_standard import run_jax  # noqa: E402

from _profile_cli import parse_profile_cli  # noqa: E402

run_jax(parse_profile_cli(), script_file=__file__, profiling_root=_profiling_root())
