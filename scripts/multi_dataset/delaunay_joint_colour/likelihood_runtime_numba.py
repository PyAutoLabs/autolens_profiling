"""
NumPy / numba Profiling: Joint Multi-Wavelength Delaunay Likelihood (Runtime, standard size)
============================================================================================

The warm median of the joint log likelihood of HST F814W and F160W, their sources linked by a colour
regularization, over the preset's iid draws, one thread, on the numba sparse operator (setup ``numba_cpu_sparse_fp64``).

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

from _production_config import pin_thread_env as _pin_thread_env  # noqa: E402
from _profile_cli import parse_profile_cli  # noqa: E402

_cli = parse_profile_cli()
_thread_env = _pin_thread_env(1)

import os as _smoke_os  # noqa: E402

if _smoke_os.environ.get("AUTOLENS_PROFILING_SMOKE") == "1":
    print(f"[smoke] {__file__}: imports + module setup OK; exiting.")
    _sys.exit(0)

from likelihood_breakdown.multi_dataset_joint_colour_standard import run_numba  # noqa: E402

run_numba(_cli, _thread_env, script_file=__file__, profiling_root=_profiling_root())
