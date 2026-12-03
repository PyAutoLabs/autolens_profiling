# Phase 6 environment (2026-11-30). The shared PyAutoGalaxy / autolens_profiling checkouts were pulled by another session
# at 16:53 (PyAutoGalaxy bf4d9552 -> c56da9ae; autolens_profiling 72939f36 -> 16dde88a, which removed _datasets.simple_model).
# Runs from 17:00 use read-only git-archive snapshots of bf4d9552 / 72939f36 (scratchpad) first on the path.
source ~/venv/PyAuto313/bin/activate
source ~/Code/PyAutoLabs/activate.sh
export PYTHONPATH=/tmp/claude-1000/-home-jammy-Science/92737f1c-41b6-49d7-a10d-19a764e6c977/scratchpad/snap/PyAutoGalaxy:$PYTHONPATH
export PSR_PROFILING_ROOT=/tmp/claude-1000/-home-jammy-Science/92737f1c-41b6-49d7-a10d-19a764e6c977/scratchpad/snap/autolens_profiling
export PSR_GALAXY_COMMIT="bf4d9552 (snapshot; shared checkout $(git -C ~/Code/PyAutoLabs/galaxy/PyAutoGalaxy rev-parse --short HEAD))"
export MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib
