# Phase 7 environment (2026-11-30, same snapshots as phase 6). The shared PyAutoGalaxy / autolens_profiling checkouts were pulled by another session
# at 16:53 (PyAutoGalaxy bf4d9552 -> c56da9ae; autolens_profiling 72939f36 -> 16dde88a, which removed _datasets.simple_model).
# Runs from 17:00 use read-only git-archive snapshots of bf4d9552 / 72939f36 first on the path.
# 2026-12-02: the snapshot directory is $PSR_SNAP (default: the session scratchpad path used on 2026-11-30); recreate it
# with scripts/make_snapshots.sh after a reboot.
source ~/venv/PyAuto313/bin/activate
source ~/Code/PyAutoLabs/activate.sh
export PSR_SNAP="${PSR_SNAP:-/tmp/claude-1000/-home-jammy-Science/92737f1c-41b6-49d7-a10d-19a764e6c977/scratchpad/snap}"
if [ ! -d "$PSR_SNAP/PyAutoGalaxy/autogalaxy" ] || [ ! -d "$PSR_SNAP/autolens_profiling/scripts" ]; then
  echo "env7.sh: snapshots missing under $PSR_SNAP; run scripts/make_snapshots.sh" >&2
  return 1 2>/dev/null || exit 1
fi
export PYTHONPATH=$PSR_SNAP/PyAutoGalaxy:$PYTHONPATH
export PSR_PROFILING_ROOT=$PSR_SNAP/autolens_profiling
export PSR_GALAXY_COMMIT="bf4d9552 (snapshot; shared checkout $(git -C ~/Code/PyAutoLabs/galaxy/PyAutoGalaxy rev-parse --short HEAD))"
export MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib
