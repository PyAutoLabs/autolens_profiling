# 2026-12-02 (phase 7 extra): the CURRENT shared checkouts, no snapshot on the path (read-only; only for the
# current-library check). Records the commits in PSR_GALAXY_COMMIT.
source ~/venv/PyAuto313/bin/activate
source ~/Code/PyAutoLabs/activate.sh
unset PSR_PROFILING_ROOT PSR_SNAP
export PSR_GALAXY_COMMIT="current $(git -C ~/Code/PyAutoLabs/galaxy/PyAutoGalaxy rev-parse --short HEAD) (no snapshot); autolens_profiling $(git -C ~/Code/PyAutoLabs/lens/autolens_profiling rev-parse --short HEAD)"
export MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib
