# point_solver_robust environment for the RAL run "ral1" (2026-12-02). Modelled on galaxy_sightlines/activate.sh's
# PYAUTO_HPC_BASE branch.
#
# On RAL (/mnt/ral exists and $PYAUTO_HPC_BASE/PyAuto/bin/activate is there; PYAUTO_HPC_BASE defaults to
# /mnt/ral/jnightin/PyAuto): sources the shared venv and puts THIS project's snapshot of PyAutoGalaxy 67fcc7fc first on
# PYTHONPATH (the shared PyAutoGalaxy checkout is older and is NOT on the path), then snap/pydeps (mpmath), then the
# shared PyAutoNerves, PyAutoFit, PyAutoArray, PyAutoLens. Every cache and temp directory goes under the project's
# cache/ and tmp/ (never $HOME or /tmp). The JAX persistent compilation cache is OFF (explicitly empty) so that
# concurrent array tasks do not share one cache on NFS; the "cache" task sets its own.
#
# Anywhere else (the laptop) it does nothing but print a note: locally use scripts/env7.sh (phase 7/8 environment) or
# scripts/env_ral1_local.sh (the RAL import situation reproduced locally).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PSR_BASE="${PYAUTO_HPC_BASE:-/mnt/ral/jnightin/PyAuto}"
if [ -d /mnt/ral ] && [ -f "$_PSR_BASE/PyAuto/bin/activate" ]; then
    export PYAUTO_HPC_BASE="$_PSR_BASE"
    BASE="$PYAUTO_HPC_BASE"
    source "$BASE/PyAuto/bin/activate"
    export PYTHONPATH=$HERE/snap/PyAutoGalaxy:\
$HERE/snap/pydeps:\
$BASE/PyAutoNerves:\
$BASE/PyAutoFit:\
$BASE/PyAutoArray:\
$BASE/PyAutoLens
    export PSR_PROJECT="$HERE"
    export PSR_PROFILING_ROOT=$HERE/snap/autolens_profiling
    export PSR_GALAXY_COMMIT="67fcc7fc (snap/PyAutoGalaxy, ral1)"
    export PSR_A2744_DATASET=$HERE/data/a2744
    export PSR_SMACS_DATASET=$HERE/data/smacs0723
    export PSR_PANDORA_DIR=$HERE/data/pandora
    export PSR_GRID_LIB=$HERE/data/pandora
    export PSR_SWEEP_JSON=$HERE/data/breakdown.json.not_needed   # only read if results/truth/simple_sweep_inputs.json is missing
    export PSR_CACHE_ROOT="${PSR_CACHE_ROOT:-$HERE/cache}"
    mkdir -p "$PSR_CACHE_ROOT" 2>/dev/null || true
    export XDG_CACHE_HOME=$PSR_CACHE_ROOT
    export PIP_CACHE_DIR=$PSR_CACHE_ROOT/pip
    export MPLCONFIGDIR=$PSR_CACHE_ROOT/matplotlib
    export NUMBA_CACHE_DIR=$PSR_CACHE_ROOT/numba
    export ASTROPY_CACHE_DIR=$PSR_CACHE_ROOT/astropy
    export ASTROPY_CONFIGDIR=$PSR_CACHE_ROOT/astropy_config
    export CUDA_CACHE_PATH=$PSR_CACHE_ROOT/nv
    export TRITON_CACHE_DIR=$PSR_CACHE_ROOT/triton
    export JAX_COMPILATION_CACHE_DIR=""
    # Slurm sets TMPDIR=/tmp when the job has none; /tmp counts as unset. A job-specific dir avoids clashes.
    if [ -z "${TMPDIR:-}" ] || [ "$TMPDIR" = /tmp ]; then
        export TMPDIR="$HERE/tmp/${SLURM_JOB_ID:-nojob}_${SLURM_ARRAY_TASK_ID:-0}"
    fi
    mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" 2>/dev/null || true
    export JAX_PLATFORMS=cpu
    export JAX_ENABLE_X64=1
    export MPLBACKEND=Agg
    export PYTHONDONTWRITEBYTECODE=1
else
    echo "activate.sh: not on RAL (no /mnt/ral or no $_PSR_BASE/PyAuto); nothing set. Locally use scripts/env7.sh or scripts/env_ral1_local.sh" >&2
fi
unset _PSR_BASE
