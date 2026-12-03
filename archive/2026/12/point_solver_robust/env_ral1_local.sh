# ral1 (2026-12-02): reproduce the RAL import situation of activate.sh on the laptop, for the dry run.
#   - PYTHONPATH: <project>/snap/PyAutoGalaxy (67fcc7fc) : <project>/snap/pydeps (mpmath) : the local PyAutoNerves,
#     PyAutoFit, PyAutoArray, PyAutoLens checkouts (RAL's shared copies are at the same commits). The local
#     ~/Code/PyAutoLabs/activate.sh is NOT sourced, so nothing else of ~/Code is on the path.
#   - data variables point at <project>/data and <project>/snap/autolens_profiling, as on RAL.
#   - JAX persistent compilation cache off (explicitly empty), as on RAL; PSR_RAL1_AUDIT=1 records every file each task
#     opens (results/ral1/audit/<task>.txt): a /home/jammy/Code path there is a remaining local dependency.
# Python here is 3.13 (local venv); RAL's is 3.12.4.
# usage: source scripts/env_ral1_local.sh   (then: cd scripts; python ral1_run.py info)
_H="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source ~/venv/PyAuto313/bin/activate
_C=/home/jammy/Code/PyAutoLabs
export PYTHONPATH=$_H/snap/PyAutoGalaxy:$_H/snap/pydeps:$_C/organs/PyAutoNerves:$_C/fit/PyAutoFit:$_C/array/PyAutoArray:$_C/lens/PyAutoLens
export PSR_PROJECT="$_H"
export PSR_PROFILING_ROOT=$_H/snap/autolens_profiling
export PSR_GALAXY_COMMIT="67fcc7fc (snap/PyAutoGalaxy, ral1 local)"
export PSR_A2744_DATASET=$_H/data/a2744
export PSR_SMACS_DATASET=$_H/data/smacs0723
export PSR_PANDORA_DIR=$_H/data/pandora
export PSR_GRID_LIB=$_H/data/pandora
export PSR_SWEEP_JSON=$_H/data/breakdown.json.not_needed
export PSR_CACHE_ROOT=/tmp/psr_ral1_cache
export XDG_CACHE_HOME=$PSR_CACHE_ROOT MPLCONFIGDIR=$PSR_CACHE_ROOT/matplotlib NUMBA_CACHE_DIR=$PSR_CACHE_ROOT/numba
export JAX_COMPILATION_CACHE_DIR=""
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 MPLBACKEND=Agg PSR_RAL1_AUDIT=1
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
unset _H _C
