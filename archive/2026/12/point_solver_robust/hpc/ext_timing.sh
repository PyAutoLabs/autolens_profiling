#!/bin/bash
# External-code timing on ONE RAL node, in one SLURM task, so every solver is timed on the same CPU (2026-12-03).
# NOT SUBMITTED. It waits for the "last run" against the new library (state.md, ral1), so the project's solver is timed
# once, at the new library; the ral1 timing task (ral1_run.py timing) should run inside this same task (step 4).
#
#   prerequisites on RAL: the project tree at $PROJECT_PATH (as ral1), and the external codes built there with
#     bash external/build.sh            (on the login node: compute nodes have no tar; check the three .so load)
#   submit (from $PROJECT_PATH, after a pilot and a fresh squeue; CPU partition only):
#     sbatch -J psr_ext_timing -n 1 --cpus-per-task=4 --mem-per-cpu=4G -t 04:00:00 --partition=ral \
#            --exclusive -o output/%x_%j.out -e error/%x_%j.err hpc/ext_timing.sh
#
# Every external code runs single-threaded and pinned to one core (taskset, the job's first CPU); the project's solver and the library
# PointSolver are timed twice: pinned to the same core with XLA on one thread (like for like), and with the task's
# 4 threads (as they are normally run). Output: results/external/timing_external.json and results/ral1/timing/.
set -uo pipefail
PROJECT_PATH="${PROJECT_PATH:-/mnt/ral/jnightin/development/point_solver_robust}"
cd "$PROJECT_PATH" || exit 2
source "$PROJECT_PATH/activate.sh"
cd scripts
export PSR_RAL1_AUDIT=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CORE="$(python -c 'import os; print(min(os.sched_getaffinity(0)))')"   # first CPU of the job's cpuset (CPU 0 may not be in it)
PIN="taskset -c $CORE"
echo "host $(hostname) start $(date '+%F %T') pinned to CPU $CORE"; lscpu | grep -E 'Model name|^CPU\(s\)'

# Settings: each code at its documented default and at the coarsest setting that lost no image on the scored sets
# (results/external/score_*.json). Filled from the local loss sweep of 2026-12-03 -- see results/external/SUMMARY.md.
source ../hpc/ext_timing_settings.sh       # defines LT_SPECS, GL_SPECS, LN_SPECS (arrays of "case=setting;setting")

# RAL's shared venv has astropy 6.1.2 with numpy 2.5.4 (astropy.units fails to import); Lenstool's wrapper and
# lenstronomy need astropy, so external/pydeps_first (astropy 8.0.2, pyerfa, iers data; RAL copy only) goes first
# for the external-code steps only (ext_lenstool passes it on to its worker).
EXTPY="$PROJECT_PATH/external/pydeps_first:${PYTHONPATH:-}"
PYTHONPATH="$EXTPY" $PIN python external/ext_timing.py lenstool    "${LT_SPECS[@]}" --repeats 20
PYTHONPATH="$EXTPY" $PIN python external/ext_timing.py glafic      "${GL_SPECS[@]}" --repeats 20
PYTHONPATH="$EXTPY" $PIN python external/ext_timing.py lenstronomy "${LN_SPECS[@]}" --repeats 5

# 4. the project's solver and the library PointSolver (time_phase8 harness), same node
XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PSR_RAL1_OUT=../results/ral1/timing_1core \
    $PIN python ral1_run.py timing
NCPU="${SLURM_CPUS_PER_TASK:-4}"
OMP_NUM_THREADS=$NCPU XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$NCPU" \
    python ral1_run.py timing
echo "end $(date '+%F %T')"
