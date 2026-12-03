#!/bin/bash
#SBATCH -J psr_timing_a100
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH -t 03:00:00
#SBATCH -o output/%x_%j.out
#SBATCH -e error/%x_%j.err
#
# A100 forward-only timing of the project's solver and the library PointSolver (2026-12-03; human: "add the A100
# forward-only run to the last run"). NOT SUBMITTED: it goes with the last run against the new library, beside the
# CPU job hpc/ext_timing.sh. The external codes have no GPU path, so only the two JAX solvers are timed here.
#
#   submit from $PROJECT_PATH (create output/ and error/ first):   sbatch hpc/ext_timing_gpu.sh
#
# Same harness and cases as the CPU timing (ral1_run.py timing -> time_phase8: kernel table, then per-source warm
# solves at S = 1 and S = all, 5 warm-ups + median of 20 synchronised calls), fp64, forward only: no gradient through
# the solve (the solver's own jax.jacfwd of the deflections inside Newton is part of the forward cost).
# Fails fast if JAX does not see a GPU (the shared venv's jaxlib must be the CUDA build; else use a GPU base, as
# sdssj0946_subhalo_v2 does with PYAUTO_HPC_BASE).
set -uo pipefail
PROJECT_PATH="${PROJECT_PATH:-/mnt/ral/jnightin/development/point_solver_robust}"
cd "$PROJECT_PATH" || exit 2
source "$PROJECT_PATH/activate.sh"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PSR_RAL1_AUDIT=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false     # the library timing runs in a spawned child: do not let the parent take 75 %
echo "host $(hostname) start $(date '+%F %T')"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import jax; d = jax.devices(); print('jax', jax.__version__, d); assert d[0].platform == 'gpu', 'no GPU visible to JAX'" || exit 3
cd scripts
PSR_RAL1_OUT=../results/ral1/timing_a100 python ral1_run.py timing
echo "end $(date '+%F %T')"
