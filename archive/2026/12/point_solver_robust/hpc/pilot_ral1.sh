#!/bin/bash
#SBATCH -J psr_pilot
#SBATCH -p ral
#SBATCH --exclude=euclid-ral-compute-10-1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem-per-cpu=4G
#SBATCH -t 01:30:00
#SBATCH -o output/%x_%j.out
#SBATCH -e error/%x_%j.err
P=/mnt/ral/jnightin/development/point_solver_robust
cd $P && source activate.sh && cd scripts
export PSR_RAL1_OUT=$P/results/ral1_pilot PSR_EXT_TIMING_OUT=$P/results/ral1_pilot/timing_external.json
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"
t() { echo "=== $* ($(date +%T))"; "$@"; echo "=== rc $? ($(date +%T))"; }
#t python ral1_run.py info
#t python ral1_run.py libtruth ell_cluster_tune --models 0:2
#t python ral1_run.py val simple --models 0:2 --out pilot_val
#t python ral1_run.py val nfwe_cluster --models 0:1 --out pilot_val
t python ral1_run.py stabletruth nfwe_merger --models 0:1
t python ral1_run.py planted nfwe_galaxy --models 0:4
t taskset -c $(python -c "import os; print(min(os.sched_getaffinity(0)))") python external/ext_timing.py lenstool "galaxy=31" --repeats 2
t taskset -c $(python -c "import os; print(min(os.sched_getaffinity(0)))") python external/ext_timing.py glafic "galaxy=0.3/5" --repeats 2
t taskset -c $(python -c "import os; print(min(os.sched_getaffinity(0)))") python external/ext_timing.py lenstronomy "galaxy=0.05" --repeats 1
