#!/bin/bash
#SBATCH -J psr_pilot2
#SBATCH -p ral
#SBATCH --exclude=euclid-ral-compute-10-1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem-per-cpu=4G
#SBATCH -t 00:40:00
#SBATCH -o output/%x_%j.out
#SBATCH -e error/%x_%j.err
P=/mnt/ral/jnightin/development/point_solver_robust
cd /mnt/ral/jnightin/development && /mnt/ral/jnightin/PyAuto/python-3.12/bin/python3 -c "import tarfile; tarfile.open('psr_overlay2.tgz').extractall('point_solver_robust'); print('overlay2 unpacked')"
cd $P && source activate.sh && cd scripts
export PSR_EXT_TIMING_OUT=$P/results/ral1_pilot/timing_external.json
CORE=$(python -c "import os; print(min(os.sched_getaffinity(0)))")
EXTPY="$P/external/pydeps_first:${PYTHONPATH:-}"
t() { echo "=== $* ($(date +%T))"; "$@"; echo "=== rc $? ($(date +%T))"; }
t env PYTHONPATH="$EXTPY" taskset -c $CORE python external/ext_timing.py lenstool "galaxy=31" "smacs=31" --repeats 2
t env PYTHONPATH="$EXTPY" taskset -c $CORE python external/ext_timing.py lenstronomy "galaxy=0.05" --repeats 1
t env PYTHONPATH="$EXTPY" taskset -c $CORE python external/ext_timing.py glafic "smacs=3.0/5" --repeats 2
