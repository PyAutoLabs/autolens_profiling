#!/bin/bash
# 2026-12-02: re-validation of the six elliptical-NFW sets after NOISE_FACTOR 64 -> 512 (review 2, F1), plus the
# compiled-path kernel-error test. Outputs: results/phase8/*_nf512.json, results/phase8/nf512.log
cd "$(dirname "$0")"
source env7.sh >/dev/null 2>&1
export MPLBACKEND=Agg JAX_ENABLE_X64=1 NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib
L=../results/phase8/nf512.log
FB=K256_s0.0025_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7B
v() { nice -n 10 python -u run_phase8.py val $1 --fallback $FB --tag _nf512 2>&1 | grep -E "^val|Traceback|Error" | cut -c1-600 >> $L; echo "val $1 exit ${PIPESTATUS[0]} $(date '+%T')" >> $L; }
echo "start $(date '+%F %T') load $(cut -d' ' -f1 /proc/loadavg)" >> $L
( nice -n 10 python -u test_nfw_kernel_compiled.py 1 1500 2>&1 | grep -vi "warn\|^  " >> $L; echo "kernel test exit ${PIPESTATUS[0]} $(date '+%T')" >> $L
  v nfwe_cluster; v nfwe_galaxy; v nfwe_pure ) &
( v nfwe_merger; v nfwe_real_a2744; v nfwe_open_fold ) &
wait
echo "done $(date '+%F %T')" >> $L
