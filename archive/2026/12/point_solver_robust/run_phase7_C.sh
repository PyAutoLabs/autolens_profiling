#!/bin/bash
# Phase 7 parts B + C: the frozen by-scale rule with and without the polar repair, every set (val7).
cd "$(dirname "$0")"
source env7.sh || exit 1
R=K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7
RB=K256_s0.0025_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7B
L=../results/phase7/partC.log
echo "start $1 $(date '+%F %T')" >> $L
shift
for s in "$@"; do
  python -u run_phase7.py val7 $s --configs ${R}_rp4-4-6-20 --base $R --fallback $RB 2>&1 | grep -E "^val7|Traceback|Error" >> $L
  echo "val7 $s exit ${PIPESTATUS[0]} $(date '+%T')" >> $L
done
echo "end $(date '+%F %T')" >> $L
