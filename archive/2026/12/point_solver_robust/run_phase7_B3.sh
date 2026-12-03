#!/bin/bash
# Phase 7 part B check: planted with the frozen repair on sets not used to choose it.
cd "$(dirname "$0")"
source env7.sh || exit 1
F1=K512_s0.01_ck_kn32_cc256_sr4_cr512_mf0.1_p5_pc_kc_fs512
R=K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7
L=../results/phase7/diagB.log
run() { python -u run_phase7.py planted $1 --configs $2 --n 300 --tag _diag 2>&1 | grep -E "^planted|Traceback|Error" >> $L; echo "B3 $1 $2 exit ${PIPESTATUS[0]} $(date '+%T')" >> $L; }
run wild_pandora_p4 ${F1}_rp4-4-6-20
for s in wild_pandora_p4 wild_galaxy real_a2744_ell_zc; do
  run $s $R
  run $s ${R}_rp4-4-6-20
done
