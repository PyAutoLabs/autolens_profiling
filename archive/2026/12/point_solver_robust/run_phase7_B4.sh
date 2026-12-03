#!/bin/bash
# Phase 7 part B remainder (2026-12-02): planted-image check with the FROZEN rule, base and with the repair, on both
# Pandora-like wild sets, wild_galaxy, and the realistic sets (plants beside zero-core and cored members; every returned
# uncertified image checked by dense local Newton search).
cd "$(dirname "$0")"
source env7.sh || exit 1
R=K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7
L=../results/phase7/diagB.log
run() { python -u run_phase7.py planted $1 --configs $2 --n 300 --tag _diag 2>&1 | grep -E "^planted|Traceback|Error" >> $L; echo "B4 $1 $2 exit ${PIPESTATUS[0]} $(date '+%T')" >> $L; }
for s in wild_pandora wild_pandora_p4 real_a2744_ell_zc real_a2744_ell wild_galaxy; do
  run $s ${R}_rp4-4-6-20
  run $s $R
done
echo "end B4 $(date '+%F %T')" >> $L
