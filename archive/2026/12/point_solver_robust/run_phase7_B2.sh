#!/bin/bash
# Phase 7 part B: planted check with the polar repair (first freeze + rp), wild_pandora (choice) then wild_pandora_p4 (check).
cd "$(dirname "$0")"
source env7.sh
F1=K512_s0.01_ck_kn32_cc256_sr4_cr512_mf0.1_p5_pc_kc_fs512
L=../results/phase7/diagB.log
for c in ${F1}_rp4-4-6-20 ${F1}_rp4-6-8-20; do
  python -u run_phase7.py planted wild_pandora --configs $c --n 300 --tag _diag 2>&1 | grep -E "^planted|Traceback|Error|error" >> $L
  echo "B2 wild_pandora $c exit ${PIPESTATUS[0]} $(date '+%T')" >> $L
done
