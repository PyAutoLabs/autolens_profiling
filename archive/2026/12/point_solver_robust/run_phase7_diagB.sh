#!/bin/bash
# Phase 7 part B: diagnose the planted losses of phase 6 (first freeze, wild_pandora and wild_pandora_p4, same plants).
cd "$(dirname "$0")"
source env7.sh
F1=K512_s0.01_ck_kn32_cc256_sr4_cr512_mf0.1_p5_pc_kc_fs512
L=../results/phase7/diagB.log
mkdir -p ../results/phase7
for s in wild_pandora wild_pandora_p4; do
  python -u run_phase7.py planted $s --configs $F1 --n 300 --tag _diag 2>&1 | grep -E "^planted|Traceback|Error|error" >> $L
  echo "diagB $s exit ${PIPESTATUS[0]} $(date '+%T')" >> $L
done
