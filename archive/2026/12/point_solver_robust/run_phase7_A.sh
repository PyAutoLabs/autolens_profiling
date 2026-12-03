#!/bin/bash
# Phase 7 part A: four configurations on the realistic sets (validate: NumPy on flagged + acted + 60 random, fallback), then planted.
cd "$(dirname "$0")"
source env7.sh
P5=K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5
P5B=K256_s0.0025_ck_kn64_cc64_sr4_cr512_mf0.1_p5
R128=K128_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
R128B=K256_s0.0025_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
R256=K256_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
R256B=K512_s0.0025_ck_kn64_cc512_sr4_cr2048_mf0.1_p5_pc_kc_fs1024_fc_co
F2=K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
F2B=K1024_s0.0025_ck_kn64_cc512_sr4_cr2048_mf0.1_p5_pc_kc_fs1024_fc_co
L=../results/phase7/partA.log
echo "start $(date '+%F %T')" >> $L
for s in real_a2744_ell real_a2744_ell_zc real_members_sweep; do
  for pair in "$P5 $P5B" "$R128 $R128B" "$R256 $R256B" "$F2 $F2B"; do
    set -- $pair
    python -u run_phase7.py validate $s --configs $1 --fallback $2 2>&1 | grep -E "^validate|Traceback|Error" >> $L
    echo "validate $s $1 exit ${PIPESTATUS[0]} $(date '+%T')" >> $L
  done
done
for s in real_a2744_ell real_a2744_ell_zc; do
  for c in $P5 $R128 $R256 $F2; do
    python -u run_phase7.py planted $s --configs $c --n 300 2>&1 | grep -E "^planted|Traceback|Error" >> $L
    echo "planted $s $c exit ${PIPESTATUS[0]} $(date '+%T')" >> $L
  done
done
echo "end $(date '+%F %T')" >> $L
