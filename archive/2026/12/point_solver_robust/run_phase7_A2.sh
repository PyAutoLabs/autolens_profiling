#!/bin/bash
# Phase 7 part A, resumed 2026-12-02 (run_phase7_A.sh minus the 5 validates finished on 2026-11-30). zc second freeze first
# (its tuning half confirms the 512-class Newton / cut slots before any 512-class validation), then the other zc configs,
# the member sweep, then planted on both realistic sets.
cd "$(dirname "$0")"
source env7.sh || exit 1
P5=K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5
P5B=K256_s0.0025_ck_kn64_cc64_sr4_cr512_mf0.1_p5
R128=K128_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
R128B=K256_s0.0025_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
R256=K256_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
R256B=K512_s0.0025_ck_kn64_cc512_sr4_cr2048_mf0.1_p5_pc_kc_fs1024_fc_co
F2=K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
F2B=K1024_s0.0025_ck_kn64_cc512_sr4_cr2048_mf0.1_p5_pc_kc_fs1024_fc_co
L=../results/phase7/partA.log
echo "start A2 $(date '+%F %T')" >> $L
v() { python -u run_phase7.py validate $1 --configs $2 --fallback $3 2>&1 | grep -E "^validate|Traceback|Error" >> $L; echo "validate $1 $2 exit ${PIPESTATUS[0]} $(date '+%T')" >> $L; }
v real_a2744_ell_zc $F2 $F2B
v real_a2744_ell_zc $R128 $R128B
v real_a2744_ell_zc $R256 $R256B
for pair in "$P5 $P5B" "$R128 $R128B" "$R256 $R256B" "$F2 $F2B"; do set -- $pair; v real_members_sweep $1 $2; done
for s in real_a2744_ell real_a2744_ell_zc; do
  for c in $P5 $R128 $R256 $F2; do
    python -u run_phase7.py planted $s --configs $c --n 300 2>&1 | grep -E "^planted|Traceback|Error" >> $L
    echo "planted $s $c exit ${PIPESTATUS[0]} $(date '+%T')" >> $L
  done
done
echo "end A2 $(date '+%F %T')" >> $L
