#!/bin/bash
# 2026-12-02: the rest of run_phase7_A2.sh (Part A planted) and run_phase7_B4.sh (Part B planted with the rule), after
# their shells were stopped by PID (the running planted runs left to finish). Changes: the dense-search check of
# uncertified images is kept for the rule + repair runs (whose images include every base image) and skipped (--no-check)
# for Part A configurations and the rule-without-repair runs. On the realistic sets the rule IS the second freeze (512
# class: K 512, Newton 64, cut 512 / 1024, faint 512), so Part A's second-freeze planted run is the rule's base run.
cd "$(dirname "$0")"
source env7.sh || exit 1
P5=K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5
R128=K128_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
R256=K256_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
F2=K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
R=K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7
LA=../results/phase7/partA.log
LB=../results/phase7/diagB.log
while kill -0 ${WAITPID:-999999999} 2>/dev/null; do sleep 10; done
pa() { python -u run_phase7.py planted $1 --configs $2 --n 300 --no-check 2>&1 | grep -E "^planted|Traceback|Error" >> $LA; echo "planted $1 $2 exit ${PIPESTATUS[0]} $(date '+%T')" >> $LA; }
pb() { python -u run_phase7.py planted $1 --configs $2 --n 300 --tag _diag $3 2>&1 | grep -E "^planted|Traceback|Error" >> $LB; echo "B5 $1 $2 $3 exit ${PIPESTATUS[0]} $(date '+%T')" >> $LB; }
echo "start AB5 $1 $(date '+%F %T')" >> $LB
if [ "$1" = "A" ]; then
  for c in $F2 $R128 $R256; do pa real_a2744_ell $c; done
  for c in $F2 $P5 $R128 $R256; do pa real_a2744_ell_zc $c; done
else
  pb wild_pandora $R --no-check
  pb wild_pandora_p4 ${R}_rp4-4-6-20
  pb wild_pandora_p4 $R --no-check
  pb real_a2744_ell_zc ${R}_rp4-4-6-20
  pb real_a2744_ell ${R}_rp4-4-6-20
  pb wild_galaxy ${R}_rp4-4-6-20
  pb wild_galaxy $R --no-check
fi
echo "end AB5 $1 $(date '+%F %T')" >> $LB
