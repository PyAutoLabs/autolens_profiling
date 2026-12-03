#!/bin/bash
# 2026-12-02: run_phase7_AB5.sh B split in two once the class-512 chain finished (its shell stopped by PID while the
# wild_pandora_p4 rule + repair planted run was going). Arg 1 = which half.
cd "$(dirname "$0")"
source env7.sh || exit 1
R=K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7
LB=../results/phase7/diagB.log
while kill -0 ${WAITPID:-999999999} 2>/dev/null; do sleep 10; done
pb() { python -u run_phase7.py planted $1 --configs $2 --n 300 --tag _diag $3 2>&1 | grep -E "^planted|Traceback|Error" >> $LB; echo "B6 $1 $2 $3 exit ${PIPESTATUS[0]} $(date '+%T')" >> $LB; }
if [ "$1" = "1" ]; then
  pb wild_pandora_p4 $R --no-check
else
  pb real_a2744_ell_zc ${R}_rp4-4-6-20
  pb real_a2744_ell ${R}_rp4-4-6-20
  pb wild_galaxy ${R}_rp4-4-6-20
  pb wild_galaxy $R --no-check
fi
echo "end B6 $1 $(date '+%F %T')" >> $LB
