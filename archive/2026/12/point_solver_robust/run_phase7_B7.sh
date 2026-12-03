#!/bin/bash
# 2026-12-02: duplicates among returned images (planted() now counts them) for the planted runs that finished before the
# count existed: rule with and without the repair, no dense-search check (done in the _diag runs), tag _dup.
cd "$(dirname "$0")"
source env7.sh || exit 1
R=K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7
LB=../results/phase7/diagB.log
pb() { python -u run_phase7.py planted $1 --configs $2 --n 300 --tag _dup --no-check 2>&1 | grep -E "^planted|Traceback|Error" >> $LB; echo "B7 $1 $2 exit ${PIPESTATUS[0]} $(date '+%T')" >> $LB; }
pb wild_pandora ${R}_rp4-4-6-20
pb wild_pandora $R
pb wild_pandora_p4 ${R}_rp4-4-6-20
pb real_a2744_ell_zc ${R}_rp4-4-6-20
pb real_a2744_ell_zc $R
echo "end B7 $(date '+%F %T')" >> $LB
