#!/bin/bash
# Phase 6: the rest of part C (ell_members_p6, planted checks) and the two property tests that crashed, one at a time.
cd "$(dirname "$0")"
source env6.sh
F=K512_s0.01_ck_kn32_cc256_sr4_cr512_mf0.1_p5_pc_kc_fs512
FB=K512_s0.0025_ck_kn64_cc256_sr4_cr512_mf0.1_p5_pc_kc_fs512
L=../results/phase6/validation.log
FILT='warn|LLVM|^E1130|^W1130|tau_|sigma_cr|critical surface'
python -u run_phase6.py validate ell_members_p6 --configs $F --fallback $FB 2>&1 | grep -viE "$FILT" > ../results/phase6/validate_members.log
echo "exit ${PIPESTATUS[0]}" >> ../results/phase6/validate_members.log
grep -E "^validate" ../results/phase6/validate_members.log >> $L
for s in ell_wild_smacs_p6 ell_members_p6 ell_wild_smacs wild_galaxy wild_cluster wild_pandora wild_galaxy_p4 wild_cluster_p4 wild_pandora_p4; do
  python -u run_phase6.py planted $s --configs $F --n 300 2>&1 | grep -E "^planted|Traceback|Error" >> $L
  echo "planted $s exit ${PIPESTATUS[0]}" >> ../results/phase6/rest_exits.log
done
python -u test_phase6.py faint --models 200 --cells 400 2>&1 | grep -viE "$FILT" > ../results/phase6/property_faint.log
echo "faint exit ${PIPESTATUS[0]}" >> ../results/phase6/rest_exits.log
python -u test_phase6.py cut --models 120 --cells 400 --dense-per-model 40 2>&1 | grep -viE "$FILT" > ../results/phase6/property_cut.log
echo "cut exit ${PIPESTATUS[0]}" >> ../results/phase6/rest_exits.log
echo "rest end $(date)" >> ../results/phase6/rest_exits.log
