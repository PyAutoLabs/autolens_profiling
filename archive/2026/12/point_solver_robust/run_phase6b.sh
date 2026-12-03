#!/bin/bash
# Phase 6b validation: the second frozen configuration on every set + the fresh ell_members_p6b, then planted on it.
cd "$(dirname "$0")"
source env6.sh
F=K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co
FB=K1024_s0.0025_ck_kn64_cc512_sr4_cr2048_mf0.1_p5_pc_kc_fs1024_fc_co
L=../results/phase6/validation_6b.log
echo "start $(date '+%F %T')" >> $L
for s in ell_members_p6b ell_wild_smacs_p6 ell_cluster_unseen ell_open_fold wild_galaxy wild_cluster wild_pandora wild_galaxy_p4 wild_cluster_p4 wild_pandora_p4 galaxy galaxy_subhalo simple viz_cluster pandora field_edge galaxy_fresh galaxy_subhalo_fresh high_mag_pandora high_mag_viz member_size member_sweep open_fold_cluster open_fold_galaxy simple_fresh smooth_control two_plane viz_cluster_fresh; do
  python -u run_phase6.py validate $s --configs $F --fallback $FB 2>&1 | grep -E "^validate|Traceback|Error" >> $L
  echo "validate $s exit ${PIPESTATUS[0]}" >> ../results/phase6/exits_6b.log
done
for s in ell_members_p6b; do
  python -u run_phase6.py planted $s --configs $F --n 300 2>&1 | grep -E "^planted|Traceback|Error" >> $L
done
echo "end $(date '+%F %T')" >> $L
