#!/bin/bash
# Phase 6 part C: the FROZEN configuration, unchanged, on every validation set (written after the freeze; see
# results/_progress_phase6.md). One set per process (run_certified_jax._RATIO is keyed by id(tracer)).
set -u
cd "$(dirname "$0")"
source ~/venv/PyAuto313/bin/activate
source ~/Code/PyAutoLabs/activate.sh
export MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib
FROZEN=${FROZEN:?}
FB=${FB:?}
LOG=../results/phase6/validation.log
echo "start $(date '+%F %T') PyAutoGalaxy $(git -C ~/Code/PyAutoLabs/galaxy/PyAutoGalaxy rev-parse --short HEAD)" >> $LOG
GRID="galaxy galaxy_subhalo simple viz_cluster pandora field_edge galaxy_fresh galaxy_subhalo_fresh high_mag_pandora high_mag_viz member_size member_sweep open_fold_cluster open_fold_galaxy simple_fresh smooth_control two_plane viz_cluster_fresh"
WILD="wild_galaxy wild_cluster wild_pandora wild_galaxy_p4 wild_cluster_p4 wild_pandora_p4"
for s in ${SETS:-$GRID ell_cluster_unseen ell_open_fold $WILD ell_wild_smacs_p6 ell_members_p6}; do
  python -u run_phase6.py validate $s --configs $FROZEN --fallback $FB 2>&1 | grep -E "^validate|Traceback|Error" >> $LOG
done
for s in ${PLANT:-$WILD ell_wild_smacs ell_wild_smacs_p6 ell_members_p6}; do
  python -u run_phase6.py planted $s --configs $FROZEN --n 300 2>&1 | grep -E "^planted|Traceback|Error" >> $LOG
done
echo "end $(date '+%F %T')" >> $LOG
