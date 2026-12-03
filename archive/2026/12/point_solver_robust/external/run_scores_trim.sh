#!/bin/bash
# Trimmed remainder of the loss sweep (2026-12-03 10:40): glafic without 0.5/7; lenstronomy's slow cases on models 0-15.
cd "$(dirname "$0")/.."
source ../scripts/env_ral1_local.sh
export PSR_RAL1_AUDIT=0 OMP_NUM_THREADS=1
if [ "$1" = glafic ]; then
  for s in viz_cluster pandora ell_cluster_unseen ell_wild_smacs real_a2744_ell nfwe_cluster nfwe_real_a2744; do
    python external/ext_score.py glafic $s 3.0/5,1.0/6; done
else
  python external/ext_score.py lenstronomy real_a2744_ell 0.25 --models 0:16
  python external/ext_score.py lenstronomy nfwe_cluster 1.0,0.25
  python external/ext_score.py lenstronomy nfwe_real_a2744 1.0
  python external/ext_score.py lenstronomy nfwe_real_a2744 0.25 --models 0:16
fi
echo DONE $1
