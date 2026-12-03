#!/bin/bash
# External-code loss sweep (2026-12-03). usage: bash external/run_scores.sh <code>   (from scripts/)
cd "$(dirname "$0")/.."
source ../scripts/env_ral1_local.sh
export PSR_RAL1_AUDIT=0 OMP_NUM_THREADS=1
code=$1
CL="viz_cluster pandora ell_cluster_unseen ell_wild_smacs real_a2744_ell nfwe_cluster nfwe_real_a2744"
case $code in
  lenstool)    G="31,101";        C="31,101,301" ;;
  glafic)      G="0.3/5,0.1/5";   C="3.0/5,1.0/6,0.5/7" ;;
  lenstronomy) G="0.05,0.01";     C="1.0,0.25" ;;
esac
python external/ext_score.py $code galaxy $G
for s in $CL; do python external/ext_score.py $code $s $C; done
echo DONE $code
