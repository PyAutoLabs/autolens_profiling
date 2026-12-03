#!/bin/bash
# Phase 7 part D, library rows (2026-12-02): the first block's library items failed (RecursionError in time_phase7's
# _lib_worker patch, fixed); re-run the library solver alone on the five non-A2744 cases (A2744's library compile was
# abandoned after 900 s in the first block).
cd "$(dirname "$0")"
source env7.sh || exit 1
while kill -0 ${WAITPID:-999999999} 2>/dev/null; do sleep 10; done
python -u time_phase7.py --cfgs "x=x" --skip-certified --cases galaxy,viz_cluster,pandora,ell_cluster_unseen,smacs --max-wait 900 > ../results/phase7/timing_phase7_lib.log 2>&1
echo "timing lib exit $? $(date '+%F %T')" >> ../results/phase7/timing_phase7_lib.log
