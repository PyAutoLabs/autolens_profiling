#!/bin/bash
# Phase 7 part C class-512 chain (2026-12-02), after the 512-class slots were confirmed on the zc tuning half; same as C2.
# was done and high_mag_pandora running: the remaining sets; the larger wild sets SUBSAMPLED by whole models (--sub N,
# seed 7070) because other sessions hold the laptop at load 20-46.
cd "$(dirname "$0")"
source env7.sh || exit 1
R=K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7
RB=K256_s0.0025_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7B
L=../results/phase7/partC.log
while kill -0 ${WAITPID:-999999999} 2>/dev/null; do sleep 10; done
echo "start C3 (class512) $(date '+%F %T')" >> $L
for item in "$@"; do
  s=${item%%:*}; n=${item#*:}; [ "$n" = "$s" ] && n=""
  python -u run_phase7.py val7 $s --configs ${R}_rp4-4-6-20 --base $R --fallback $RB ${n:+--sub $n} 2>&1 | grep -E "^val7|Traceback|Error" >> $L
  echo "val7 $s ${n:+sub $n} exit ${PIPESTATUS[0]} $(date '+%T')" >> $L
done
echo "end C3 $(date '+%F %T')" >> $L
