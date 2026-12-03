#!/bin/bash
# Phase 7 part D (2026-12-02): the quiet timing block, after every other phase-7 run has finished.
cd "$(dirname "$0")"
source env7.sh || exit 1
while kill -0 ${WAITPID:-999999999} 2>/dev/null; do sleep 10; done
python -u time_phase7.py --cfgs "rule+rp=K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20,rule=K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7,phase5=K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5,freeze2=K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co" --resolve a2744 --fallback K256_s0.0025_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7B --max-wait 1800 > ../results/phase7/timing_phase7.log 2>&1
echo "timing exit $? $(date '+%F %T')" >> ../results/phase7/timing_phase7.log
