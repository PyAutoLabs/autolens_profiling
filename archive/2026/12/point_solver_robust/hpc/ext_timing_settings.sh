# Settings for hpc/ext_timing.sh (2026-12-03), from the local loss sweep (results/external/lost_classified.json):
# each code at its coarse/default setting and at the finest setting scored. No code reached zero loss on every
# cluster set within these settings; Lenstool 1001 is added because it recovered the viz_cluster image beside a
# zero-core member that 31-301 all lose.
CL="viz_cluster pandora ell_cluster_unseen smacs a2744 nfwe_cluster nfwe_real_a2744"
LT_SPECS=("galaxy=31;101");  GL_SPECS=("galaxy=0.3/5;0.1/5");  LN_SPECS=("galaxy=0.05;0.01")
for c in $CL; do
  LT_SPECS+=("$c=31;101;301;1001"); GL_SPECS+=("$c=3.0/5;1.0/6"); LN_SPECS+=("$c=1.0;0.25")
done
