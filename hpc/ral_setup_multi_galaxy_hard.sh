#!/bin/bash -l
# RAL login-node setup for the multi_galaxy_hard cells: the N = 40 mge cell (autolens_profiling#540,
# phase 2b; task multi-galaxy-hard-n40) and the N = 35 delaunay / N = 37 rectangular cells
# (autolens_profiling#544, phase 1, GPU-only: A100 jobs only; task multi-galaxy-hard-pixelized,
# the default). Set
# MGH_TASK=multi-galaxy-hard-n40 to set up the mge task's worktree instead.
#
# Run ON THE RAL LOGIN NODE, under nohup (the /mnt/ral filesystem is slow; a checkout can take
# many minutes and a dropped ssh must not kill it):
#
#     nohup bash /mnt/ral/jnightin/profiling/autolens_profiling_wt/ral_setup_multi_galaxy_hard.sh \
#         > /mnt/ral/jnightin/profiling/autolens_profiling_wt/ral_setup_multi_galaxy_hard.log 2>&1 &
#
# (copy this file next to the bundle first: it runs before the worktree exists). It
#   1. verifies the bundle $WTROOT/$MGH_TASK.bundle against the canonical checkout
#      (fetching origin/main once if the bundle's prerequisite commit is missing);
#   2. fetches the branch into refs/remotes/bundle/ and adds the worktree $WT, or fast-forwards it;
#   3. checks the private library checkout PyAuto_$PIN (five repos, each `git describe --tags`
#      == $PIN, the submits' own guard);
#   4. reuses dataset/multi_galaxy_hard/hst if it is missing: copied from the mge task's worktree
#      ($WTROOT/multi-galaxy-hard-n40, the dataset the N = 40 rows were measured on; no
#      re-simulation), else simulated with those pinned libraries (200x200 HST image, a few
#      seconds of compute; the submits would also simulate it under a lock, but doing it here
#      keeps the first leg's wall clean);
#   5. creates the SLURM output/error dirs; prints SETUP_OK and the sbatch lines.
# It never submits anything.
set -euo pipefail

PROFILING=/mnt/ral/jnightin/profiling
CANON=$PROFILING/autolens_profiling
WTROOT=$PROFILING/autolens_profiling_wt
TASK=${MGH_TASK:-multi-galaxy-hard-pixelized}
WT=$WTROOT/$TASK
BUNDLE=$WTROOT/$TASK.bundle
BRANCH=feature/$TASK
# The dataset the N = 40 mge rows were measured on (reused, never re-simulated, by #544).
MGE_DATASET=$WTROOT/multi-galaxy-hard-n40/dataset/multi_galaxy_hard/hst
REF=refs/remotes/bundle/$BRANCH
PIN=2026.12.1.1
PRIVATE=$PROFILING/PyAuto_$PIN
HPC_BASE=/mnt/ral/jnightin/PyAuto
# Optional: export EXPECT_HEAD=<sha> to refuse anything but that commit.
EXPECT_HEAD=${EXPECT_HEAD:-}

echo "== $(date)  $(hostname)"
[ -d "$CANON/.git" ] || [ -f "$CANON/.git" ] || { echo "REFUSING: no canonical checkout at $CANON"; exit 1; }
[ -f "$BUNDLE" ] || { echo "REFUSING: no bundle at $BUNDLE"; exit 1; }

echo "== 1. verify bundle"
if ! git -C "$CANON" bundle verify "$BUNDLE"; then
    echo "bundle prerequisite missing in $CANON; fetching origin main once"
    git -C "$CANON" fetch origin main
    git -C "$CANON" bundle verify "$BUNDLE"
fi

echo "== 2. fetch branch, add or fast-forward worktree"
git -C "$CANON" fetch "$BUNDLE" "+$BRANCH:$REF"
NEW=$(git -C "$CANON" rev-parse "$REF")
echo "bundle $BRANCH = $NEW"
if [ -n "$EXPECT_HEAD" ] && [ "$NEW" != "$(git -C "$CANON" rev-parse "$EXPECT_HEAD")" ]; then
    echo "REFUSING: bundle head $NEW is not EXPECT_HEAD $EXPECT_HEAD"; exit 1
fi
if [ -e "$WT/.git" ]; then
    git -C "$WT" merge --ff-only "$REF"
else
    git -C "$CANON" worktree add -B "$BRANCH" "$WT" "$REF"
fi
HEAD=$(git -C "$WT" rev-parse HEAD)
[ "$HEAD" = "$NEW" ] || { echo "REFUSING: worktree HEAD $HEAD != bundle $NEW"; exit 1; }
echo "worktree $WT at $HEAD"

echo "== 3. private library checkout $PRIVATE"
for r in PyAutoNerves PyAutoFit PyAutoArray PyAutoGalaxy PyAutoLens; do
    [ -d "$PRIVATE/$r/.git" ] || { echo "REFUSING: $PRIVATE/$r missing (create PyAuto_$PIN first)"; exit 1; }
    tag=$(git -C "$PRIVATE/$r" describe --tags)
    printf '%-14s %s %s\n' "$r" "$(git -C "$PRIVATE/$r" rev-parse HEAD)" "$tag"
    [ "$tag" = "$PIN" ] || { echo "REFUSING: $PRIVATE/$r describes as $tag, not $PIN"; exit 1; }
done

echo "== 4. dataset"
DATASET=$WT/dataset/multi_galaxy_hard/hst
if [ -f "$DATASET/data.fits" ] && [ -f "$DATASET/tracer.json" ]; then
    echo "present: $DATASET"
elif [ "$DATASET" != "$MGE_DATASET" ] && [ -f "$MGE_DATASET/data.fits" ] && [ -f "$MGE_DATASET/tracer.json" ]; then
    mkdir -p "$(dirname "$DATASET")"
    cp -r "$MGE_DATASET" "$DATASET"
    for f in "$MGE_DATASET"/*; do
        cmp "$f" "$DATASET/$(basename "$f")" || { echo "REFUSING: copy of $f differs"; exit 1; }
    done
    echo "copied (reused, not re-simulated): $MGE_DATASET -> $DATASET"
else
    (
        set +eu
        cd "$WT"
        export PYAUTO_HPC_BASE=$HPC_BASE
        source "$WT/activate.sh"
        export PYTHONPATH=$PRIVATE/PyAutoNerves:$PRIVATE/PyAutoFit:$PRIVATE/PyAutoArray:$PRIVATE/PyAutoGalaxy:$PRIVATE/PyAutoLens:$PYTHONPATH
        export JAX_PLATFORMS=cpu MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/numba_cache_$USER
        export MPLCONFIGDIR=/tmp/matplotlib_$USER OMP_NUM_THREADS=1
        python3 - <<'EOF_PY'
import sys
sys.path.insert(0, "scripts/misc/campaigns")
from multi_galaxy_hard_p2 import prepare_dataset
prepare_dataset("hst")
EOF_PY
    )
    [ -f "$DATASET/data.fits" ] || { echo "REFUSING: simulation wrote no $DATASET/data.fits"; exit 1; }
    echo "simulated: $DATASET"
fi

echo "== 5. SLURM output/error dirs"
mkdir -p "$WT/hpc/batch_cpu/output" "$WT/hpc/batch_cpu/error" \
         "$WT/hpc/batch_gpu/output" "$WT/hpc/batch_gpu/error" "$WT/output"

echo "SETUP_OK $HEAD"
echo "submit (human go; the mge pair is #540's, already measured):"
if [ "$TASK" = multi-galaxy-hard-n40 ]; then
    echo "  cd $WT/hpc/batch_cpu && sbatch submit_campaign_mgh_multi_galaxy_hard_ral_cpu_hst_fp64"
    echo "  cd $WT/hpc/batch_gpu && sbatch submit_campaign_mgh_multi_galaxy_hard_a100_hst_fp64"
else
    echo "  cd $WT/hpc/batch_gpu && sbatch submit_campaign_mgh_multi_galaxy_hard_delaunay_a100_hst_fp64"
    echo "  cd $WT/hpc/batch_gpu && sbatch submit_campaign_mgh_multi_galaxy_hard_rectangular_a100_hst_fp64"
fi
