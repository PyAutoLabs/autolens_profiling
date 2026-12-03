#!/bin/bash
# RAL run "ral1" (2026-12-02): build everything the project needs that is not in scripts/ or results/, so the runs need
# no /home/jammy path. Only `git archive` is run on the shared checkouts (read-only); nothing there is checked out,
# pulled or edited.
#
#   $SNAP/PyAutoGalaxy        PyAutoGalaxy 67fcc7fc (main after the elliptical deflection / gradient PRs): autogalaxy/ only
#   $SNAP/autolens_profiling  autolens_profiling 72939f36 (the commit the project pins): ruff.toml, top-level _*.py,
#                             config/, scripts/; plus dataset/cluster/viz_cluster/positions.json from the phase-7 snapshot
#                             (an oracle product _datasets.py writes if missing; copying it stops every task re-deriving it)
#   $SNAP/pydeps/mpmath       mpmath from the local venv (not installed on RAL)
#   $DATA/a2744               the four CSVs pandora_model.build / cases_phase7.catalogue open
#   $DATA/smacs0723           halos.csv, members.csv (cases_elliptical)
#   $DATA/pandora             pandora_model.py, grid_lib.py, pandora_maxlike_tracer.json (cases.PANDORA_DIR, T.GRID_LIB)
#
# usage: scripts/make_snapshots_ral1.sh            (SNAP=<project>/snap, DATA=<project>/data)
#        SNAP=/some/dir DATA=/other/dir scripts/make_snapshots_ral1.sh
# Existing PyAutoGalaxy / autolens_profiling / pydeps / data subdirectories under SNAP / DATA are replaced.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(dirname "$HERE")"
SNAP="${SNAP:-$PROJECT/snap}"
DATA="${DATA:-$PROJECT/data}"
GAL=/home/jammy/Code/PyAutoLabs/galaxy/PyAutoGalaxy
PROF=/home/jammy/Code/PyAutoLabs/lens/autolens_profiling
WS=/home/jammy/Code/PyAutoLabs/lens/autolens_workspace/dataset/cluster
PANDORA=/mnt/c/Users/Jammy/Workspace/Science/scratch/cluster_solver_grid_2026-11-28
OLD_SNAP="${OLD_SNAP:-/tmp/claude-1000/-home-jammy-Science/92737f1c-41b6-49d7-a10d-19a764e6c977/scratchpad/snap}"
GAL_COMMIT=67fcc7fc
PROF_COMMIT=72939f36
PY_SITE="${PY_SITE:-$HOME/venv/PyAuto313/lib/python3.13/site-packages}"

mk() {  # repo commit name paths...
  local repo=$1 commit=$2 name=$3; shift 3
  local d="$SNAP/$name"
  rm -rf "$d"; mkdir -p "$d"
  git -C "$repo" archive "$commit" "$@" | tar -x -C "$d"
  echo "$name $(git -C "$repo" rev-parse --short "$commit") -> $d ($(find "$d" -type f | wc -l) files)"
}
mkdir -p "$SNAP" "$DATA"
mk "$GAL" $GAL_COMMIT PyAutoGalaxy autogalaxy
mk "$PROF" $PROF_COMMIT autolens_profiling ruff.toml _adapt_image_util.py _production_config.py _profile_cli.py _script_routes.py config scripts
if [ -f "$OLD_SNAP/autolens_profiling/dataset/cluster/viz_cluster/positions.json" ]; then
  mkdir -p "$SNAP/autolens_profiling/dataset/cluster/viz_cluster"
  cp "$OLD_SNAP/autolens_profiling/dataset/cluster/viz_cluster/positions.json" "$SNAP/autolens_profiling/dataset/cluster/viz_cluster/"
  echo "viz_cluster positions.json copied from $OLD_SNAP"
else
  echo "WARNING: no viz_cluster positions.json under $OLD_SNAP; _datasets.py will derive it on first use (writes into the snapshot)" >&2
fi
rm -rf "$SNAP/pydeps"; mkdir -p "$SNAP/pydeps"
cp -r "$PY_SITE/mpmath" "$SNAP/pydeps/"
find "$SNAP/pydeps" -name __pycache__ -type d -prune -exec rm -rf {} +
echo "pydeps/mpmath $(python3 -c "import re,sys;print(re.search(r\"__version__ = '([^']+)'\", open(sys.argv[1]).read()).group(1))" "$SNAP/pydeps/mpmath/__init__.py" 2>/dev/null) ($(find "$SNAP/pydeps" -type f | wc -l) files)"
{ echo "PyAutoGalaxy $(git -C "$GAL" rev-parse $GAL_COMMIT)"; echo "autolens_profiling $(git -C "$PROF" rev-parse $PROF_COMMIT)";
  echo "built $(date '+%F %T')"; } > "$SNAP/COMMITS.txt"

rm -rf "$DATA/a2744" "$DATA/smacs0723" "$DATA/pandora"
mkdir -p "$DATA/a2744" "$DATA/smacs0723" "$DATA/pandora"
cp "$WS/a2744/"{mass.csv,point.csv,point_datasets.csv,scaling_galaxies.csv} "$DATA/a2744/"
cp "$WS/smacs0723/"{halos.csv,members.csv} "$DATA/smacs0723/"
cp "$PANDORA/"{pandora_model.py,grid_lib.py,pandora_maxlike_tracer.json} "$DATA/pandora/"
( cd "$DATA" && sha256sum a2744/* smacs0723/* pandora/* > SHA256SUMS )
echo "data -> $DATA ($(find "$DATA" -type f | wc -l) files)"
