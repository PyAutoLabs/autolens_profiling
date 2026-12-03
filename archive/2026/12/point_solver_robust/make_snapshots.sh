#!/bin/bash
# Recreate the read-only library snapshots used by phases 6 and 7 (2026-12-02, after a reboot wiped the scratchpad copies).
#   PyAutoGalaxy       bf4d9552  -> $PSR_SNAP/PyAutoGalaxy
#   autolens_profiling 72939f36  -> $PSR_SNAP/autolens_profiling
# PSR_SNAP defaults to the session scratchpad path the phase-6/7 runs used. Only `git archive` is run on the shared
# checkouts (read-only); nothing there is checked out, pulled or edited. Existing snapshot directories are replaced.
set -euo pipefail
PSR_SNAP="${PSR_SNAP:-/tmp/claude-1000/-home-jammy-Science/92737f1c-41b6-49d7-a10d-19a764e6c977/scratchpad/snap}"
GAL=~/Code/PyAutoLabs/galaxy/PyAutoGalaxy
PROF=~/Code/PyAutoLabs/lens/autolens_profiling
mk() {  # repo commit name
  local d="$PSR_SNAP/$3"
  rm -rf "$d"; mkdir -p "$d"
  git -C "$1" archive "$2" | tar -x -C "$d"
  echo "$3 $(git -C "$1" rev-parse --short "$2") -> $d ($(find "$d" -type f | wc -l) files)"
}
mk "$GAL" bf4d9552 PyAutoGalaxy
mk "$PROF" 72939f36 autolens_profiling
