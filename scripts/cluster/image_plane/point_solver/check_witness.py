"""Witness, part 1: every problem set loads with its source positions frozen to the committed files.

Loads each of the 40 sets the final run (ral1) validated, through the loader every runner uses
(``ral1_run.load_set``), and reports problems, models and how the sources were frozen. The loaders rebuild every
problem from the library and raise if a rebuilt source position differs from the committed one (``truth.freeze_sources``
against ``truth/<set>.json``; the frozen source files under ``truth/sources/``: 1e-6" tolerance) or if a problem is
missing. This script also fails if a set's committed file is absent (some loaders would otherwise write a new one) or if
anything under ``truth/`` was created or changed while loading.

usage (from the repo root):
    python scripts/cluster/image_plane/point_solver/check_witness.py [--sets a,b,...]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time

import _paths

SETS = (
    # the 18 phase 1-4 sets (truth/<set>.json; the five tuning sets first)
    "galaxy",
    "galaxy_subhalo",
    "simple",
    "viz_cluster",
    "pandora",
    "galaxy_fresh",
    "galaxy_subhalo_fresh",
    "simple_fresh",
    "viz_cluster_fresh",
    "field_edge",
    "high_mag_pandora",
    "high_mag_viz",
    "member_size",
    "member_sweep",
    "open_fold_cluster",
    "open_fold_galaxy",
    "smooth_control",
    "two_plane",
    # wild prior draws (truth/sources/wild/)
    "wild_cluster",
    "wild_cluster_p4",
    "wild_galaxy",
    "wild_galaxy_p4",
    "wild_pandora",
    "wild_pandora_p4",
    # elliptical dPIE (truth/sources/elliptical/ and, where an oracle exists, truth/<set>.json)
    "ell_cluster_tune",
    "ell_cluster_unseen",
    "ell_open_fold",
    "ell_wild_smacs",
    # phase 6 and 7 (truth/sources/phase6/, phase7/)
    "ell_members_p6",
    "ell_members_p6b",
    "ell_wild_smacs_p6",
    "real_a2744_ell",
    "real_a2744_ell_zc",
    "real_members_sweep",
    # phase 8, elliptical NFW (truth/sources/phase8/)
    "nfwe_cluster",
    "nfwe_galaxy",
    "nfwe_merger",
    "nfwe_open_fold",
    "nfwe_pure",
    "nfwe_real_a2744",
)


def frozen_files(name):
    """The committed files that freeze the set's sources (all must exist)."""
    if name.startswith("wild_"):
        return [_paths.SOURCES / "wild" / f"{name}__sources.json"]
    if name in ("ell_members_p6", "ell_members_p6b", "ell_wild_smacs_p6"):
        return [_paths.SOURCES / "phase6" / f"{name}__sources.json"]
    if name in ("real_a2744_ell", "real_a2744_ell_zc", "real_members_sweep"):
        return [_paths.SOURCES / "phase7" / f"{name}__sources.json"]
    if name.startswith("nfwe_"):
        return [_paths.SOURCES / "phase8" / f"{name}__sources.json"]
    if name.startswith("ell_"):
        return [
            _paths.SOURCES / "elliptical" / f"{name}__sources.json",
            _paths.TRUTH / f"{name}.json",
        ]
    return [_paths.TRUTH / f"{name}.json"]


def snapshot():
    return {
        str(p.relative_to(_paths.TRUTH)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(_paths.TRUTH.rglob("*"))
        if p.is_file()
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=",".join(SETS))
    a = ap.parse_args()
    names = [s for s in a.sets.split(",") if s]
    missing = [str(f) for n in names for f in frozen_files(n) if not f.exists()]
    if missing:
        sys.exit("committed freeze files missing:\n  " + "\n  ".join(missing))
    before = snapshot()
    import ral1_run
    import run_certified_jax as rcj

    print(
        f"RESULTS {_paths.RESULTS}\nPyAutoGalaxy {_paths.galaxy_head()} ({_paths.GALAXY_REPO})",
        flush=True,
    )
    print(f"{'set':24s} {'problems':>8s} {'models':>6s} {'scale':>6s}  frozen to", flush=True)
    rows, t_all = [], time.time()
    for name in names:
        t0 = time.time()
        probs, scale = ral1_run.load_set(name)
        n_models = len(rcj.group_by_model(probs))
        how = ", ".join(str(f.relative_to(_paths.RESULTS)) for f in frozen_files(name))
        rows.append((name, len(probs), n_models))
        print(
            f"{name:24s} {len(probs):8d} {n_models:6d} {scale:6.2f}  {how}  ({time.time() - t0:.0f} s)",
            flush=True,
        )
        del probs
    after = snapshot()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    total = sum(r[1] for r in rows)
    print(
        f"\nsets {len(rows)}, problems {total}, models {sum(r[2] for r in rows)}, {time.time() - t_all:.0f} s"
    )
    if changed:
        sys.exit("files under truth/ created or changed while loading:\n  " + "\n  ".join(changed))
    print("every set loaded with sources frozen to the committed files; truth/ unchanged")


if __name__ == "__main__":
    main()
