"""Which wild problems did the proven-faint class un-flag (n_unresolved_raw > 0, n_faint > 0, not flagged), and how many
of those were compared with the NumPy reference (the only independent check of the faint class on wild draws)?
Also: how many unflagged problems were compared at all (a silent loss can only occur in an unflagged problem).
Reads result files only.
"""
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
W = ROOT / "results" / "certified_jax" / "wild"
CFG = "K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p4"
for name in ("wild_galaxy", "wild_cluster", "wild_pandora", "wild_galaxy_p4", "wild_cluster_p4", "wild_pandora_p4"):
    rows = {}
    for f in sorted(glob.glob(str(W / f"{name}__{CFG}*.json"))):
        if "posthoc" in f:
            continue
        d = json.loads(open(f).read())
        if d.get("cfg") != CFG:
            continue
        rows.update(d.get("rows", d.get("problems", {})) if isinstance(d.get("rows", d.get("problems")), dict) else
                    {r["label"]: r for r in d.get("rows", d.get("problems", []))})
    cmp = json.loads((W / f"{name}__compare4__{CFG}.json").read_text())
    crow = {r["label"]: r for r in cmp["rows"] if not r.get("missing")}
    fl = lambda r: r["refused"] or r["overflow"] or r["n_unresolved"] > 0
    unflag_by_faint = [l for l, r in rows.items() if not fl(r) and r.get("n_faint", 0) > 0 and r.get("n_unresolved_raw", 0) > 0]
    unflagged = [l for l, r in rows.items() if not fl(r)]
    cmp_unflagged = [l for l in crow if l in rows and not fl(rows[l])]
    roots_unfl = sum(crow[l]["numpy_roots"] for l in cmp_unflagged)
    print(f"{name:16s} problems {len(rows):5d} unflagged {len(unflagged):5d}; compared {len(crow):4d} of which unflagged "
          f"{len(cmp_unflagged):4d} ({roots_unfl} NumPy roots); un-flagged by the faint class {len(unflag_by_faint):3d}, "
          f"of those compared {sum(l in crow for l in unflag_by_faint):3d}")
