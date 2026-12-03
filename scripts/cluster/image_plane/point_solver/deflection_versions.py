"""Library deflections under two PyAutoGalaxy versions (2026-12-02, phase 7 extra): run `dump` once in each environment,
then `compare`.

  python deflection_versions.py dump <out.npz>      (env7.sh = snapshot bf4d9552, or the current checkout)
  python deflection_versions.py compare <a.npz> <b.npz> [--json OUT]

Profiles: every profile family met in the sets galaxy, galaxy_subhalo, pandora, simple, viz_cluster, ell_cluster_tune,
ell_wild_smacs, real_a2744_ell (those that build), up to 3 instances per family, in set order (deterministic). Points per
instance: 10,000 = 5,000 uniform over the set's field + 5,000 at log-uniform radii 1e-4 .. 30" round the profile centre,
uniform angle (seed fixed per instance). The library's own deflections_yx_2d_from (no stable formula, no ratio).
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
import os
import sys

import numpy as np

SETS = (
    "galaxy",
    "galaxy_subhalo",
    "pandora",
    "simple",
    "viz_cluster",
    "ell_cluster_tune",
    "ell_wild_smacs",
    "real_a2744_ell",
)


def dump(out):
    import autogalaxy as ag
    import autolens as al
    import bounds as B
    import run_phase7 as R7

    per_family, meta = {}, {"autogalaxy": ag.__file__, "sets": {}}
    for name in SETS:
        try:
            probs, _ = R7.set_problems(name)
        except Exception as e:
            meta["sets"][name] = f"not built: {type(e).__name__}: {e}"[:300]
            continue
        meta["sets"][name] = len(probs)
        fld = probs[0].field
        seen = set()
        for p in probs:
            k = id(p.lensmap.raw_tracer)
            if k in seen:
                continue
            seen.add(k)
            for q, _ in B.mass_profiles(p.lensmap):
                fam = type(q).__name__
                lst = per_family.setdefault(fam, [])
                if len(lst) >= 3:
                    continue
                c = np.asarray(getattr(q, "centre", (0.0, 0.0)), float)
                rng = np.random.default_rng(1000 + 7 * len(lst) + sum(map(ord, fam)))
                o, h = np.asarray(fld["origin"], float), 0.5 * fld["size"]
                U = o + rng.uniform(-h, h, (5000, 2))
                r = 10 ** rng.uniform(-4, np.log10(30.0), 5000)
                a = rng.uniform(0, 2 * np.pi, 5000)
                P = np.concatenate([U, c + r[:, None] * np.stack([np.sin(a), np.cos(a)], 1)])
                with np.errstate(all="ignore"):
                    D = np.asarray(q.deflections_yx_2d_from(grid=al.Grid2DIrregular(P)), float)
                lst.append({"set": name, "label": p.label, "repr": repr(q)[:400], "P": P, "D": D})
    arrs = {}
    for fam, lst in per_family.items():
        for i, d in enumerate(lst):
            arrs[f"{fam}|{i}|P"] = d["P"]
            arrs[f"{fam}|{i}|D"] = d["D"]
            meta.setdefault("instances", {})[f"{fam}|{i}"] = {
                k: d[k] for k in ("set", "label", "repr")
            }
    np.savez(out, meta=json.dumps(meta), **arrs)
    print(json.dumps(meta["sets"]), sorted(per_family))


def compare(fa, fb, jout=None):
    A, Bz = np.load(fa), np.load(fb)
    ma, mb = json.loads(str(A["meta"])), json.loads(str(Bz["meta"]))
    res = {
        "a": ma["autogalaxy"],
        "b": mb["autogalaxy"],
        "sets_a": ma["sets"],
        "sets_b": mb["sets"],
        "families": {},
    }
    keys = sorted(
        {k.rsplit("|", 1)[0] for k in A.files if k.endswith("|D")}
        | {k.rsplit("|", 1)[0] for k in Bz.files if k.endswith("|D")}
    )
    for k in keys:
        fam = k.split("|")[0]
        f = res["families"].setdefault(
            fam,
            {
                "instances": 0,
                "max_abs_diff": 0.0,
                "max_rel_diff": 0.0,
                "nan_mismatch": 0,
                "missing": 0,
                "points": 0,
                "max_abs_at": None,
            },
        )
        if f"{k}|D" not in A.files or f"{k}|D" not in Bz.files:
            f["missing"] += 1
            continue
        assert np.array_equal(A[f"{k}|P"], Bz[f"{k}|P"]), k
        a, b = A[f"{k}|D"], Bz[f"{k}|D"]
        fa_, fb_ = np.isfinite(a).all(1), np.isfinite(b).all(1)
        f["nan_mismatch"] += int((fa_ != fb_).sum())
        both = fa_ & fb_
        d = np.hypot(*(a[both] - b[both]).T)
        rel = d / np.maximum(np.hypot(*a[both].T), 1e-300)
        f["instances"] += 1
        f["points"] += int(len(a))
        if len(d) and d.max() > f["max_abs_diff"]:
            f["max_abs_diff"] = float(d.max())
            f["max_abs_at"] = {"instance": k, "point": A[f"{k}|P"][both][int(d.argmax())].tolist()}
        f["max_rel_diff"] = max(f["max_rel_diff"], float(rel.max()) if len(rel) else 0.0)
        f.setdefault("nonfinite_a", 0)
        f.setdefault("nonfinite_b", 0)
        f["nonfinite_a"] += int((~fa_).sum())
        f["nonfinite_b"] += int((~fb_).sum())
    print(json.dumps(res, indent=1, default=float))
    if jout:
        open(jout, "w").write(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2])
    else:
        compare(
            sys.argv[2],
            sys.argv[3],
            sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == "--json" else None,
        )
