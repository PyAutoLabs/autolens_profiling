"""Phase 7 part C: per-problem slot needs on the TUNING sets, against the model structure (scale, profile counts).

Reads the second-freeze runs (K 512 with pc kc fc; peak kept = n_pass_max, Newton cells = n_need_newton, cut candidates
= n_cut_cand_max) of the tuning sets and prints, per set and per structure class, the distribution of the needs.
usage: python phase7_rule.py
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
from collections import defaultdict

import numpy as np

import cases as cs
import bounds as B
import solver_certified_jax as SJ

F2 = "K512_s0.01_ck_kn64_cc512_sr4_cr1024_mf0.1_p5_pc_kc_fs512_fc_co"
P6 = cs.RESULTS / "phase6"
P7 = cs.RESULTS / "phase7"
TUNING = (
    "galaxy",
    "galaxy_subhalo",
    "simple",
    "viz_cluster",
    "pandora",
    "ell_cluster_tune",
    "ell_wild_smacs",
    "ell_members_p6",
    "real_a2744_ell",
    "real_a2744_ell_zc",
)


def rows_of(name):
    for f in (
        P7 / f"val_{name}__{F2}.json",
        P6 / f"val_{name}__{F2}.json",
        P6 / f"{name}__{F2}.json",
    ):
        if f.exists():
            d = json.loads(f.read_text())
            rows = d.get("rows") or {r["label"]: r for r in d["problems"]}
            if name.startswith("real_"):
                import cases_phase7 as C7

                rows = {k: v for k, v in rows.items() if C7.half_of(k) == "tune"}
            return rows
    raise FileNotFoundError(name)


def structure(name):
    """label -> (n mass profiles, n pieces, n cored/elliptical members) from the problems."""
    import run_phase7 as R7

    probs, scale = R7.set_problems(name)
    out, seen = {}, {}
    for p in probs:
        k = id(p.lensmap.raw_tracer)
        if k not in seen:
            profs = [q for q, _ in B.mass_profiles(p.lensmap)]
            n_ed = sum(type(q).__name__ in SJ.EDPIE_CLASSES for q in profs)
            cored = sum(
                1 for q in profs if float(getattr(q, "ra", getattr(q, "r_core", 0.0)) or 0.0) > 0
            )
            seen[k] = {
                "n_mass": len(profs),
                "n_pieces": len(profs) + n_ed,
                "n_elliptical_dpie": n_ed,
                "n_cored": cored,
            }
        out[p.label] = dict(seen[k], scale=scale)
    return out


def main():
    res = {}
    for name in TUNING:
        rows = rows_of(name)
        st = structure(name)
        pk = np.array([r.get("n_pass_max") or 0 for r in rows.values() if not r["refused"]])
        nn = np.array([r.get("n_need_newton") or 0 for r in rows.values() if not r["refused"]])
        cc = np.array([r.get("n_cut_cand_max") or 0 for r in rows.values() if not r["refused"]])
        nm = np.array([st[l]["n_mass"] for l, r in rows.items() if not r["refused"]])
        res[name] = {
            "problems": len(pk),
            "scale": st[next(iter(rows))]["scale"],
            "n_mass": [int(nm.min()), int(nm.max())],
            "peak": [
                int(np.median(pk)),
                int(np.percentile(pk, 90)),
                int(np.percentile(pk, 99)),
                int(pk.max()),
            ],
            "need_newton_max": int(nn.max()),
            "cut_cand_max": int(cc.max()),
            "frac_over": {K: float(np.mean(pk > K)) for K in (64, 128, 256, 512)},
            "per_problem": [
                (int(st[l]["n_mass"]), int(r.get("n_pass_max") or 0))
                for l, r in rows.items()
                if not r["refused"]
            ],
        }
        print(
            name, json.dumps({k: v for k, v in res[name].items() if k != "per_problem"}), flush=True
        )
    (P7 / "rule_tuning_needs.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
