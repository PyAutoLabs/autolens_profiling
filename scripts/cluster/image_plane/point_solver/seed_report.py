"""Print compact tables from results/seed_runs/<stage>__<case>.jsonl.

usage: python seed_report.py <stage> <case> [--sort cost|lost] [--max-lost N]
Cost columns are JAX-equivalent evaluations (value = 1, value + Jacobian = 3):
  seed/model   seed table per lens model;  newton/src  Newton (+ initial evals) per source;
  amort/src    seed/model x models / sources + newton/src.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import json
import sys

import cases as cs

OUT = cs.RESULTS / "seed_runs"


def load(stage, case):
    rows = []
    for p in sorted(OUT.glob(f"{stage}__{case}.jsonl")) + sorted(
        OUT.glob(f"{stage}__{case}__h*.jsonl")
    ):
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    for r in rows:
        m = r["stats_mean"]
        models = r["cost"]["models"]
        r["seed_model"] = m.get("seed_jaxeq", 0)
        r["newton_src"] = m.get("newton_jaxeq", 0)
        r["amort_src"] = r["seed_model"] * models / max(r["problems"], 1) + r["newton_src"]
    return rows


def fmt(r):
    return (
        f"{r['name']:<44} lost {r['lost']:3d}/{r['roots']:<4d} spur {r['spurious']:2d} unm {r['unmatched_real']:2d} "
        f"dup {r['duplicates']:2d} par {r['parity_mismatch']:2d} | seed/model {r['seed_model']:7.0f} "
        f"newton/src {r['newton_src']:7.0f} amort/src {r['amort_src']:7.0f} cand {r['stats_mean'].get('cand', 0):6.1f} "
        f"maxcand {r['stats_max'].get('cand_total', 0):5.0f} over {r['stats_max'].get('overflow', 0):4.0f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("case")
    ap.add_argument("--sort", default=None)
    ap.add_argument("--max-lost", type=int, default=None)
    a = ap.parse_args()
    rows = load(a.stage, a.case)
    if a.max_lost is not None:
        rows = [r for r in rows if r["lost"] <= a.max_lost]
    if a.sort == "cost":
        rows.sort(key=lambda r: r["amort_src"])
    elif a.sort == "lost":
        rows.sort(key=lambda r: (r["lost"], r["amort_src"]))
    for r in rows:
        print(fmt(r))


if __name__ == "__main__":
    sys.exit(main())
