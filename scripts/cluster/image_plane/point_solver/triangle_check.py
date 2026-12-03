"""Library-equivalent triangle (A0, nd1, r0, D0) on simple/pandora, scored with score_generic (for the seed comparison)."""

import sys, json
import _paths  # noqa: F401  (harness, prototype/ and _oracle on sys.path)
import cases as cs, solver_proto as sp, score_generic as sg, truth as tr

case, scales, n = sys.argv[1], [float(x) for x in sys.argv[2].split(",")], int(sys.argv[3])
probs = cs.get_problems(case, n=n)
T = tr.load_truth(case)
probs = [p for p in probs if p.truth_key in T["problems"]]
out = {}
for s in scales:
    cfg = sp.SolverConfig(scale=s)

    def fn(p):
        o = sp.solve(p.lensmap, p.beta, p.field, cfg)
        return {
            "images": o["images"],
            "stats": {"evals": sum(o["counts"].values()), "step0": o["counts"]["step0"]},
        }

    r = sg.score_solver(
        case, probs, fn, f"tri_A0_s{s:g}", truth=T, write=False, table_keys=["evals", "step0"]
    )
    out[f"A0_s{s:g}_nd1_r0_D0"] = {
        k: r[k]
        for k in (
            "problems",
            "roots",
            "lost",
            "spurious",
            "unmatched_real",
            "duplicates",
            "stats_mean",
        )
    }
    (cs.RESULTS / "seed_runs" / f"triangle_check__{case}.json").write_text(
        json.dumps(out, indent=1)
    )
