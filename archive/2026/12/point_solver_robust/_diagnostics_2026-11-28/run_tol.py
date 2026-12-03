"""usage: run_tol.py simple|pandora [trace]"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/tmp/claude-1000/-home-jammy-Science/92737f1c-41b6-49d7-a10d-19a764e6c977/scratchpad/trace")
import trace_lib as tl
import tol_lib as tol
import grid_lib as gl
import autolens as al

S = "/mnt/c/Users/Jammy/Workspace/Science/scratch/cluster_solver_grid_2026-11-28/"
OUT = "/tmp/claude-1000/-home-jammy-Science/92737f1c-41b6-49d7-a10d-19a764e6c977/scratchpad/trace/"
which = sys.argv[1]
if which == "simple":
    D = "/home/jammy/Code/PyAutoLabs/lens/autolens_visualization/dataset/cluster/simple/"
    tracer = al.from_json(D + "tracer.json")
    centres = {1.0: (0.3, 0.5), 2.0: (-0.8, 1.2)}
    fams = []
    for i in (0, 1):
        ds = al.from_json(D + f"point_dataset_{i}.json")
        fams.append(dict(name=ds.name, centre=centres[float(ds.redshift)], redshift=float(ds.redshift)))
    R = json.load(open(S + "simple_results.json"))["results"]
    FIELD = 100.0
else:
    import pandora_model as pm
    from pathlib import Path
    pm.dataset_path = Path('/home/jammy/Code/PyAutoLabs/lens/autolens_workspace/dataset/cluster/a2744')
    dataset_list, _ = pm.build()
    lens_tracer = al.from_json(S + "pandora_maxlike_tracer.json")
    lenses = [g for g in lens_tracer.galaxies if g.redshift < 0.5]
    sources = [al.Galaxy(redshift=d.redshift, **{d.name: al.ps.PointSolved()}) for d in dataset_list]
    tracer = al.Tracer(galaxies=lenses + sources)
    fams = [dict(name=d.name, centre=gl.solved_centre(d, tracer), redshift=float(d.redshift)) for d in dataset_list]
    R = json.load(open(S + "pandora_partial.json"))
    R = R.get("results", R)
    FIELD = 120.0

ctr = gl.CachedLensPlaneTracer(tracer)
scales_trace = (1.0, 0.5, 0.25, 0.2)

if len(sys.argv) > 2 and sys.argv[2] == "trace":
    for fam in fams:
        ref = np.array(R[fam["name"]]["0.1"]["pred"]).reshape(-1, 2)
        targets = {}
        for s in ("1.0", "0.5", "0.25", "0.2"):
            tr = np.array(R[fam["name"]][s]["pred"]).reshape(-1, 2)
            for r in ref:
                if len(tr) == 0 or np.linalg.norm(tr - r, axis=1).min() > 0.01:
                    targets.setdefault(tuple(np.round(r, 4)), []).append(s)
        for t, missed_at in targets.items():
            print(f"\n==== {fam['name']} z={fam['redshift']} target {t} missed at {missed_at}", flush=True)
            res = tl.oracle_local(tracer, fam["centre"], fam["redshift"], np.array(t), half=2.0, h=0.02)
            tl.show_oracle(res, t)
            for s in scales_trace:
                rows, lost, found = tl.trace(ctr, fam["centre"], fam["redshift"], t, s, FIELD)
                tl.show(rows[: (lost + 2 if lost is not None else 4)], lost, found, f"start {s}\"")
    sys.exit()

# tolerant containment: completeness against the 0.1" reference, and candidate counts
results = {}
for scale in (1.0, 0.5):
    for f, fs in ((0.0, None), (0.1, None), (0.2, None), (0.3, None), (0.5, None), (0.3, 3)):
        t0 = time.perf_counter()
        n_ref = n_found = n_extra = 0
        kmax = 0
        ksum0 = 0
        misses = []
        for fam in fams:
            ref = np.array(R[fam["name"]]["0.1"]["pred"]).reshape(-1, 2)
            got, kept_counts, searched = tol.solve_tolerant(ctr, fam["centre"], fam["redshift"], scale, FIELD, f, f_steps=fs)
            n_ref += len(ref)
            for r in ref:
                if len(got) and np.linalg.norm(got - r, axis=1).min() < 0.01:
                    n_found += 1
                else:
                    misses.append((fam["name"], [round(float(x), 2) for x in r]))
            n_extra += sum(1 for g in got if len(ref) == 0 or np.linalg.norm(ref - g, axis=1).min() > 0.01)
            kmax = max(kmax, max(kept_counts))
            ksum0 += kept_counts[0]
        key = f"scale {scale} f {f} steps {fs}"
        results[key] = dict(found=n_found, ref=n_ref, extra=n_extra, kept_max=kmax, kept_step0_total=ksum0, misses=misses)
        print(f"{key}: found {n_found}/{n_ref} extra {n_extra} | max kept in any step {kmax} | step-0 kept (all families) {ksum0}"
              f" | misses {misses} | {time.perf_counter() - t0:.0f}s", flush=True)
json.dump(results, open(OUT + f"tol_{which}.json", "w"), indent=1)
