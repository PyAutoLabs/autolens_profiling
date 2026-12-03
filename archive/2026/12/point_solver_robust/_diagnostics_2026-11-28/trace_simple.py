import json
import sys

import numpy as np

sys.path.insert(0, "/tmp/claude-1000/-home-jammy-Science/92737f1c-41b6-49d7-a10d-19a764e6c977/scratchpad/trace")
import trace_lib as tl
import autolens as al

D = "/home/jammy/Code/PyAutoLabs/lens/autolens_visualization/dataset/cluster/simple/"
S = "/mnt/c/Users/Jammy/Workspace/Science/scratch/cluster_solver_grid_2026-11-28/"
tracer = al.from_json(D + "tracer.json")
centres = {1.0: (0.3, 0.5), 2.0: (-0.8, 1.2)}
R = json.load(open(S + "simple_results.json"))["results"]
ds = al.from_json(D + "point_dataset_0.json")
z = float(ds.redshift)
c = centres[z]
ref = np.array(R[ds.name]["0.1"]["pred"]).reshape(-1, 2)
coarse = np.array(R[ds.name]["1.0"]["pred"]).reshape(-1, 2)
missed = [r for r in ref if np.linalg.norm(coarse - r, axis=1).min() > 0.01]
print("family", ds.name, "z", z, "centre", c, "missed at 1.0:", missed)
print("mass centres:", [(type(p).__name__, tuple(np.round(p.centre, 3)), g.redshift) for g in tracer.galaxies
                        for p in g.cls_list_from(cls=al.mp.MassProfile)][:20])
t = missed[0]
res = tl.oracle_local(tracer, c, z, t)
tl.show_oracle(res, t)
for scale in (1.0, 0.5, 0.25):
    rows, lost, found = tl.trace(tracer, c, z, t, scale, 100.0)
    tl.show(rows, lost, found, f"simple point_0, start {scale}\"")
for nd in (2, 3):
    rows, lost, found = tl.trace(tracer, c, z, t, 1.0, 100.0, neighbor_degree=nd)
    tl.show(rows, lost, found, f"simple point_0, start 1.0\", neighbor_degree={nd}")
