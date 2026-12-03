import json, sys
import numpy as np
sys.path.insert(0, "/tmp/claude-1000/-home-jammy-Science/92737f1c-41b6-49d7-a10d-19a764e6c977/scratchpad/trace")
import trace_lib as tl, tol_lib as tol
import autolens as al
D = "/home/jammy/Code/PyAutoLabs/lens/autolens_visualization/dataset/cluster/simple/"
tracer = al.from_json(D + "tracer.json")
c, z, t = (0.3, 0.5), 1.0, np.array([10.3599, 8.1492])
# force the image's region to survive the first k steps (tolerant rule), then use the library's strict rule
for k in (0, 1, 2, 3, 4):
    got, kept, searched = tol.solve_tolerant(tracer, c, z, 1.0, 100.0, 0.2 if k else 0.0, f_steps=k)
    found = bool(len(got) and np.linalg.norm(got - t, axis=1).min() < 0.01)
    print(f"tolerant for first {k} step(s), strict after: image found = {found}; kept per step {kept}; searched per step {searched[:5]}")
