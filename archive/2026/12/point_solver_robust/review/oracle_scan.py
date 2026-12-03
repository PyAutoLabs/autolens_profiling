"""
Scan for silent oracle misses: a small SIS member placed at random offsets beside each
host image (calibration host: Isothermal b=1.6 + shear 0.1, beta=(0.05,0.03)). For each
configuration compare oracle.solve(h) [with its h/2 stability pass] against the local
truth (oracle machinery on a 0.6" box around the member at h=0.002).

Reports: SILENT = stable=True but an accepted-truth root with |mu|>0.1 is missing;
UNSTABLE = flagged (the sweep would drop the draw); OK.
"""
import sys
import time

import numpy as np

sys.path.insert(0, "/home/jammy/Code/PyAutoLabs/lens/autolens_profiling/scripts/cluster/image_plane")
sys.path.insert(0, "/home/jammy/Science/Science/development/point_solver_robust/review")
import _oracle  # noqa: E402
from oracle_counterexample import tracer, accepted  # noqa: E402

rng = np.random.default_rng(7)
beta = np.array([0.05, 0.03])
box = (-3.0, 3.0, -3.0, 3.0)
H = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
N = int(sys.argv[2]) if len(sys.argv) > 2 else 24
T_MAX = float(sys.argv[3]) if len(sys.argv) > 3 else 240

host_roots = [r["position"] for r in accepted(_oracle.solve(_oracle.LensEquation(tracer()), 1, beta, box, 0.05))]
t_start = time.time()
tally = {"OK": 0, "UNSTABLE": 0, "SILENT": 0}
for k in range(N):
    if time.time() - t_start > T_MAX:
        break
    img = np.array(host_roots[k % 4])
    b_m = float(10 ** rng.uniform(-2.7, -1.3))
    off = rng.normal(0, 1.0, 2) * b_m
    centre = img + off
    eq = _oracle.LensEquation(tracer(centre, b_m))
    res = _oracle.solve(eq, 1, beta, box, H)
    found = np.array([r["position"] for r in accepted(res)]).reshape(-1, 2)
    lb = (centre[0] - 0.3, centre[0] + 0.3, centre[1] - 0.3, centre[1] + 0.3)
    truth = [r for r in accepted(_oracle.solve(eq, 1, beta, lb, 0.002))
             if np.all(np.abs(np.array(r["position"]) - centre) < 0.25) and abs(r["magnification"]) > 0.1]
    missing = [r for r in truth if not len(found) or np.hypot(*(found - r["position"]).T).min() > 1e-5]
    stable = res["stability"]["stable"]
    verdict = "OK" if not missing and stable else ("UNSTABLE" if not stable else "SILENT")
    tally[verdict] += 1
    if verdict != "OK":
        print(f"{verdict}: image {k % 4} b_m={b_m:.4f} offset={off.round(5).tolist()} truth n={len(truth)} "
              f"missing mu={[round(r['magnification'], 3) for r in missing]} at {[np.round(r['position'], 5).tolist() for r in missing]}")
print(f"h={H}: {tally}  ({time.time() - t_start:.0f}s)")
