"""2026-12-02: why the dense check fails for the wild_pandora_p4/d003/point_3 repair image with beta off by 3.7e-14"."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import run_phase7 as R7
probs, _ = R7.set_problems("wild_pandora_p4")
p = next(q for q in probs if q.label == "wild_pandora_p4/d003/point_3")
lm = R7.exact_map(p)
x = np.array([-46.02959249293301, -15.503997162096045])
beta = lm.beta(x[None])[0] + 3.709141974507642e-14 * np.array([0.0, 1.0])
P = x[None].copy()
for it in range(6):
    F = lm.beta(P) - beta[None]
    J = lm.jacobian(P, step=min(1e-7, 1e-3 * 2e-3))
    d = np.linalg.solve(J, F[..., None])[..., 0]
    print(it, "|F|", np.hypot(*F[0]), "|d|", np.hypot(*d[0]), "det", np.linalg.det(J[0]))
    P = P - d
print("single vs batch beta at x:", lm.beta(x[None])[0] - lm.beta(np.stack([x, x + 1e-3]))[0])
