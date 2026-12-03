"""2026-12-02: the one repair image on planted wild_pandora_p4 (rule + repair) that the dense local Newton search did not
confirm (resid 3.7e-14" at the point). Is it a real image? Checks with the exact NumPy map: residual, |mu|, distance to the
nearest zero-core centre, and the dense search at smaller boxes / FD steps."""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import run_phase7 as R7, bounds as B
probs, scale = R7.set_problems("wild_pandora_p4")
p = next(q for q in probs if q.label == "wild_pandora_p4/d003/point_3")
lm = R7.exact_map(p)
x = np.array([-46.02959249293301, -15.503997162096045])
beta = lm.beta(x[None])[0]                       # the run's plant beta matched this to 3.7e-14"
J = lm.jacobian(x[None], step=1e-8)[0]
cents = [(np.asarray(q.centre, float), type(q).__name__, getattr(q, "ra", None)) for q, _ in B.mass_profiles(p.lensmap) if hasattr(q, "centre")]
d = sorted((float(np.hypot(*(c - x))), n, ra) for c, n, ra in cents)[:3]
out = {"det_A": float(np.linalg.det(J)), "mu": float(1 / np.linalg.det(J)), "nearest_centres": d}
for box in (2e-3, 1e-4, 1e-5, 1e-6):
    for n_ in (5, 9):
        ok, res = R7.is_real_image(lm, beta, x, box=box, n=n_)
        out[f"dense box {box} n {n_}"] = ok
# Newton from x alone with a fine FD step: does it stay?
P = x[None].copy()
for it in range(40):
    F = lm.beta(P) - beta[None]
    Jx = lm.jacobian(P, step=1e-9)
    P = P - np.linalg.solve(Jx, F[..., None])[..., 0]
out["newton_from_x_fine_step_moved"] = float(np.hypot(*(P[0] - x)))
out["final_resid"] = float(np.hypot(*(lm.beta(P)[0] - beta)))
print(json.dumps(out, indent=1, default=str))

# perturbed beta at the run's residual (3.7e-14") in 16 directions, the run's exact settings (box 2e-3, n 5)
res_ = []
for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
    b2 = beta + 3.709141974507642e-14 * np.array([np.sin(a), np.cos(a)])
    res_.append(R7.is_real_image(lm, b2, x)[0])
print("perturbed beta, confirmed in", sum(res_), "of", len(res_))
