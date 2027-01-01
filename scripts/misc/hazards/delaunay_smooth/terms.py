"""Which term of the evidence is rough: the parts of the log evidence along line 0 of scan2.py. python terms.py <mesh or RTU> <model> [points]"""

import sys
import time
from dcommon import *

mesh, k = sys.argv[1], int(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 101
ll, phys, names, _ = dbuild(mesh, True)
o = build if mesh == "RTU" else dbuild


@jax.jit
def f(u):
    F = o.a.fit_from(o.m.instance_from_vector(vector=phys(u), xp=jnp))
    i = F.inversion
    return jnp.stack(
        [
            F.figure_of_merit,
            -0.5 * F.chi_squared,
            -0.5 * i.regularization_term,
            -0.5 * i.log_det_curvature_reg_matrix_term,
            0.5 * i.log_det_regularization_matrix_term,
        ]
    )


u0 = np.array(json.load(open("models.json"))[k])
D = np.random.default_rng(5).normal(size=(3, 8))
D[:, :3] = 0
D = D / np.linalg.norm(D, axis=1)[:, None]
T = np.linspace(-0.01, 0.01, N)
Y = np.array([np.asarray(f(jnp.asarray(u0 + t * D[0]))) for t in T])
x = T / 0.01
r = Y - np.stack([np.polyval(np.polyfit(x, y, 4), x) for y in Y.T], axis=1)
a = np.abs(np.diff(Y, n=2, axis=0)).max(0)
lab = ["total", "chi2", "regularization", "log det F+H", "log det H"]
arm = mesh + ("" if mesh == "RTU" else LABEL) + SUFFIX
json.dump(dict(arm=arm, model=k, T=T.tolist(), Y=Y.tolist()), open(f"terms_{arm}_{k}.json", "w"))
print(
    "TERMS",
    arm,
    k,
    "check %.1e" % np.ptp(Y[:, 0] - Y[:, 1:].sum(1)),
    " ripple:",
    " ".join("%s %.3f" % z for z in zip(lab, r.std(0))),
    "| range:",
    np.round(np.ptp(Y, axis=0), 1),
    flush=True,
)
