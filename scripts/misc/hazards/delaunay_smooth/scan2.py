"""Jumps of the log likelihood along six lines, three through each of two models. python scan2.py <tag> <mesh> <model index 0|1> <line 0-2>...
A jump shows as a step in one interval of 301 which the cubic through its neighbours does not have. Each step above
7e-5 is halved until 2e-5 is left (a kink) or 1e-10 of the unit cube is reached (a jump)."""

import sys
import time
from dcommon import *

tag, mesh, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
LN = [int(x) for x in sys.argv[4:]] or [0, 1, 2]
ll, phys, names, _ = dbuild(mesh, True)
f = jax.jit(ll)
MODELS = json.load(open(os.environ.get("MODELS", "models.json")))
u0 = np.array(MODELS[k])
D = np.random.default_rng(5).normal(size=(3, len(u0)))
D[:, :3] = 0
D = D / np.linalg.norm(D, axis=1)[:, None]
out = []
NT = int(os.environ.get("NTEST", "60"))
for line in LN:
    t0 = time.time()
    F = lambda t: float(f(jnp.asarray(u0 + t * D[line])))
    T = np.linspace(-0.01, 0.01, 301)
    Y = np.array([F(t) for t in T])
    n = len(T) - 1
    d = np.diff(Y)
    r = np.zeros(n)
    r[1:-1] = d[1:-1] - (d[2:] + d[:-2]) / 2
    r[2:-2] = d[2:-2] - (4 * (d[1:-3] + d[3:-1]) - (d[:-4] + d[4:])) / 6
    a = np.abs(r)
    cand = [i for i in np.argsort(-a) if a[i] > 3e-5 and a[i] >= a[max(0, i - 1) : i + 2].max()]
    J = []
    test = [i for i in cand if a[i] > 7e-5]
    for i in test[:NT]:
        lo, hi, yl, yh = T[i], T[i + 1], Y[i], Y[i + 1]
        near = np.r_[d[max(0, i - 3) : i], d[i + 1 : i + 4]]
        s = np.median(near) / (T[1] - T[0])
        while hi - lo > 1e-10:
            m = (lo + hi) / 2
            ym = F(m)
            el, eh = ym - yl - s * (m - lo), yh - ym - s * (hi - m)
            if abs(el) > abs(eh):
                hi, yh = m, ym
            else:
                lo, yl = m, ym
            if abs(yh - yl - s * (hi - lo)) < 2e-5:
                break
        J.append(dict(t=lo, jump=yh - yl - s * (hi - lo), step=float(r[i])))
    big = max([abs(j["jump"]) for j in J], default=0.0)
    out.append(
        dict(
            model=k,
            line=line,
            lp0=F(0.0),
            T=T.tolist(),
            Y=Y.tolist(),
            jumps=J,
            candidates=len(cand),
            untested=float(max([a[i] for i in test[NT:]], default=0.0)),
            largest=big,
            nan=int((~np.isfinite(Y)).sum()),
        )
    )
    print(
        tag,
        "model",
        k,
        "line",
        line,
        "ll0 %.2f range %.2f" % (out[-1]["lp0"], np.ptp(Y)),
        "candidates",
        len(cand),
        "largest jump %.1e" % big,
        "n>1e-4",
        sum(abs(j["jump"]) > 1e-4 for j in J),
        "steps",
        ["%.0e>%.0e" % (abs(j["step"]), abs(j["jump"])) for j in J[:6]],
        "nan",
        out[-1]["nan"],
        "%.0fs" % (time.time() - t0),
        flush=True,
    )
    json.dump(out, open(f"scan2_{tag}_{k}_{''.join(map(str, LN))}.json", "w"))
