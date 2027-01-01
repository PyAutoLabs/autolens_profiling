import sys

result, line = sys.argv[1], int(sys.argv[2])
from dcommon import *

ll, phys, names, _ = dbuild("DelaunayNN", True)
f = jax.jit(ll)
rs = [r for r in json.load(open(result))["runs"] if r["z"]]
rs.sort(key=lambda r: -r["lp"])
b = rs[0]
u0 = 1 / (1 + np.exp(-np.array(b["z"])))
D = np.random.default_rng(5).normal(size=(3, len(u0)))
D[:, :3] = 0
v = (D / np.linalg.norm(D, axis=1)[:, None])[line]
F = lambda t: float(f(jnp.asarray(u0 + t * v)))
T = np.linspace(-0.01, 0.01, 301)
Y = np.array([F(t) for t in T])
d = np.diff(Y)
e = np.abs(d - np.median(np.lib.stride_tricks.sliding_window_view(np.pad(d, 3, "edge"), 7), axis=1))
out = []
for i in np.argsort(-e)[:5]:
    lo, hi, yl, yh = T[i], T[i + 1], Y[i], Y[i + 1]
    while hi - lo > 1e-10:
        m = (lo + hi) / 2
        ym = F(m)
        if abs(ym - yl) > abs(yh - ym):
            hi, yh = m, ym
        else:
            lo, yl = m, ym
    out.append(dict(t=lo, jump=yh - yl))
json.dump(
    dict(T=T.tolist(), Y=Y.tolist(), jumps=out), open(f"scan_DelaunayNN{LABEL}_{line}.json", "w")
)
print(
    "DelaunayNN" + LABEL,
    "line",
    line,
    "lp0 %.2f" % b["lp"],
    "max %.2f range %.2f" % (Y.max(), np.ptp(Y)),
    "jumps",
    ["%.1e" % o["jump"] for o in out],
    "largest step left over %.3f" % e.max(),
    flush=True,
)
