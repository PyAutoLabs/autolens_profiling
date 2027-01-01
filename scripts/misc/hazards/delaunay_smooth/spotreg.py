"""Which split-cross points change across a leftover jump. python spotreg.py <model> <line> <t>"""

import sys
from dcommon import *

k, line, t = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
ll, phys, names, _ = dbuild("DelaunayNN", True)
u0 = np.array(json.load(open("models.json"))[k])
D = np.random.default_rng(5).normal(size=(3, len(u0)))
D[:, :3] = 0
D = D / np.linalg.norm(D, axis=1)[:, None]


def get(s):
    fit = dbuild.a.fit_from(
        dbuild.m.instance_from_vector(vector=phys(jnp.asarray(u0 + s * D[line])), xp=jnp)
    )
    it = fit.inversion.linear_obj_list[0].interpolator
    m, z, w = [np.asarray(q) for q in it._mappings_sizes_weights_split]
    g = it.mesh_grid
    g = np.asarray(g.array if hasattr(g, "array") else g)
    n = len(g)
    F = np.zeros((len(m), n))
    [np.add.at(F[i], m[i][: z[i]].astype(int), w[i][: z[i]]) for i in range(len(m))]
    try:
        sp = np.asarray(it.delaunay.split_points)
    except Exception:
        sp = np.asarray(it.split_points)
    return F, sp, g, np.asarray(fit.inversion.regularization_matrix)


A, sa, g, Ra = get(t - 2e-9)
B, sb, _, Rb = get(t + 2e-9)
r = np.abs(A - B).max(1)
print(
    "split points moved",
    np.abs(sa - sb).max(),
    "rows changed >1e-5:",
    (r > 1e-5).sum(),
    "reg matrix change %.3g of %.3g" % (np.abs(Ra - Rb).max(), np.abs(Ra).max()),
)
d = np.linalg.norm(g[:, None] - g[None], axis=-1) + 9 * np.eye(len(g))
print("nearest pair %.2e" % d.min())
for i in np.argsort(-r)[:4]:
    p = i // 4
    print(
        "cross of pixel",
        p,
        "at",
        g[p].round(4),
        "arm",
        i % 4,
        "point",
        sa[i].round(5),
        "change %.4f" % r[i],
        "sum",
        A[i].sum().round(6),
        B[i].sum().round(6),
        "edge pixel",
        p >= len(g) - 30,
    )
    for F in (A, B):
        j = np.nonzero(np.abs(F[i]) > 1e-9)[0]
        print("   ", [(int(q), round(float(F[i][q]), 4), g[q].round(4).tolist()) for q in j][:12])
