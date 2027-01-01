"""What changes in the mapping matrix across a leftover jump. python spot.py <model> <line> <t>"""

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
    m = fit.inversion.linear_obj_list[0]
    it = m.interpolator
    return (
        np.asarray(m.mapping_matrix),
        np.asarray(it.mappings),
        np.asarray(it.sizes),
        np.asarray(it.weights),
        np.asarray(it.mesh_grid.array if hasattr(it.mesh_grid, "array") else it.mesh_grid),
        np.asarray(it.data_grid.over_sampled.array),
    )


a, b = get(t - 2e-9), get(t + 2e-9)
w = np.abs(a[0] - b[0])
print("entries changed >1e-5:", (w > 1e-5).sum(), "largest %.3g" % w.max())
n = a[4].shape[0]


def full(x):
    F = np.zeros((x[1].shape[0], n))
    [np.add.at(F[i], x[1][i][: x[2][i]].astype(int), x[3][i][: x[2][i]]) for i in range(len(F))]
    return F


A, B = full(a), full(b)
r = np.abs(A - B).max(1)
for i in np.argsort(-r)[:5]:
    print(
        "ray",
        i,
        "at",
        a[5][i].round(5),
        "change %.4f" % r[i],
        "sizes",
        int(a[2][i]),
        int(b[2][i]),
        "sum",
        A[i].sum().round(6),
        B[i].sum().round(6),
    )
    for F in (A, B):
        j = np.nonzero(F[i] > 1e-9)[0]
        print(
            "   ", [(int(q), round(float(F[i][q]), 4), a[4][q].round(4).tolist()) for q in j][:14]
        )
