"""Which entries of the regularization matrix change across a leftover jump, and through what. python spotreg2.py <model> <line> <t>"""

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
    lo = fit.inversion.linear_obj_list[0]
    it = lo.interpolator
    reg = lo.regularization
    m, z, w = [np.asarray(q) for q in it._mappings_sizes_weights_split]
    return (
        np.asarray(fit.inversion.regularization_matrix),
        np.asarray(reg.regularization_weights_from(linear_obj=lo, xp=jnp)),
        m,
        z,
        w,
        np.asarray(it.mesh_grid.array),
        np.asarray(lo.pixel_signals_from(signal_scale=reg.signal_scale, xp=jnp)),
    )


for h in (2e-9, 1e-7):
    a, b = get(t - h), get(t + h)
    dR = np.abs(a[0] - b[0])
    i, j = np.unravel_index(dR.argmax(), dR.shape)
    print(
        "h %g" % h,
        "R shape",
        a[0].shape,
        "biggest change at",
        i,
        j,
        "from %.6g to %.6g" % (a[0][i, j], b[0][i, j]),
        "max",
        np.abs(a[0]).max(),
        np.abs(b[0]).max(),
        "entries changed by >1e-3 relative",
        (dR > 1e-3 * np.maximum(np.abs(a[0]), 1e-9)).sum(),
    )
    dw = np.abs(a[1] - b[1])
    q = np.argsort(-dw)[:4]
    print(
        "  reg weights change",
        [
            (
                int(p),
                float(a[1][p]),
                float(b[1][p]),
                float(a[6][p]),
                float(b[6][p]),
                a[5][p].round(4).tolist(),
            )
            for p in q
        ],
    )
    print(
        "  sizes changed",
        int((a[3] != b[3]).sum()),
        [(int(r), int(a[3][r]), int(b[3][r])) for r in np.nonzero(a[3] != b[3])[0][:6]],
        "max size",
        a[3].max(),
        b[3].max(),
        "rows >12:",
        (a[3] > 12).sum(),
        (b[3] > 12).sum(),
    )
    for p in {int(i), int(j)}:
        for r in range(4 * p, 4 * p + 4):
            print(
                "   row",
                r,
                [(int(x), round(float(y), 5)) for x, y in zip(a[2][r][: a[3][r]], a[4][r])],
                "|",
                [(int(x), round(float(y), 5)) for x, y in zip(b[2][r][: b[3][r]], b[4][r])],
            )
