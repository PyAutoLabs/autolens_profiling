from dcommon import *

ll, phys, names, _ = dbuild("DelaunayNN", True)
z = jnp.asarray(
    json.load(open("chain_DelaunayNN_smooth+voronoi+edge+regmatern+scale0.1_snr_0.json"))["runs"][
        -1
    ]["z"]
)
u = jax.nn.sigmoid(z)
a = dbuild.a


def parts(u):
    f = a.fit_from(instance=dbuild.m.instance_from_vector(vector=phys(u), xp=jnp))
    m = f.inversion.linear_obj_list[0]
    P = jnp.asarray(m.interpolator.mesh_grid_xy)
    return (
        m.mapping_matrix,
        P,
        slopes_from(P),
        m.pix_indexes_for_sub_slim_index,
        m.pix_weights_for_sub_slim_index,
        m.interpolator.data_grid.over_sampled.array,
        scale_from(jnp.sum((P[None] - P[:, None]) ** 2, -1), VARIANT.get("wide", 6.0)),
    )


M, P, G, I, w, X, A = [np.asarray(x) for x in jax.jit(parts)(u)]
L = abs(M).sum(1)
print(
    "ROW abs sum quantiles",
    np.round(np.quantile(L, [0.1, 0.5, 0.75, 0.9, 0.99, 1]), 2),
    "rows above 3",
    (L > 3).sum(),
    "of",
    len(L),
)
s = np.sqrt(A) * abs(G).sum(2).max(0)
print(
    "POINT slope x spacing: inner",
    np.round(np.quantile(s[:-30], [0.5, 0.9, 0.99, 1]), 2),
    "edge",
    np.round(np.quantile(s[-30:], [0.5, 0.9, 1]), 2),
)
print(
    "PTS spacing inner",
    np.round(np.quantile(np.sqrt(A[:-30]), [0, 0.1, 0.5, 0.9, 1]), 4),
    "edge",
    np.round(np.quantile(np.sqrt(A[-30:]), [0, 0.5, 1]), 4),
    "extent inner",
    np.round(np.ptp(P[:-30], 0), 2),
    "all",
    np.round(np.ptp(P, 0), 2),
)
i = np.where(I < 0, 0, I)
r = np.sqrt(((X[:, None] - P[i]) ** 2).sum(-1))
ok = (I >= 0) & (w > 0.05)
q = (r / np.sqrt(A[i]))[ok]
print(
    "RAYS distance to their mesh points / spacing",
    np.round(np.quantile(q, [0.5, 0.9, 0.99, 1]), 2),
    "inner points only",
    np.round(np.quantile((r / np.sqrt(A[i]))[ok & (i < len(P) - 30)], [0.5, 0.9, 0.99, 1]), 2),
)
R = np.hypot(*(X - X.mean(0)).T)
R = R.reshape(-1, 4).mean(1) if len(R) == 4 * len(L) else R[: len(L)]
b = L > 3
print(
    "BAD rows radius",
    np.round(np.quantile(R[b], [0, 0.5, 1]), 2) if b.any() else "",
    "all rows",
    np.round(np.quantile(R, [0, 0.5, 0.9, 1]), 2),
)
