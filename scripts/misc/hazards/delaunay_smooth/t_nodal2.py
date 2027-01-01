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
    i = f.inversion
    m = i.linear_obj_list[0]
    M = m.mapping_matrix
    one = jnp.sum(M, 1)
    return (
        f.log_evidence,
        f.chi_squared,
        i.regularization_term,
        i.log_det_curvature_reg_matrix_term - i.log_det_regularization_matrix_term,
        i.reconstruction,
        jnp.min(M),
        jnp.max(M),
        jnp.min(one),
        jnp.max(one),
        jnp.abs(M).sum(1).max(),
    )


o = [np.asarray(x) for x in jax.jit(parts)(u)]
s = o[4]
print(
    "PARTS",
    VARIANT,
    "DENSE" if os.environ.get("DENSE") else "",
    *["%.3f" % float(x) for x in o[:4]],
    "source max %.3f zeros %d" % (s.max(), (s <= 1e-9).sum()),
    "matrix min max row sums",
    *["%.3f" % float(x) for x in o[5:]],
    flush=True,
)
