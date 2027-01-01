"""Median size of the split crosses for each `split_areas`, at the stored best models and the 12 starts of dopt.py."""

from dcommon import *
from autoarray.inversion.mesh.interpolator import sibson, delaunay as dl
import scipy.spatial

ll, phys, names, _ = dbuild("DelaunayNN", True)
import autoarray.inversion.regularization.regularization_util as ru

got = {}
orig = sibson.split_points_from


def spy(points, area_weights, xp=np):
    got["points"] = points
    return orig(points=points, area_weights=area_weights, xp=xp)


sibson.split_points_from = spy


def mesh(u):
    def g(u):
        ll(u)
        return got["points"]

    return np.asarray(jax.jit(g)(jnp.asarray(u)))


def best(*p):
    r = max((r for q in p for r in json.load(open("results/" + q))["runs"]), key=lambda r: r["lp"])
    return 1 / (1 + np.exp(-np.array(r["z"])))


U = [
    best("opt_DelaunayNN_smooth.json"),
    best("opt_NN_voronoi+edge_0.json", "opt_NN_voronoi+edge_1.json"),
    best("opt_NN_power4+edge_0.json", "opt_NN_power4+edge_1.json"),
] + list(np.random.default_rng(7).uniform(0.15, 0.85, (12, 8)))
g = jax.jit(lambda u: (ll(u), got["points"])[1])
rows = []
for u in U:
    P = np.asarray(g(jnp.asarray(u)))
    t = scipy.spatial.Delaunay(P)
    s, n, _ = (
        dl.scipy_delaunay_tri_only(P)[:3]
        if len(dl.scipy_delaunay_tri_only(P)) >= 3
        else (None,) * 3
    )
    a = {
        "triangles": dl.barycentric_dual_area_from(P, t.simplices, xp=np),
        "voronoi": sibson.voronoi_areas_from(P, s, n),
        "distance": sibson.distance_areas_from(P),
    }
    rows.append([np.median(np.sqrt(a[k][:400])) for k in a])
    r = rows[-1]
    print("%.5f %.5f %.5f  v/t %.3f d/t %.3f" % (*r, r[1] / r[0], r[2] / r[0]))
r = np.array(rows)
q = r[:, 1:] / r[:, :1]
print("mean ratio over best models", q[:3].mean(0), "over starts", q[3:].mean(0), q[3:].std(0))
