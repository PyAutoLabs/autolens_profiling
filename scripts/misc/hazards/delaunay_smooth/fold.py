"""How far a model moves before a held triangle folds over, in units of the posterior width along the line."""

from dcommon import *
import scipy.spatial
import glob

ll, phys, names, _ = dbuild("DelaunayNN", True)
got = {}
o = sibson.split_points_from


def spy(points, area_weights, xp=np):
    got["p"] = points
    return o(points=points, area_weights=area_weights, xp=xp)


sibson.split_points_from = spy
g = jax.jit(lambda u: (ll(u), got["p"])[1])
K = len(names)
h = json.load(open("results/" + "hmc_DelaunayNN_smooth.json"))
print("curvature eigenvalues", np.round(h["eig"], 1))
A = lambda P, s: (
    (P[s[:, 1], 0] - P[s[:, 0], 0]) * (P[s[:, 2], 1] - P[s[:, 0], 1])
    - (P[s[:, 1], 1] - P[s[:, 0], 1]) * (P[s[:, 2], 0] - P[s[:, 0], 0])
)
# posterior width of each lens parameter: spread of the last points of the starts within 5 of the best is too few, so use known scale 1e-3 to 1e-2 of the cube
for k, u0 in enumerate(json.load(open("models.json"))):
    u0 = np.array(u0)
    P0 = np.asarray(g(jnp.asarray(u0)))
    s = scipy.spatial.Delaunay(P0).simplices
    a0 = A(P0, s)
    for step in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
        n = []
        e = []
        for r in range(8):
            v = np.random.default_rng(r).normal(size=K)
            v[:3] = 0
            v /= np.linalg.norm(v)
            P = np.asarray(g(jnp.asarray(u0 + step * v)))
            n.append(int((A(P, s) * a0 < 0).sum()))
            E = lambda s: {
                tuple(sorted(x)) for t in s for x in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))
            }
            e.append(len(E(s) - E(scipy.spatial.Delaunay(P).simplices)))
        print(
            "model",
            k,
            "step %.0e of the cube" % step,
            "triangles folded, median %g of %d" % (np.median(n), len(s)),
            "directions with a fold %d of 8" % sum(x > 0 for x in n),
            "edges swapped by Delaunay, median %g" % np.median(e),
        )
