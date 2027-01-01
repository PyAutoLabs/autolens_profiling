import sys
from dcommon import *
from autoarray.inversion.mappers import abstract as ma

orig = ma.Mapper.pixel_signals_from
ll, phys, names, _ = dbuild("DelaunayNN", True)
q = json.load(open(sys.argv[1]))
q = max(q["runs"], key=lambda r: r["lp"]) if "runs" in q else q
u = jax.nn.sigmoid(jnp.asarray(q["z"]))
print(names, np.round(np.asarray(phys(u)), 3))
fit = dbuild.a.fit_from(dbuild.m.instance_from_vector(vector=phys(u), xp=jnp))
lo = fit.inversion.linear_obj_list[0]
s = np.asarray(orig(lo, signal_scale=1.0, xp=jnp, smooth_counts=True))
f = FIXED_SIGNAL["s"]
print(
    "mesh points with no ray:",
    (s[:-30] == 0).sum(),
    "of them with a fixed signal >0.1:",
    ((s[:-30] == 0) & (f[:-30] > 0.1)).sum(),
    "correlation %.3f" % np.corrcoef(s, f)[0, 1],
    "quantiles rays",
    np.quantile(s, [0.1, 0.5, 0.9]).round(3),
    "fixed",
    np.quantile(f, [0.1, 0.5, 0.9]).round(3),
    "ll",
    float(fit.figure_of_merit),
)
