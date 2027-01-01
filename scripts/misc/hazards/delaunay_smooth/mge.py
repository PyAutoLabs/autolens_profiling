"""Simulated lenses 1-3: an MGE source with the isothermal + shear mass, by L-BFGS from 12 random starts, the mass starts being those of dopt.py. As source_lp[1] of the pipelines, but there is no lens light.
LENS=1 python mge.py -> mge<L>.npz: the mass and the lensed source. For the COSMOS-Web ring real1.py did this, with the lens light."""

import time
from common import *
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
d, clean = dataset()
d = d.apply_over_sampling(over_sample_size_lp=4)
src = al.model_util.mge_model_from(
    mask_radius=2.2 / 3,
    total_gaussians=20,
    sigma_min=PIX / 10,
    ell_comps_prior_is_uniform=True,
    ell_comps_uniform_width=0.5,
)
c0, c1 = af.UniformPrior(-0.5, 0.5), af.UniformPrior(-0.5, 0.5)
for q in src.profile_list:
    q.centre.centre_0 = c0
    q.centre.centre_1 = c1
k = model(True).galaxies.lens
m = af.Collection(
    galaxies=af.Collection(lens=k, source=af.Model(al.Galaxy, redshift=1.0, bulge=src))
)
a = al.AnalysisImaging(dataset=d, use_jax=True)
names = [p[-1] for p in m.paths]
lo, hi = (
    np.array([float(x) for x in m.vector_from_unit_vector([q] * m.prior_count)]) for q in (0.0, 1.0)
)
M = ["einstein_radius", "ell_comps_0", "ell_comps_1", "gamma_1", "gamma_2"]
pr = [
    k.mass.einstein_radius,
    k.mass.ell_comps.ell_comps_0,
    k.mass.ell_comps.ell_comps_1,
    k.shear.gamma_1,
    k.shear.gamma_2,
]
ids = [p.id for p in m.priors_ordered_by_id]
J = [ids.index(p.id) for p in pr]
ph = lambda z: lo + (hi - lo) * jax.nn.sigmoid(z)
g = jax.jit(
    jax.value_and_grad(
        lambda z: (
            -a.log_likelihood_function(m.instance_from_vector(vector=ph(z), xp=jnp))
            + 1e-3 * jnp.sum(z**2)
        )
    )
)


def f(z):
    v, w = g(jnp.asarray(z))
    v, w = float(v), np.asarray(w)
    return (v, w) if np.isfinite(v) and np.isfinite(w).all() else (1e10, np.zeros(len(z)))


U = np.random.default_rng(7).uniform(0.15, 0.85, (12, 8))[:, 3:]
rng = np.random.default_rng(1)
R = []
for i in range(12):
    z = rng.normal(size=m.prior_count) * 0.5
    z[J] = np.log(U[i] / (1 - U[i]))
    t = time.time()
    r = minimize(f, z, jac=True, method="L-BFGS-B", options=dict(maxfun=250))
    R.append(r)
    print(
        "MGE lens %d start %d lp %.1f calls %d %.0f s" % (LENS, i, -r.fun, r.nfev, time.time() - t),
        np.round((lo + (hi - lo) / (1 + np.exp(-r.x)))[J], 4),
        flush=True,
    )
b = min(R, key=lambda r: r.fun)
v = np.asarray(ph(jnp.asarray(b.x)))
fit = a.fit_from(m.instance_from_vector(vector=jnp.asarray(v), xp=jnp))
im = np.asarray(fit.model_images_of_planes_list[-1].array)
print(
    "MGE best lens %d chi2 %.0f of %d" % (LENS, float(fit.chi_squared), len(im)),
    "truth",
    TRUTH,
    SHEAR,
    flush=True,
)
np.savez(
    f"mge{LENS}.npz",
    mass=v[J],
    source=im,
    lp=[-r.fun for r in R],
    mass_all=np.array([np.asarray(ph(jnp.asarray(r.x)))[J] for r in R]),
)
