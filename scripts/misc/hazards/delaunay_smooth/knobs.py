"""How much the best model and its source move with the settings of KNearestNeighbor + Matern. python knobs.py k=6 k=15 scale=0.2 radius=1.5 ...
Goes up by L-BFGS from the best model at the settings used so far (k 10, radius_scale 1.0, scale 0.1). Lens parameters in units of the posterior width there."""

import sys
import os
import json
import glob
from scipy.optimize import minimize
import dcommon as dc
from dcommon import *
from common import TRUTH, SHEAR, LENS, source

A0 = "KNearestNeighbor_smooth+1.0+regmatern+scale0.1" + ("" if LENS == 1 else f"_L{LENS}")
R = [
    r for p in glob.glob(f"chain_{glob.escape(A0)}_[0-9].json") for r in json.load(open(p))["runs"]
]
z0 = max(R, key=lambda r: r["lp"])["z"]
P = None
tr = al.Tracer(
    galaxies=[
        al.Galaxy(
            redshift=0.5,
            mass=al.mp.Isothermal(**TRUTH),
            shear=al.mp.ExternalShear(gamma_1=SHEAR[0], gamma_2=SHEAR[1]),
        ),
        source(),
    ]
)
t = np.asarray(tr.image_2d_from(grid=al.Grid2D.from_mask(mask=d.mask, over_sample_size=8)).array)
on = t > 0.05 * t.max()
truth = np.array([TRUTH["einstein_radius"], *TRUTH["ell_comps"], *SHEAR])
for s in sys.argv[1:]:
    o = dict(k=10, radius=1.0, scale=0.1)
    o.update({a.split("=")[0]: float(a.split("=")[1]) for a in s.split(",")})
    dc.OPTIONS.clear()
    dc.OPTIONS.update(radius_scale=o["radius"], k_neighbors=int(o["k"]))
    VARIANT.clear()
    VARIANT.update(reg="matern", scale=o["scale"])
    ll, phys, names, _ = dbuild("KNearestNeighbor", True)
    g = jax.jit(
        jax.value_and_grad(
            lambda z: (
                ll(jax.nn.sigmoid(z)) + jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))
            )
        )
    )

    def f(z):
        v, w = g(jnp.asarray(z))
        return -float(v), -np.asarray(w)

    m = minimize(f, np.array(z0), jac=True, method="L-BFGS-B", options=dict(maxfun=120))
    par = lambda z: np.asarray(phys(jax.nn.sigmoid(jnp.asarray(z))))[3:]
    sd = np.std([par(r["z"]) for r in R if not r["warm"]], axis=0)
    p = par(m.x)
    fit = dbuild.a.fit_from(
        dbuild.m.instance_from_vector(vector=phys(jax.nn.sigmoid(jnp.asarray(m.x))), xp=jnp)
    )
    i = fit.inversion
    im = np.asarray(i.linear_obj_list[0].mapping_matrix) @ np.asarray(i.reconstruction)
    q = dict(
        lens=LENS,
        setting=s,
        lp=-float(m.fun),
        z=m.x.tolist(),
        chi2=float(fit.chi_squared),
        rms=float(np.sqrt(np.mean((im - t)[on] ** 2) / np.mean(t[on] ** 2))),
        par=p.tolist(),
        off=((p - truth) / sd).tolist(),
        move=((p - par(z0)) / sd).tolist(),
        calls=m.nfev,
    )
    open("knobs.jsonl", "a").write(json.dumps(q) + "\n")
    print(
        "KNOB L%d %-12s lp %.1f chi2 %.0f source error %.4f  off truth"
        % (LENS, s, q["lp"], q["chi2"], q["rms"]),
        np.round(q["off"], 1),
        "moved",
        np.round(q["move"], 1),
        q["calls"],
        flush=True,
    )
