"""The source at the best model of an arm against the true one: python quality.py <mesh or RTU>. The reconstruction is put in the image plane
before the PSF, where every mesh is compared at the same pixels. Truth: the simulated source without PSF and noise."""

from dcommon import *
from common import TRUTH, SHEAR, LENS, source
import glob
import sys

mesh = sys.argv[1]
ll, phys, names, _ = dbuild(mesh, True)
arm = mesh + "_smooth" + ("" if mesh == "RTU" else LABEL)
L = SUFFIX
Z = []
for p in glob.glob(f"chain_{glob.escape(arm + L)}_[01].json"):
    Z += [(r["lp"], r["z"]) for r in json.load(open(p))["runs"]]
if LENS == 1 and not SUFFIX:
    for p in glob.glob(f"opt_{glob.escape(arm)}_[0-9]*.json") + glob.glob(
        f"opt_{glob.escape(arm)}.json"
    ):
        Z += [(r["lp"], r["z"]) for r in json.load(open(p))["runs"] if r["z"]]
if not Z:  # no run of this arm on this lens: go up from the model of the list, as chain.py does
    from scipy.optimize import minimize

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

    u = np.array(json.load(open("models.json" if LENS == 1 else f"models_L{LENS}.json"))[1])
    m = minimize(f, np.log(u / (1 - u)), jac=True, method="L-BFGS-B", options=dict(maxfun=150))
    Z = [(-float(m.fun), m.x.tolist())]
    print("UP", arm + L, Z[0][0], m.nfev, m.message, flush=True)
lp, z = max(Z)
u = 1 / (1 + np.exp(-np.array(z)))
o = build if mesh == "RTU" else dbuild
fit = o.a.fit_from(o.m.instance_from_vector(vector=phys(jnp.asarray(u)), xp=jnp))
inv = fit.inversion
M = np.asarray(inv.linear_obj_list[0].mapping_matrix)
s = np.asarray(inv.reconstruction)
im = M @ s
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
R = dict(
    arm=arm + L,
    lens=LENS,
    lp=lp,
    z=z,
    chi2=float(fit.chi_squared),
    pixels=len(t),
    rms=float(np.sqrt(np.mean((im - t)[on] ** 2) / np.mean(t[on] ** 2))),
    rms_all=float(np.sqrt(np.mean((im - t) ** 2) / np.mean(t[on] ** 2))),
    flux=float(im.sum() / t.sum()),
    peak=float(im.max() / t.max()),
    par=[float(x) for x in phys(jnp.asarray(u))],
    names=names,
)
json.dump(R, open(f"quality_{arm}{L}.json", "w"))
print(
    "QUALITY",
    arm + L,
    "lp %.1f chi2 %.0f of %d  rms error %.4f (all %.4f)  flux %.3f  peak %.3f"
    % (lp, R["chi2"], len(t), R["rms"], R["rms_all"], R["flux"], R["peak"]),
    np.round(R["par"][3:], 4),
    flush=True,
)
