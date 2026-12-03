"""review2 reproducer F-noise: kernel error above the solver's kernel-noise allowance NOISE_FACTOR*eps*CA(q)."""

import sys, math
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import jax, jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import nfw_elliptical as NE, nfw_elliptical_bounds as NB, nfw_elliptical_jac as NJ, r2_ref as R

q, x, y = 0.9999881393087033, -0.35204419549545285, -0.929538245554703
T = dict(np.load(NB.TABLE_FILE))
qn = T["nfwe_q"]
B = NB.NfweBounds(T)
p = {
    "c": jnp.zeros((1, 2)),
    "q": jnp.array([q]),
    "phi": jnp.array([0.0]),
    "ks": jnp.array([1.0]),
    "rs": jnp.array([1.0]),
}
allow = float(B.noise(p)[0])
for dps in (40, 80):
    ax, ay = R.closed_alpha(x, y, q, dps=dps)
    kx = R.keeton_alpha(x, y, q, dps=dps // 2 + 5)
    print(
        f"ref dps {dps}: closed ({float(ax)!r}, {float(ay)!r}) keeton ({float(kx[0])!r}, {float(kx[1])!r})"
    )
for nm, xp in (("np", np), ("jnp", jnp)):
    kx_, ky_ = NE.nfw_frame(xp.asarray(x), xp.asarray(y), xp.asarray(q), xp=xp)
    err = math.hypot(float(kx_) - float(ax), float(ky_) - float(ay))
    print(
        f"kernel[{nm}] ({float(kx_)!r}, {float(ky_)!r}) |err| {err:.3e}  allowance NfweBounds.noise {allow:.3e}  ratio {err / allow:.3f}"
    )
# through the solver's deflection (nfw_defl_j, physical units, phi = 0, c = 0, ks = rs = 1): same values
X = jnp.array([[y, x]])
d = NJ.nfw_defl_j(p["c"], p["q"], p["phi"], p["ks"], p["rs"], X)[0, 0]
err = math.hypot(float(d[1]) - float(ax), float(d[0]) - float(ay))
print(f"nfw_defl_j (y,x) {np.asarray(d)} |err| {err:.3e} ratio {err / allow:.3f}")
# under jax.jit (as in the solver; XLA may fuse / contract differently from eager evaluation)
kj = jax.jit(lambda a, b, qq: NE.nfw_frame(a, b, qq))
for shape in (1, 7, 4000):
    xs = jnp.full((shape,), x)
    ys = jnp.full((shape,), y)
    qs = jnp.full((shape,), q)
    kx_, ky_ = kj(xs, ys, qs)
    err = math.hypot(float(kx_[0]) - float(ax), float(ky_[0]) - float(ay))
    print(f"jit kernel, batch {shape}: |err| {err:.3e} ratio {err / allow:.3f}")
fj = jax.jit(lambda X: NJ.nfw_defl_j(p["c"], p["q"], p["phi"], p["ks"], p["rs"], X))
for shape in (1, 64):
    d = fj(jnp.tile(X, (shape, 1)))[0, 0]
    err = math.hypot(float(d[1]) - float(ax), float(d[0]) - float(ay))
    print(f"jit nfw_defl_j batch {shape}: |err| {err:.3e} ratio {err / allow:.3f}")
