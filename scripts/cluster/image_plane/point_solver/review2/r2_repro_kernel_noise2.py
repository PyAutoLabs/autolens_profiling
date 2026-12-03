"""review2 reproducer F1 (second point): kernel error 1.20 x the solver's kernel-noise allowance under jit(vmap(nfw_defl_j))."""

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

B = NB.NfweBounds()
one = lambda a, b, qq: NJ.nfw_defl_j(
    jnp.zeros((1, 2)), qq[None], jnp.zeros(1), jnp.ones(1), jnp.ones(1), jnp.stack([b, a])[None]
)[0, 0]
v = jax.jit(jax.vmap(one))
for q, x, y in (
    (0.9994727110227634, 0.9927492324498864, 0.06643024089507708),
    (0.9999881393087033, -0.35204419549545285, -0.929538245554703),
):
    p = {
        "c": jnp.zeros((1, 2)),
        "q": jnp.array([q]),
        "phi": jnp.zeros(1),
        "ks": jnp.ones(1),
        "rs": jnp.ones(1),
    }
    allow = float(B.noise(p)[0])
    ax, ay = R.closed_alpha(x, y, q, dps=60)
    kx = R.keeton_alpha(x, y, q, dps=40)
    d = np.asarray(v(jnp.array([x]), jnp.array([y]), jnp.array([q])))[0]
    e_np = NE.nfw_frame(np.float64(x), np.float64(y), np.float64(q), xp=np)
    err_j = math.hypot(d[1] - float(ax), d[0] - float(ay))
    err_n = math.hypot(float(e_np[0]) - float(ax), float(e_np[1]) - float(ay))
    print(f"q {q!r} (x', y') ({x!r}, {y!r}) xi {math.hypot(x, y / q):.6f}")
    print(
        f"  exact (closed form 60 digits) ({float(ax)!r}, {float(ay)!r}); Keeton 40 digits differs by {float(abs(ax - kx[0]) + abs(ay - kx[1])):.1e}"
    )
    print(
        f"  eager np kernel |err| {err_n:.3e} ({err_n / allow:.3f} of allowance); jit(vmap(nfw_defl_j)) |err| {err_j:.3e} ({err_j / allow:.3f}); allowance NfweBounds.noise = {allow:.3e}"
    )
