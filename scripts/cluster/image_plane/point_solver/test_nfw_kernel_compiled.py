"""Kernel error of the elliptical NFW ON THE COMPILED PATH, with a position angle, against the solver's allowance.

2026-12-02, after review 2 finding F1 (results/review2_summary.md): the first measurement (test_nfw_elliptical.py) ran
the kernel op by op; under jax.jit the error is up to 3 x larger near the branch switch. This test measures
jit(vmap(nfw_defl_j)) and jit(nfw_defl_j) on a batch, with phi != 0, against a 50-digit closed form
(review2/r2_ref.closed_alpha, checked there against independent Keeton integrals to 1e-32).

The reference is evaluated at the frame coordinates of the fp64 sky point rotated in 50 digits, so the measured error
holds the kernel error, the output rotation and the input-rotation rounding. It is compared with
  noise (NOISE_FACTOR eps CA kappa_s r_s)  +  noise_input(d = r, xabs = |x|).
Prints the largest error / allowance per region and per compile form, and error / (eps CA) so the factor can be read.

usage: python test_nfw_kernel_compiled.py <seed> <n per region>
"""

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)
import sys, math, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "review2"))
import mpmath as mp
import jax, jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import nfw_elliptical_bounds as NB, nfw_elliptical_jac as NJ, r2_ref as R

seed, n = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
B = NB.NfweBounds()

_one = lambda X, q, phi: NJ.nfw_defl_j(
    jnp.zeros((1, 2)), q[None], phi[None], jnp.ones(1), jnp.ones(1), X[None]
)[0, 0]
F_VMAP = jax.jit(jax.vmap(_one))
F_BATCH = jax.jit(
    lambda X, q, phi: NJ.nfw_defl_j(
        jnp.zeros((1, 2)), q[None], phi[None], jnp.ones(1), jnp.ones(1), X
    )[0]
)

REGIONS = {  # (xi lo, xi hi, log-uniform?, q mode)
    "switch_q_near1": (0.97, 0.995, False, "near1"),
    "switch_q_any": (0.97, 0.995, False, "any"),
    "xi_0.9_1.1": (0.9, 1.1, False, "both"),
    "inner": (1e-10, 0.9, True, "both"),
    "outer": (1.1, 1e3, True, "both"),
}
out = {}
for name, (lo, hi, logu, qmode) in REGIONS.items():
    if qmode == "near1":
        q = 1 - 10 ** rng.uniform(-16, -2, n)
    elif qmode == "any":
        q = rng.uniform(0.2, 1.0, n)
    else:
        q = np.where(
            rng.random(n) < 0.5, 1 - 10 ** rng.uniform(-16, -2, n), rng.uniform(0.2, 1.0, n)
        )
    xi = 10 ** rng.uniform(math.log10(lo), math.log10(hi), n) if logu else rng.uniform(lo, hi, n)
    th = rng.uniform(0, 2 * np.pi, n)
    xf, yf = xi * np.cos(th), q * xi * np.sin(th)  # frame
    phi = rng.uniform(-180, 180, n)
    c, s = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
    dx, dy = c * xf - s * yf, s * xf + c * yf  # sky (fp64: this IS the input)
    X = jnp.asarray(np.stack([dy, dx], -1))
    kv = np.asarray(F_VMAP(X, jnp.asarray(q), jnp.asarray(phi)))
    kb = np.stack(
        [
            np.asarray(F_BATCH(X[i : i + 1], jnp.asarray(q[i]), jnp.asarray(phi[i])))[0]
            for i in range(min(n, 200))
        ]
    )
    worst = {"vmap": (0.0, None), "batch": (0.0, None)}
    worst_eps = 0.0
    for i in range(n):
        mp.mp.dps = 50
        ph = mp.mpf(float(phi[i])) * mp.pi / 180
        cm, sm = mp.cos(ph), mp.sin(ph)
        xr = cm * mp.mpf(float(dx[i])) + sm * mp.mpf(float(dy[i]))
        yr = -sm * mp.mpf(float(dx[i])) + cm * mp.mpf(float(dy[i]))
        ax, ay = R.closed_alpha(xr, yr, float(q[i]), dps=50)
        ey, ex = sm * ax + cm * ay, cm * ax - sm * ay
        p = {
            "c": jnp.zeros((1, 2)),
            "q": jnp.array([q[i]]),
            "phi": jnp.array([phi[i]]),
            "ks": jnp.ones(1),
            "rs": jnp.ones(1),
        }
        r = math.hypot(dx[i], dy[i])
        ca = float(B.CA(p)[0])
        allow = float(B.noise(p)[0]) + float(
            B.noise_input(p, jnp.array([[r]]), jnp.array([[r]]))[0, 0]
        )
        for form, k in (("vmap", kv[i]),) + ((("batch", kb[i]),) if i < len(kb) else ()):
            err = math.hypot(k[0] - float(ey), k[1] - float(ex))
            if err / allow > worst[form][0]:
                worst[form] = (
                    err / allow,
                    dict(
                        q=float(q[i]),
                        xf=float(xf[i]),
                        yf=float(yf[i]),
                        phi=float(phi[i]),
                        err=err,
                        allow=allow,
                    ),
                )
            worst_eps = max(worst_eps, err / (NB.EPS * ca))
    out[name] = {
        "n": n,
        "worst_vmap": worst["vmap"],
        "worst_batch": worst["batch"],
        "worst_err_over_eps_CA": worst_eps,
    }
    print(
        f"{name}: n {n}, worst err/allowance vmap {worst['vmap'][0]:.3f}, batch(200) {worst['batch'][0]:.3f}; "
        f"worst err / (eps CA) {worst_eps:.1f} (NOISE_FACTOR {NB.NOISE_FACTOR:g})",
        flush=True,
    )
res = __import__("_paths").RESULTS / "phase8" / f"kernel_compiled_seed{seed}.json"
res.write_text(json.dumps(out, indent=1, default=float))
print(
    "violations:",
    sum(v["worst_vmap"][0] > 1 or v["worst_batch"][0] > 1 for v in out.values()),
    "->",
    res.name,
)
