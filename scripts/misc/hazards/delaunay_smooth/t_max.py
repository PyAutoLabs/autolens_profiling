from dcommon import *
import kinks
import sys

mesh = sys.argv[1]
ll, phys, names, _ = dbuild(mesh, True)
arm = mesh + "_smooth" + ("" if mesh == "RTU" else LABEL) + SUFFIX
A = build.a if mesh == "RTU" else dbuild.a
R = json.load(open(f"chain_{arm}_0.json"))
zs = [r["z"] for r in R["runs"] if not r["warm"]][::12]
f = jax.jit(lambda z: ll(jax.nn.sigmoid(z)))
a = [float(f(jnp.asarray(z))) for z in zs]
from autoarray.inversion.mappers import mapper_util

old = mapper_util.adaptive_pixel_signals_from
got = []


def spy(*x, **k):
    q = k.pop("signal_scale")
    s = old(*x, signal_scale=1.0, **k)
    jax.debug.callback(lambda v: got.append(np.asarray(v)), s)
    return old(*x, signal_scale=q, **k)


mapper_util.adaptive_pixel_signals_from = spy
jax.clear_caches()
f = jax.jit(lambda z: ll(jax.nn.sigmoid(z)))
[float(f(jnp.asarray(z))) for z in zs]
jax.effects_barrier()
print(
    "SIG",
    mesh,
    "norm20 of s/max",
    [round(float((s**20).sum() ** 0.05), 3) for s in got],
    "pixels above 0.95",
    [int((s > 0.95).sum()) for s in got],
    flush=True,
)
