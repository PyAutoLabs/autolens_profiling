"""review2: refusal paths for the elliptical NFW in the JAX solver (backend B, frozen config): q < 0.2, q exactly 0.2,
one bad NFW among several, kappa_s <= 0, NaN centre, |ell_comps| >= 1, huge amplitude; and backend A."""

import sys, math
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import jax, jax.numpy as jnp
import autolens as al
import r2_e2e as E
from lensmap import LensMap

FIELD = {"origin": (0.0, 0.0), "size": 7.0}
cj = E.R7.make_cj(E.FROZEN, FIELD, 0.4)


def ell(q, ang=30.0):
    f = (1 - q) / (1 + q)
    return (f * math.sin(2 * math.radians(ang)), f * math.cos(2 * math.radians(ang)))


def mk(**kw):
    d = dict(centre=(0.1, 0.2), ell_comps=ell(0.5), kappa_s=0.3, scale_radius=5.0)
    d.update(kw)
    return al.mp.NFW(**d)


cases = {
    k: v
    for k, v in {
        "q=0.199": lambda: [mk(ell_comps=ell(0.199))],
        "q=0.2 exactly": lambda: [mk(ell_comps=ell(0.2))],
        "q=0.2*(1-1e-11)": lambda: [mk(ell_comps=ell(0.2 * (1 - 1e-11)))],
        "good + bad(q=0.15)": lambda: [mk(), mk(centre=(1.0, 1.0), ell_comps=ell(0.15))],
        "kappa_s=0": lambda: [mk(kappa_s=0.0)],
        "kappa_s<0": lambda: [mk(kappa_s=-0.2)],
        "NaN centre": lambda: [mk(centre=(float("nan"), 0.0))],
        "|ell|=1": lambda: [mk(ell_comps=(0.0, 1.0))],
        "|ell|=1.3": lambda: [mk(ell_comps=(0.6, -1.17))],
        "ks*rs=1e5": lambda: [mk(kappa_s=1e3, scale_radius=100.0)],
        "NFWMCRLudlow q=0.18": lambda: [
            al.mp.NFWMCRLudlow(
                centre=(0.0, 0.0),
                ell_comps=ell(0.18),
                mass_at_200=1e13,
                redshift_object=0.5,
                redshift_source=1.0,
            )
        ],
    }.items()
}
for name, mkp in cases.items():
    try:
        profs = mkp()
        lm = LensMap(E.tracer_of(profs), 1.0, name=name)
        model, info = cj.model_from_lensmap(lm)
        if model is None:
            print(f"{name:22s}: refused (Python) {info.get('refuse_classes')}")
            continue
        out = cj.solve(model, {"beta": jnp.array([[0.0, 0.3]]), "ratio": jnp.ones(1)}, info)
        print(
            f"{name:22s}: refused(traced) {bool(out['refused'][0])} overflow {bool(out['overflow'][0])} "
            f"n_unres {int(out['n_unresolved'][0])} n_img {int(out['image_valid'][0].sum())}"
        )
    except Exception as exc:
        print(f"{name:22s}: EXCEPTION {type(exc).__name__}: {str(exc)[:120]}")
