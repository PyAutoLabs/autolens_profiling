"""review2: adversarial end-to-end cases (galaxy field 7" at origin, scale 0.4, frozen config). usage: python r2_e2e_cases.py <case> ..."""

import sys, math, json
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import jax, jax.numpy as jnp
import autolens as al
import r2_e2e as E
import solver_certified_jax as SJ
import nfw_elliptical as NE

FIELD = {"origin": (0.0, 0.0), "size": 7.0}
SCALE = 0.4
rng = np.random.default_rng(5)
cj0 = E.R7.make_cj(E.FROZEN, FIELD, SCALE)
VERTS = cj0.verts_np


def vertex_near(p):
    return tuple(float(v) for v in VERTS[np.argmin(((VERTS - np.asarray(p)) ** 2).sum(1))])


def ell(q, ang):
    f = (1 - q) / (1 + q)
    return (f * math.sin(2 * math.radians(ang)), f * math.cos(2 * math.radians(ang)))


def foci_of(p):
    pc = NE.params_of(p)
    e = math.sqrt(max(1 - pc["q"] ** 2, 0)) * pc["rs"]
    ph = math.radians(pc["phi"])
    c = np.asarray(pc["c"])
    u = np.array([math.sin(ph), math.cos(ph)])  # (y, x) of the major axis
    return [c + e * u, c - e * u]


def planted(profs, thetas):
    """betas with a root exactly at each theta (beta = theta - alpha(theta), backend-B map)."""
    from lensmap import LensMap

    lm = LensMap(E.tracer_of(profs), 1.0)
    model, info = cj0.model_from_lensmap(lm)
    T = jnp.asarray(np.asarray(thetas, float))
    return np.asarray(T - SJ.defl_B(model["params"], T))


def run(name, profs, thetas, n_rand=2, centres=(), foci=()):
    betas = list(planted(profs, thetas)) + [rng.uniform(-1.5, 1.5, 2) for _ in range(n_rand)]
    rows = E.compare(name, profs, betas, FIELD, SCALE, h=0.08, centres=centres, foci=foci)
    with open(_paths.RESULTS / "review2" / f"e2e_{name}.json", "w") as fh:
        json.dump(rows, fh, indent=1)


case = sys.argv[1]
if (
    case == "q02_vertex"
):  # q at the table edge, centre ON a lattice vertex, images planted at a focus / near the centre
    c = vertex_near((0.31, -0.17))
    h = al.mp.NFW(centre=c, ell_comps=ell(0.2, 30.0), kappa_s=0.35, scale_radius=6.0)
    F = foci_of(h)
    run(
        case,
        [h, al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.02)],
        [
            F[0],
            F[1],
            np.asarray(c) + [1e-6, 0],
            np.asarray(c) + [0, 1e-3],
            np.asarray(c) + [0.02, 0.01],
        ],
        centres=[c],
        foci=F,
    )
elif case == "sis_on_nfw":  # zero-core member exactly on the NFW centre (and on a vertex)
    c = vertex_near((-0.4, 0.5))
    h = al.mp.NFW(centre=c, ell_comps=ell(0.35, 110.0), kappa_s=0.25, scale_radius=10.0)
    s = al.mp.IsothermalSph(centre=c, einstein_radius=0.4)
    m = al.mp.dPIEMassB0Sph(centre=(1.1, -0.7), ra=0.0, rs=3.0, b0=0.3)
    F = foci_of(h)
    run(
        case,
        [h, s, m, al.mp.ExternalShear(gamma_1=-0.04, gamma_2=0.01)],
        [np.asarray(c) + [0.05, 0.0], np.asarray(c) + [1e-4, 1e-4], F[0], (1.1, -0.65), (1.0, 1.0)],
        centres=[c, (1.1, -0.7)],
        foci=F,
    )
elif case == "two_nfw":  # two elliptical NFWs on one centre + a cored elliptical dPIE BCG on it too
    c = (0.123, -0.231)
    h1 = al.mp.NFW(centre=c, ell_comps=ell(0.2, 10.0), kappa_s=0.2, scale_radius=8.0)
    h2 = al.mp.NFW(centre=c, ell_comps=ell(0.999999, 80.0), kappa_s=0.15, scale_radius=0.5)
    b = al.mp.dPIEMassB0(centre=c, ell_comps=ell(0.6, 45.0), ra=0.05, rs=20.0, b0=0.8)
    F = foci_of(h1) + foci_of(h2)
    run(
        case,
        [h1, h2, b],
        [F[0], F[2], np.asarray(c) + [0.0, 2e-3], np.asarray(c) + [0.3, 0.3]],
        centres=[c],
        foci=F,
    )
elif case == "q_near1":  # q in the band where the kernel noise allowance is exceeded (1 - q ~ 1e-5)
    c = (0.05, 0.02)
    h = al.mp.NFW(centre=c, ell_comps=ell(0.99998814, 200.0 / 2), kappa_s=0.4, scale_radius=1.0)
    run(
        case,
        [h, al.mp.ExternalShear(gamma_1=0.0, gamma_2=0.05)],
        [np.asarray(c) + [0.0, 0.994], np.asarray(c) + [0.7, -0.7], np.asarray(c) + [1e-5, 0]],
        centres=[c],
        foci=foci_of(h),
    )
elif (
    case == "tiny_rs"
):  # point-mass-like NFW (r_s 0.05", kappa_s 6) + SIS; centre outside the field box
    h = al.mp.NFW(centre=(0.2, 0.1), ell_comps=ell(0.25, 60.0), kappa_s=6.0, scale_radius=0.05)
    h2 = al.mp.NFW(centre=(4.2, 0.0), ell_comps=ell(0.5, 0.0), kappa_s=0.8, scale_radius=1.5)
    s = al.mp.IsothermalSph(centre=(-0.6, 0.4), einstein_radius=0.3)
    F = foci_of(h)
    run(
        case,
        [h, h2, s],
        [F[0], F[1], (0.2, 0.1 + 0.03), (3.4, 0.0), (0.2, 0.9)],
        centres=[(0.2, 0.1), (4.2, 0.0), (-0.6, 0.4)],
        foci=F,
    )
elif case == "low_ks":  # low kappa_s: bright central image close to the NFW centre
    c = (0.0, 0.0)
    h = al.mp.NFW(centre=c, ell_comps=ell(0.3, 20.0), kappa_s=0.06, scale_radius=40.0)
    s = al.mp.IsothermalSph(centre=(0.9, 0.3), einstein_radius=0.8)
    run(
        case,
        [h, s],
        [(0.0, 1e-3), (1e-5, 0.0), (0.02, -0.03), (0.0, 0.1)],
        centres=[c, (0.9, 0.3)],
        foci=foci_of(h),
    )
