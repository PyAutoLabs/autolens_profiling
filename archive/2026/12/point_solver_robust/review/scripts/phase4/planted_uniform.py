"""Oracle-free completeness check: plant one image theta uniformly in the FIELD BOX (the scoring's "in field"), set
beta = beta(theta), and require the solver to return theta (|mu(theta)| > 0.1) or raise a flag. theta is a true root
of the exact model by construction, so no oracle, NumPy reference or shared bound code is involved.

Lens models: the wild_galaxy prior (SIE + shear, field 12", lattice 0.4") and the wild_cluster_p4 / wild_pandora_p4
models (cases_wild), with the phase-4 configuration. Each lost-and-unflagged planted image is classified by whether
it lies in a step-0 lattice triangle.

usage: python planted_uniform.py [--gal 300] [--clu 10] [--pan 4] [--per 32]
"""
import argparse
import time

import numpy as np

import jax
import jax.numpy as jnp
from common import SJ, solver, solve, params_of, beta_of, absdet, flagged, images
from lattice_coverage import in_any
import cases_wild as CW
import run_certified_jax as R
import bounds as B

ap = argparse.ArgumentParser()
ap.add_argument("--gal", type=int, default=300)
ap.add_argument("--clu", type=int, default=10)
ap.add_argument("--pan", type=int, default=4)
ap.add_argument("--per", type=int, default=32)
a = ap.parse_args()
rng = np.random.default_rng(424242)


@jax.jit
def bd(params, X, rr):
    def one(x, r):
        f = lambda z: z - r * SJ.defl_B(params, z[None])[0]
        J = jax.jacfwd(f)(x)
        return f(x), J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    return jax.vmap(one)(X, rr)


def run(tag, cj, groups, field_):
    """groups: list of (profiles, ratio list or scalar)."""
    h = field_["size"] / 2
    o = np.asarray(field_["origin"], float)
    n_pl = n_bright = lost = silent = silent_gap = silent_cov = flagged_n = 0
    ex = []
    for profs, ratios in groups:
        params = params_of(profs)
        th = o + rng.uniform(-h, h, (a.per, 2))
        rr = np.asarray(ratios if np.ndim(ratios) else [ratios] * a.per, float)[:a.per]
        if len(rr) < a.per:
            rr = rng.choice(rr, a.per)
        betas, det = bd(params, jnp.asarray(th), jnp.asarray(rr))
        betas, mu = np.asarray(betas), 1.0 / np.asarray(det)
        out = solve(cj, profs, betas, rr)
        cov = in_any(cj.V0_np, th)
        for j in range(a.per):
            n_pl += 1
            if not np.isfinite(mu[j]) or abs(mu[j]) <= 0.1:
                continue
            n_bright += 1
            fl = flagged(out, j)
            flagged_n += fl
            im = images(out, j)
            d = np.hypot(*(im - th[j]).T).min() if len(im) else np.inf
            if d > 0.01:
                lost += 1
                if not fl:
                    silent += 1
                    silent_cov += bool(cov[j])
                    silent_gap += not bool(cov[j])
                    if len(ex) < 6:
                        ex.append((th[j].round(4).tolist(), float(mu[j]), bool(cov[j])))
    print(f"{tag}: planted {n_pl}, |mu|>0.1 {n_bright}, flagged problems {flagged_n}, lost {lost}, SILENT {silent} "
          f"(in no lattice triangle {silent_gap}, inside the lattice {silent_cov}); examples {ex}", flush=True)
    return silent_cov


t0 = time.time()
# galaxy prior (cases_wild._sie_shear), field 12", scale 0.4
cj = solver(CW.GAL_FIELD, 0.4)
groups = []
for _ in range(a.gal):
    tr, _ = CW._sie_shear(rng)
    groups.append(([p for p, _ in B.mass_profiles(CW.LensMap(tr, 1.0))], 1.0))
run("wild_galaxy prior", cj, groups, CW.GAL_FIELD)
print(f"  ({time.time() - t0:.0f}s)", flush=True)
for name, nmod in (("wild_cluster_p4", a.clu), ("wild_pandora_p4", a.pan)):
    probs = CW.get_wild(name)
    seen, groups, fld = [], [], probs[0].field
    for p in probs:
        if id(p.lensmap.raw_tracer) in seen:
            continue
        seen.append(id(p.lensmap.raw_tracer))
        sib = [q for q in probs if q.lensmap.raw_tracer is p.lensmap.raw_tracer]
        profs = [pp for pp, _ in B.mass_profiles(p.lensmap)]
        ratios = [R.ratio_of(q.lensmap)[0] for q in sib]
        groups.append((profs, ratios))
        if len(groups) >= nmod:
            break
    cj = solver(fld, 2.0)
    run(name, cj, groups, fld)
    print(f"  ({time.time() - t0:.0f}s)", flush=True)
