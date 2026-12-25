"""Phase 6 validation sets (2026-11-30), built AFTER the configuration was frozen; never used for tuning.

ell_wild_smacs_p6 (seed 9811, 64 models x 2 sources)
    cases_elliptical.smacs_model unchanged (the workspace Lenstool SMACS J0723 priors, 5 elliptical dPIEMass halos +
    42 elliptical members, member r_core 0.15 kpc = 0.028"), sources as ell_wild_smacs (s0 z 1.5 theta in r < 30";
    s1 z 3.0 theta in r < 15"; beta = beta(theta)). Same generator as ell_wild_smacs, new seed.
ell_members_p6 (seed 9812, 64 models x 2 sources)
    Varies what ell_wild_smacs fixes. Halos O1-O5 drawn as in smacs_model. Members: number U{20 .. 100}; per model a
    member core radius r_core* = 0 (zero core, probability 0.2) else log-U(0.005, 0.2)" (shared by the model's members,
    as a Lenstool potfile); per member ellipticity U(0, e_max), e_max U(0, 0.7) per model, angle U(-90, 90);
    sigma = sigma* (L/L0)^0.25, r_cut = r_cut* (L/L0)^0.5 with sigma* U(50, 500) km/s, r_cut* U(1, 100) kpc, L/L0 log-U(0.01, 1);
    centres uniform in |y|, |x| < 35" outside 2" of the BCG. Sources as above.
Betas are frozen at first build in results/phase6/<set>__sources.json (later builds raise if one moves by > 1e-6").
ell_members_p6b (seed 9813, 64 x 2): the ell_members_p6 generator with a new seed, built AFTER the phase-6b freeze (the
    first frozen configuration failed on ell_members_p6, which then became a tuning set).
No oracle: truth is the uncapped NumPy solver and planted images.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
import math
import subprocess

import numpy as np

import autolens as al
import cases as cs
import cases_elliptical as ce
from cases import Problem, LensMap, DeflectionCache

SEEDS = {"ell_wild_smacs_p6": 9811, "ell_members_p6": 9812, "ell_members_p6b": 9813}
N_MODELS = {"ell_wild_smacs_p6": 64, "ell_members_p6": 64, "ell_members_p6b": 64}
SETS = tuple(SEEDS)
OUT = cs.RESULTS / "phase6"


def members_model(rng):
    cosmo = al.cosmo.FlatLambdaCDM(H0=70.0, Om0=0.3, m_nu=0.0)
    kpc = float(cosmo.kpc_per_arcsec_from(redshift=0.39))
    H = ce._smacs_halos()
    common = dict(redshift_object=0.39, redshift_source=3.0, cosmology=cosmo)
    U = lambda a, b: float(rng.uniform(a, b))
    halos = {}
    halos["O1"] = al.mp.dPIEMass(
        centre=(U(-5, 5), U(-5, 5)),
        ellipticity=U(0, 0.8),
        angle_pos=U(-90, 90),
        sigma=U(300, 1200),
        r_core=U(10, 150) / kpc,
        r_cut=1500.0 / kpc,
        **common,
    )
    o2 = H["O2"]
    halos["O2"] = al.mp.dPIEMass(
        centre=(o2["y"], o2["x"]),
        ellipticity=o2["ellipticity"],
        angle_pos=o2["angle_pos"],
        sigma=U(100, 500),
        r_core=U(0.1, 10) / kpc,
        r_cut=U(10, 500) / kpc,
        **common,
    )
    o3 = H["O3"]
    halos["O3"] = al.mp.dPIEMass(
        centre=(o3["y"] + U(-2.6, 2.6), o3["x"] + U(-2.6, 2.6)),
        ellipticity=U(0, 0.8),
        angle_pos=U(-90, 90),
        sigma=U(0, 200),
        r_core=U(0, 10) / kpc,
        r_cut=U(10, 300) / kpc,
        **common,
    )
    o4 = H["O4"]
    halos["O4"] = al.mp.dPIEMass(
        centre=(o4["y"] + U(-10, 10), o4["x"] + U(-10, 10)),
        ellipticity=U(0, 0.8),
        angle_pos=U(-90, 90),
        sigma=U(0, 700),
        r_core=U(0, 50) / kpc,
        r_cut=U(50, 1000) / kpc,
        **common,
    )
    o5 = H["O5"]
    halos["O5"] = al.mp.dPIEMass(
        centre=(o5["y"], o5["x"]),
        ellipticity=U(0, 0.6),
        angle_pos=U(-90, 90),
        sigma=U(0.1, 300),
        r_core=U(0, 10) / kpc,
        r_cut=U(10, 200) / kpc,
        **common,
    )
    n_mem = int(rng.integers(20, 101))
    core = (
        0.0 if rng.uniform() < 0.2 else float(10 ** rng.uniform(math.log10(0.005), math.log10(0.2)))
    )
    e_max = U(0, 0.7)
    sig_star, rcut_star = U(50, 500), U(1, 100)
    bcg = np.array([o2["y"], o2["x"]])
    gals = [al.Galaxy(redshift=0.39, mass=p) for p in halos.values()]
    k = 0
    while k < n_mem:
        c = rng.uniform(-35, 35, 2)
        if np.hypot(*(c - bcg)) < 2.0:
            continue
        L = float(10 ** rng.uniform(-2, 0))
        gals.append(
            al.Galaxy(
                redshift=0.39,
                mass=al.mp.dPIEMass(
                    centre=(float(c[0]), float(c[1])),
                    ellipticity=U(0, e_max),
                    angle_pos=U(-90, 90),
                    sigma=sig_star * L**0.25,
                    r_core=core,
                    r_cut=rcut_star / kpc * L**0.5,
                    **common,
                ),
            )
        )
        k += 1
    tracer = al.Tracer(
        galaxies=gals + [al.Galaxy(redshift=1.5), al.Galaxy(redshift=3.0)], cosmology=cosmo
    )
    meta = {
        "n_members": n_mem,
        "member_core_arcsec": core,
        "member_e_max": e_max,
        "sigma_star": sig_star,
        "r_cut_star_kpc": rcut_star,
        "n_profiles": len(gals),
    }
    return tracer, meta


def build(case):
    rng = np.random.default_rng(SEEDS[case])
    gen = ce.smacs_model if case == "ell_wild_smacs_p6" else members_model
    probs = []
    for m in range(N_MODELS[case]):
        tracer, meta = gen(rng)
        dc = DeflectionCache(max_entries=8)
        for name, z, r in (("s0", 1.5, 30.0), ("s1", 3.0, 15.0)):
            th = ce._disc(rng, r)
            beta = LensMap(tracer, z).beta(th[None])[0]
            label = f"{case}/m{m:02d}/{name}"
            probs.append(
                Problem(
                    case,
                    label,
                    LensMap(tracer, z, cache=dc, name=label),
                    np.asarray(beta, float),
                    ce.FIELD,
                    label,
                    dict(ce.ORACLE),
                    dict(
                        meta,
                        scale="cluster",
                        source=name,
                        redshift=z,
                        draw=f"m{m:02d}",
                        theta_planted=th.tolist(),
                    ),
                )
            )
    return probs


def load(case):
    probs = build(case)
    f = _paths.SOURCES / "phase6" / f"{case}__sources.json"  # was results/phase6/
    if f.exists():
        fr = json.loads(f.read_text())["betas"]
        bad = [
            p.label
            for p in probs
            if p.label not in fr or np.abs(np.asarray(fr[p.label]) - p.beta).max() > 1e-6
        ]
        if bad or len(fr) != len(probs):
            raise RuntimeError(f"{case}: {len(bad)} problems differ from {f.name}")
        for p in probs:
            p.beta = np.asarray(fr[p.label], float)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        head = cs.galaxy_head()
        f.write_text(
            json.dumps(
                {
                    "set": case,
                    "PyAutoGalaxy": head,
                    "betas": {p.label: p.beta.tolist() for p in probs},
                }
            )
        )
    return probs
