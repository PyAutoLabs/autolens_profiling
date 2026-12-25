"""Test sets with elliptical dPIE lenses (2026-11-30). get_elliptical(case) -> list[cases.Problem] (seeded).

All single lens plane z_l = 0.5 (SMACS: 0.39), field 100" at (0, 0), oracle box +-60" at h 0.1" (the cluster
setting of cases_targeted.py), meta["scale"] = "cluster" (start scale 2").

ell_cluster_tune (seed 9601, 10 models) / ell_cluster_unseen (seed 9602, 16 models; never used for tuning)
    host  dPIEMassB0 (ELLIPTICAL), q U(0.3, 0.9), angle U(0, 180), centre N(0, 0.5)", ra U(2, 6)", rs 150",
          b0 U(12, 22)"
    BCG   dPIEMassB0 (ELLIPTICAL) at the host centre + N(0, 0.5)", q U(0.4, 0.9), b0 U(1, 3)", rs U(10, 40)";
          ra = 0 (zero core) in one model in three, else U(0.05, 0.3)"
    members  8-15 dPIEMassB0Sph (spherical), b0 log-U(0.2, 1)", rs max(5, 10 b0)", zero core with probability
          1/2 else ra = 0.3 b0 U(0.2, 1); centres uniform in 3" < r < 30"
    shear components U(-0.06, 0.06)
    sources (z 1.0 and 2.0, two per redshift): s0 (z 1) theta uniform in r < 25", beta = beta(theta); s1 (z 2)
          beta uniform in the disc of radius 8" (caustic region); s2 (z 1) beta uniform in r < 8";
          s3 (z 2) theta uniform within 3" of a random member, beta = beta(theta) (image-plane sampling as
          cases_targeted.smooth_control / member_size).
ell_open_fold (one lens: the elliptical host q 0.55, angle 20 deg, ra 4", rs 150", b0 20.3" + shear (0.06, 0.04))
    cases_targeted.open_fold_problems' construction on this lens: fold points 2 per cusp-to-cusp arc of every
    caustic, sources at 1e-4 ... 0.3" either side; cusps at 1e-3, 1e-2, 0.1" either side.
ell_wild_smacs (seed 9701, 60 models x 2 sources)
    The workspace Lenstool SMACS J0723 refit (autolens_workspace scripts/cluster/lenstool/modeling.py) drawn
    from its priors (H0 70, Om0 0.3, z_l 0.39, b0 normalised to z_ref 3.0): O1 halo centre U(-5, 5)",
    ellipticity U(0, 0.8), angle U(-90, 90), r_core U(10, 150) kpc, sigma U(300, 1200), r_cut 1500 kpc;
    O2 BCG geometry fixed (halos.csv), r_core U(0.1, 10) kpc, r_cut U(10, 500) kpc, sigma U(100, 500);
    O3 centre best +- 2.6", ell U(0, 0.8), r_core U(0, 10), r_cut U(10, 300), sigma U(0, 200);
    O4 centre best +- 10", ell U(0, 0.8), r_core U(0, 50), r_cut U(50, 1000), sigma U(0, 700);
    O5 centre fixed, ell U(0, 0.6), r_core U(0, 10), r_cut U(10, 200), sigma U(0.1, 300) (all elliptical dPIEMass).
    Members: the workspace members.csv here is the 2-member stub (the full galcat.cat is not in the local dataset),
    so 40 synthetic members are added: centres uniform in |y|, |x| < 35" outside 2" of the BCG, L/L0 log-U(0.01, 1),
    ellipticity U(0, 0.5), angle U(-90, 90); every member is an elliptical dPIEMass with r_core 0.15 kpc,
    r_cut = r_cut* (L/L0)^0.5, sigma = sigma* (L/L0)^0.25, sigma* U(50, 500) km/s, r_cut* U(1, 100) kpc.
    Sources: s0 z 1.5, theta uniform in r < 30"; s1 z 3.0, theta uniform in r < 15"; beta = beta(theta).
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import csv
import math
from pathlib import Path

import numpy as np

import cases as cs
import cases_targeted as ct
from cases import Problem, LensMap, DeflectionCache

import autolens as al

FIELD = {"origin": (0.0, 0.0), "size": 100.0}
ORACLE = {"box": (-60.0, 60.0, -60.0, 60.0), "h": 0.1}
SEEDS = {"ell_cluster_tune": 9601, "ell_cluster_unseen": 9602, "ell_wild_smacs": 9701}
N_MODELS = {"ell_cluster_tune": 10, "ell_cluster_unseen": 16, "ell_wild_smacs": 60}
SMACS = (
    __import__("_paths").SMACS_DATASET
)  # $PSR_SMACS_DATASET; default results/cluster/image_plane/point_solver/data/smacs0723
CASES = ("ell_cluster_tune", "ell_cluster_unseen", "ell_open_fold", "ell_wild_smacs")


def ell(q, ang):
    fac = (1 - q) / (1 + q)
    return (fac * math.sin(2 * math.radians(ang)), fac * math.cos(2 * math.radians(ang)))


def _disc(rng, r, c=(0.0, 0.0)):
    rr = r * math.sqrt(rng.uniform())
    t = rng.uniform(0, 2 * np.pi)
    return np.array([c[0] + rr * math.sin(t), c[1] + rr * math.cos(t)])


def cluster_model(rng):
    hc = tuple(rng.normal(0, 0.5, 2))
    host = al.mp.dPIEMassB0(
        centre=hc,
        ell_comps=ell(float(rng.uniform(0.3, 0.9)), float(rng.uniform(0, 180))),
        ra=float(rng.uniform(2, 6)),
        rs=150.0,
        b0=float(rng.uniform(12, 22)),
    )
    zero = rng.uniform() < 1 / 3
    bcg = al.mp.dPIEMassB0(
        centre=tuple(np.asarray(hc) + rng.normal(0, 0.5, 2)),
        ell_comps=ell(float(rng.uniform(0.4, 0.9)), float(rng.uniform(0, 180))),
        ra=0.0 if zero else float(rng.uniform(0.05, 0.3)),
        rs=float(rng.uniform(10, 40)),
        b0=float(rng.uniform(1, 3)),
    )
    shear = al.mp.ExternalShear(
        gamma_1=float(rng.uniform(-0.06, 0.06)), gamma_2=float(rng.uniform(-0.06, 0.06))
    )
    gals = [al.Galaxy(redshift=0.5, host=host, shear=shear), al.Galaxy(redshift=0.5, bcg=bcg)]
    members = []
    for _ in range(int(rng.integers(8, 16))):
        while True:
            c = _disc(rng, 30.0)
            if np.hypot(*c) > 3.0:
                break
        b0 = float(10 ** rng.uniform(math.log10(0.2), 0.0))
        ra = 0.0 if rng.uniform() < 0.5 else 0.3 * b0 * float(rng.uniform(0.2, 1.0))
        m = al.mp.dPIEMassB0Sph(centre=tuple(c), ra=ra, rs=max(5.0, 10 * b0), b0=b0)
        members.append(m)
        gals.append(al.Galaxy(redshift=0.5, mass=m))
    tracer = al.Tracer(galaxies=gals + [al.Galaxy(redshift=1.0), al.Galaxy(redshift=2.0)])
    meta = {
        "host_q": float(host.axis_ratio()),
        "bcg_zero_core": bool(zero),
        "n_members": len(members),
        "n_members_zero_core": sum(float(m.ra) == 0 for m in members),
    }
    return tracer, members, meta


def cluster_set(case):
    rng = np.random.default_rng(SEEDS[case])
    probs = []
    for m in range(N_MODELS[case]):
        tracer, members, meta = cluster_model(rng)
        dc = DeflectionCache(max_entries=8)
        lms = {z: LensMap(tracer, z, cache=dc) for z in (1.0, 2.0)}
        mc = np.asarray(members[int(rng.integers(len(members)))].centre, float)
        specs = [
            ("s0", 1.0, "theta", _disc(rng, 25.0)),
            ("s1", 2.0, "beta", _disc(rng, 8.0)),
            ("s2", 1.0, "beta", _disc(rng, 8.0)),
            ("s3", 2.0, "theta", _disc(rng, 3.0, mc)),
        ]
        for name, z, how, v in specs:
            beta = lms[z].beta(v[None])[0] if how == "theta" else v
            label = f"{case}/m{m:02d}/{name}"
            probs.append(
                Problem(
                    case,
                    label,
                    LensMap(tracer, z, cache=dc, name=label),
                    np.asarray(beta, float),
                    FIELD,
                    label,
                    dict(ORACLE),
                    dict(meta, scale="cluster", source=name, redshift=z, how=how, draw=f"m{m:02d}"),
                )
            )
    return probs


def open_fold_tracer():
    host = dict(
        host=al.mp.dPIEMassB0(
            centre=(0.0, 0.0), ell_comps=ell(0.55, 20.0), ra=4.0, rs=150.0, b0=20.3
        ),
        shear=al.mp.ExternalShear(gamma_1=0.06, gamma_2=0.04),
    )
    return ct.make_tracer(host)


def open_fold_set():
    """cases_targeted.open_fold_problems with the elliptical host (that builder hard-codes its spherical host, so its
    body is reproduced here with the tracer swapped; same fold / cusp construction and expected counts)."""
    case = "ell_open_fold"
    tracer = open_fold_tracer()
    lm0 = LensMap(tracer, ct.Z_SRC)
    curves = ct.find_caustics(lm0, "cluster")
    theta_e = ct.einstein_radius_numeric(lm0, 30.0)
    dc = DeflectionCache(max_entries=8)
    dref, delta = ct.D_REF["cluster"], 1e-2
    probs = []

    def add(label, beta, meta):
        meta.update(scale="cluster", theta_e=theta_e)
        probs.append(
            Problem(
                case,
                label,
                LensMap(tracer, ct.Z_SRC, cache=dc, name=label),
                np.asarray(beta, float),
                FIELD,
                label,
                dict(ORACLE),
                meta,
            )
        )

    for ci, c in enumerate(curves):
        for fi, i in enumerate(ct.fold_points(c)):
            th, J, e = c["theta"][i], c["J"][i], c["e"][i]
            T = J @ c["t"][i]
            nrm = np.array([T[1], -T[0]]) / np.hypot(*T)
            bc = c["beta"][i]
            bp, bm, b0 = lm0.beta(np.stack([th + delta * e, th - delta * e, th]))
            w = (bp + bm - 2 * b0) / delta**2
            n_in = np.sign(np.dot(w, nrm)) * nrm
            for d in ct.D_FOLD:
                for side, sgn in (("inside", 1.0), ("outside", -1.0)):
                    add(
                        f"{case}/c{ci}{c['kind'][0]}_f{fi}_d{d:g}_{side}",
                        bc + sgn * d * n_in,
                        {
                            "kind": "fold",
                            "caustic": ci,
                            "caustic_kind": c["kind"],
                            "fold_index": fi,
                            "d": d,
                            "side": side,
                            "expected_n": int(
                                ct.expected_count(curves, bc + sgn * max(d, dref) * n_in)[0]
                            ),
                        },
                    )
        n = len(c["theta"])
        for ki, i in enumerate(c["cusps"]):
            bc = c["beta"][i]
            k = max(3, n // 100)
            u = 0.5 * (c["beta"][(i - k) % n] + c["beta"][(i + k) % n]) - bc
            u /= np.hypot(*u)
            for d in ct.D_CUSP:
                for side, sgn in (("inside", 1.0), ("outside", -1.0)):
                    add(
                        f"{case}/c{ci}{c['kind'][0]}_cusp{ki}_d{d:g}_{side}",
                        bc + sgn * d * u,
                        {
                            "kind": "cusp",
                            "caustic": ci,
                            "caustic_kind": c["kind"],
                            "cusp_index": ki,
                            "d": d,
                            "side": side,
                            "expected_n": int(ct.expected_count(curves, bc + sgn * d * u)[0]),
                        },
                    )
    return probs


def _smacs_halos():
    rows = list(csv.DictReader(open(SMACS / "halos.csv")))
    return {r["label"]: {k: float(v) for k, v in r.items() if k != "label"} for r in rows}


def _smacs_members_stub():
    rows = list(csv.DictReader(open(SMACS / "members.csv")))
    return [{k: float(v) for k, v in r.items()} for r in rows]


def smacs_model(rng):
    cosmo = al.cosmo.FlatLambdaCDM(H0=70.0, Om0=0.3, m_nu=0.0)
    kpc = float(cosmo.kpc_per_arcsec_from(redshift=0.39))
    H = _smacs_halos()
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
    sig_star, rcut_star = U(50, 500), U(1, 100)
    mem = [
        dict(y=m["y"], x=m["x"], L=m["luminosity"], e=m["ellipticity"], a=m["angle_pos"])
        for m in _smacs_members_stub()
    ]
    bcg = np.array([o2["y"], o2["x"]])
    while len(mem) < 42:
        c = rng.uniform(-35, 35, 2)
        if np.hypot(*(c - bcg)) < 2.0:
            continue
        mem.append(
            dict(
                y=float(c[0]),
                x=float(c[1]),
                L=float(10 ** rng.uniform(-2, 0)),
                e=U(0, 0.5),
                a=U(-90, 90),
            )
        )
    gals = [al.Galaxy(redshift=0.39, mass=p) for p in halos.values()]
    for m in mem:
        gals.append(
            al.Galaxy(
                redshift=0.39,
                mass=al.mp.dPIEMass(
                    centre=(m["y"], m["x"]),
                    ellipticity=m["e"],
                    angle_pos=m["a"],
                    sigma=sig_star * m["L"] ** 0.25,
                    r_core=0.15 / kpc,
                    r_cut=rcut_star / kpc * m["L"] ** 0.5,
                    **common,
                ),
            )
        )
    tracer = al.Tracer(
        galaxies=gals + [al.Galaxy(redshift=1.5), al.Galaxy(redshift=3.0)], cosmology=cosmo
    )
    meta = {
        "sigma_O1": float(halos["O1"].sigma),
        "sigma_star": sig_star,
        "r_cut_star_kpc": rcut_star,
        "q_O1": float(halos["O1"].axis_ratio()),
        "n_profiles": len(gals),
    }
    return tracer, meta


def wild_smacs_set(case="ell_wild_smacs"):
    rng = np.random.default_rng(SEEDS[case])
    probs = []
    for m in range(N_MODELS[case]):
        tracer, meta = smacs_model(rng)
        dc = DeflectionCache(max_entries=8)
        for name, z, r in (("s0", 1.5, 30.0), ("s1", 3.0, 15.0)):
            th = _disc(rng, r)
            beta = LensMap(tracer, z).beta(th[None])[0]
            label = f"{case}/m{m:02d}/{name}"
            probs.append(
                Problem(
                    case,
                    label,
                    LensMap(tracer, z, cache=dc, name=label),
                    np.asarray(beta, float),
                    FIELD,
                    label,
                    dict(ORACLE),
                    dict(meta, scale="cluster", source=name, redshift=z, draw=f"m{m:02d}"),
                )
            )
    return probs


def get_elliptical(case):
    if case in ("ell_cluster_tune", "ell_cluster_unseen"):
        return cluster_set(case)
    if case == "ell_open_fold":
        return open_fold_set()
    if case == "ell_wild_smacs":
        return wild_smacs_set()
    raise ValueError(case)


def load_set_e(case, allow_missing=False):
    """Problems with betas frozen to results/truth/<case>.json (truth.freeze_sources: raises on a different set)."""
    import json
    import subprocess
    import truth as tr

    probs = get_elliptical(case)
    # every problem's beta is frozen in results/elliptical/<case>__sources.json at first use (the oracle covers only part
    # of ell_wild_smacs); a later regeneration further than truth.FREEZE_TOL from it raises
    f = _paths.SOURCES / "elliptical" / f"{case}__sources.json"  # was results/elliptical/
    if f.exists():
        fr = json.loads(f.read_text())["betas"]
        bad = [
            p.label
            for p in probs
            if p.label not in fr or np.abs(np.asarray(fr[p.label]) - p.beta).max() > tr.FREEZE_TOL
        ]
        if bad or len(fr) != len(probs):
            raise tr.ProblemSetMismatch(
                f"{case}: {len(bad)} problems differ from {f.name} ({len(fr)} frozen, {len(probs)} built)"
            )
        for p in probs:
            p.beta = np.asarray(fr[p.label], float)
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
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
    truth = tr.load_truth(case)
    if allow_missing or case == "ell_wild_smacs":
        # the oracle covers a subset (ell_wild_smacs: the first 20 models); the others keep the frozen betas above
        with_truth = [p for p in probs if p.truth_key in truth["problems"]]
        if with_truth:
            tr.freeze_sources(case, with_truth, truth, allow_missing=False)
        return probs, truth
    probs = tr.freeze_sources(case, probs, truth)
    return probs, truth
