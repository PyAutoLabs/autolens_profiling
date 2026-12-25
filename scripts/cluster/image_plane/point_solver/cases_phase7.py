"""Phase 7 realistic cluster sets (2026-11-30), anchored on the real Abell 2744 member catalogue.

Catalogue: autolens_workspace dataset/cluster/a2744/scaling_galaxies.csv (188 members within 80" of the core, Bergamini
et al. 2023 table B1; L = 10^(-0.4 (m_F160W - m_BCG)), i.e. relative to the BCG; no shapes) and mass.csv (the two
individually modelled core galaxies lens_0 = BCG-1 at (-30.7476, 14.0880), lens_1 = BCG-2 at (-10.6992, -3.8597)).
Coordinates are shifted so BCG-1 is at (0, 0) (geometry unchanged); field 100" at (0, 0) as every elliptical set.
Cosmology flat H0 67.66, Om0 0.30966 (the dPIEMass default and the Pandora model's); z_l 0.308; every dPIEMass is
normalised to redshift_source 3.0 (b0 below is at z_s 3); source planes z 1.5 and 3.0 (as ell_wild_smacs).

Member shapes: the catalogue gives none, so each member gets a FIXED shape (seed 9900, drawn once for the catalogue,
as a fit fixes shapes to the light): axis ratio q U(0.5, 1) -> Lenstool ellipticity (1 - q^2) / (1 + q^2), angle_pos
U(-90, 90). The two BCGs likewise (q U(0.5, 1)).

Per model (the workspace Lenstool refit's priors, lenstool/modeling.py, where they exist):
  H1 main halo   dPIEMass, centre BCG-1 + U(-5, 5)" per axis, ellipticity U(0, 0.8), angle U(-90, 90), sigma U(300, 1200),
                 r_core U(10, 150) kpc, r_cut 1500 kpc (workspace O1 prior)
  H2 second halo dPIEMass, centre BCG-2 + U(-10, 10)" per axis, ellipticity U(0, 0.8), angle U(-90, 90), sigma U(0, 700),
                 r_core U(0, 50) kpc, r_cut U(50, 1000) kpc (workspace O4 "ICL" prior)
  BCG-1, BCG-2   dPIEMass at their catalogue centres, fixed shapes, sigma U(100, 500), r_core U(0.1, 10) kpc,
                 r_cut U(10, 500) kpc (workspace O2 prior)
  members        the workspace potfile scaling (modeling.py): sigma_i = sigma* L_i^0.25, r_cut_i = r_cut* L_i^0.5,
                 r_core_i = 0.15 kpc fixed (real_a2744_ell) or 0 (real_a2744_ell_zc); sigma* U(100, 300) km/s,
                 r_cut* U(5, 100) kpc (the brief's fit-like priors; L is relative to the BCG, so sigma* is the
                 dispersion of a BCG-luminosity member).
Sources: s0 z 1.5, theta uniform in r < 30" of BCG-1; s1 z 3.0, theta uniform in r < 15"; beta = beta(theta).

Sets:
  real_a2744_ell     seed 9901, 64 models x 2 sources, member core 0.15 kpc (0.0326")
  real_a2744_ell_zc  seed 9902, 64 models x 2 sources, zero-core members
  real_members_sweep seed 9903, 16 model draws, each with the brightest N = 20, 50, 100, 188 members (the SAME halo, BCG
                     and scaling draws and source thetas for every N, so only N varies), core 0.15 kpc, 2 sources:
                     128 problems.
Tuning / validation split of real_a2744_ell and real_a2744_ell_zc (fixed before any result): even model index
(m00, m02, ...) = tuning half, odd = validation half.
Betas are frozen at first build in results/phase7/<set>__sources.json.
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import csv
import json
import math
import subprocess

import numpy as np

import autolens as al
import cases as cs
from cases import Problem, LensMap, DeflectionCache

A2744 = cs.A2744_DATASET
OUT = cs.RESULTS / "phase7"
FIELD = {"origin": (0.0, 0.0), "size": 100.0}
ORACLE = {"box": (-60.0, 60.0, -60.0, 60.0), "h": 0.1}
SEEDS = {"real_a2744_ell": 9901, "real_a2744_ell_zc": 9902, "real_members_sweep": 9903}
N_MODELS = {"real_a2744_ell": 64, "real_a2744_ell_zc": 64, "real_members_sweep": 16}
SWEEP_N = (20, 50, 100, 188)
SETS = tuple(SEEDS)
Z_L, Z_REF = 0.308, 3.0
H0, OM0 = 67.66, 0.30966
BCG1 = np.array([-30.7476, 14.0880])
BCG2 = np.array([-10.6992, -3.8597])


def catalogue():
    """Members (y, x relative to BCG-1, L) sorted by L descending, plus fixed shapes (seed 9900)."""
    rows = list(csv.DictReader(open(A2744 / "scaling_galaxies.csv")))
    m = np.array([[float(r["y"]), float(r["x"]), float(r["luminosity"])] for r in rows])
    m[:, :2] -= BCG1
    rng = np.random.default_rng(9900)
    q = rng.uniform(0.5, 1.0, len(m))
    ang = rng.uniform(-90, 90, len(m))
    qb = rng.uniform(0.5, 1.0, 2)
    angb = rng.uniform(-90, 90, 2)
    order = np.argsort(-m[:, 2], kind="stable")
    return {
        "yx": m[order, :2],
        "L": m[order, 2],
        "e": ((1 - q**2) / (1 + q**2))[order],
        "angle": ang[order],
        "bcg_e": (1 - qb**2) / (1 + qb**2),
        "bcg_angle": angb,
    }


def kpc_per_arcsec():
    return float(al.cosmo.FlatLambdaCDM(H0=H0, Om0=OM0, m_nu=0.0).kpc_per_arcsec_from(redshift=Z_L))


def draw(rng):
    """One model's free parameters (everything but the member count and core)."""
    U = lambda a, b: float(rng.uniform(a, b))
    d = {
        "H1": dict(
            dy=U(-5, 5),
            dx=U(-5, 5),
            e=U(0, 0.8),
            a=U(-90, 90),
            sigma=U(300, 1200),
            rc=U(10, 150),
            rs=1500.0,
        ),
        "H2": dict(
            dy=U(-10, 10),
            dx=U(-10, 10),
            e=U(0, 0.8),
            a=U(-90, 90),
            sigma=U(0, 700),
            rc=U(0, 50),
            rs=U(50, 1000),
        ),
        "B1": dict(sigma=U(100, 500), rc=U(0.1, 10), rs=U(10, 500)),
        "B2": dict(sigma=U(100, 500), rc=U(0.1, 10), rs=U(10, 500)),
        "sigma_star": U(100, 300),
        "r_cut_star_kpc": U(5, 100),
    }
    return d


def model(d, n_members, core_kpc, cat=None):
    cat = cat or catalogue()
    kpc = kpc_per_arcsec()
    cosmo = al.cosmo.FlatLambdaCDM(H0=H0, Om0=OM0, m_nu=0.0)
    common = dict(redshift_object=Z_L, redshift_source=Z_REF, cosmology=cosmo)
    c2 = BCG2 - BCG1
    h1, h2, b1, b2 = d["H1"], d["H2"], d["B1"], d["B2"]
    profs = [
        al.mp.dPIEMass(
            centre=(h1["dy"], h1["dx"]),
            ellipticity=h1["e"],
            angle_pos=h1["a"],
            sigma=h1["sigma"],
            r_core=h1["rc"] / kpc,
            r_cut=h1["rs"] / kpc,
            **common,
        ),
        al.mp.dPIEMass(
            centre=(c2[0] + h2["dy"], c2[1] + h2["dx"]),
            ellipticity=h2["e"],
            angle_pos=h2["a"],
            sigma=h2["sigma"],
            r_core=h2["rc"] / kpc,
            r_cut=h2["rs"] / kpc,
            **common,
        ),
        al.mp.dPIEMass(
            centre=(0.0, 0.0),
            ellipticity=float(cat["bcg_e"][0]),
            angle_pos=float(cat["bcg_angle"][0]),
            sigma=b1["sigma"],
            r_core=b1["rc"] / kpc,
            r_cut=b1["rs"] / kpc,
            **common,
        ),
        al.mp.dPIEMass(
            centre=(float(c2[0]), float(c2[1])),
            ellipticity=float(cat["bcg_e"][1]),
            angle_pos=float(cat["bcg_angle"][1]),
            sigma=b2["sigma"],
            r_core=b2["rc"] / kpc,
            r_cut=b2["rs"] / kpc,
            **common,
        ),
    ]
    for i in range(n_members):
        L = float(cat["L"][i])
        profs.append(
            al.mp.dPIEMass(
                centre=(float(cat["yx"][i, 0]), float(cat["yx"][i, 1])),
                ellipticity=float(cat["e"][i]),
                angle_pos=float(cat["angle"][i]),
                sigma=d["sigma_star"] * L**0.25,
                r_core=core_kpc / kpc,
                r_cut=d["r_cut_star_kpc"] / kpc * L**0.5,
                **common,
            )
        )
    gals = [al.Galaxy(redshift=Z_L, mass=p) for p in profs]
    tracer = al.Tracer(
        galaxies=gals + [al.Galaxy(redshift=1.5), al.Galaxy(redshift=3.0)], cosmology=cosmo
    )
    meta = {
        "n_members": n_members,
        "member_core_kpc": core_kpc,
        "member_core_arcsec": core_kpc / kpc,
        "sigma_star": d["sigma_star"],
        "r_cut_star_kpc": d["r_cut_star_kpc"],
        "sigma_H1": h1["sigma"],
        "n_profiles": len(profs),
    }
    return tracer, meta


def _disc(rng, r):
    rr = r * math.sqrt(rng.uniform())
    t = rng.uniform(0, 2 * np.pi)
    return np.array([rr * math.sin(t), rr * math.cos(t)])


def half_of(label):
    """'tune' (even model index) or 'val' (odd), fixed before any result."""
    m = int(label.split("/")[1][1:3])
    return "tune" if m % 2 == 0 else "val"


def build(case):
    rng = np.random.default_rng(SEEDS[case])
    cat = catalogue()
    probs = []
    if case in ("real_a2744_ell", "real_a2744_ell_zc"):
        core = 0.15 if case == "real_a2744_ell" else 0.0
        for m in range(N_MODELS[case]):
            d = draw(rng)
            tracer, meta = model(d, len(cat["L"]), core, cat)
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
                        dict(
                            meta,
                            scale="cluster",
                            source=name,
                            redshift=z,
                            draw=f"m{m:02d}",
                            half=half_of(label),
                            theta_planted=th.tolist(),
                        ),
                    )
                )
    elif case == "real_members_sweep":
        for m in range(N_MODELS[case]):
            d = draw(rng)
            ths = [
                (name, z, _disc(rng, r)) for name, z, r in (("s0", 1.5, 30.0), ("s1", 3.0, 15.0))
            ]
            for n in SWEEP_N:
                tracer, meta = model(d, n, 0.15, cat)
                dc = DeflectionCache(max_entries=8)
                for name, z, th in ths:
                    beta = LensMap(tracer, z).beta(th[None])[0]
                    label = f"{case}/m{m:02d}n{n:03d}/{name}"
                    probs.append(
                        Problem(
                            case,
                            label,
                            LensMap(tracer, z, cache=dc, name=label),
                            np.asarray(beta, float),
                            FIELD,
                            label,
                            dict(ORACLE),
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
    else:
        raise ValueError(case)
    return probs


def load(case):
    probs = build(case)
    f = _paths.SOURCES / "phase7" / f"{case}__sources.json"  # was results/phase7/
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
        import os

        head = (
            os.environ.get("PSR_GALAXY_COMMIT")
            or subprocess.run(
                ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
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


# ----------------------------------------------------------------------------- member b0 statistics
def member_b0(tracer, n_halo):
    """b0 (arcsec, at the profile's z_ref = 3) of the member profiles (every lens-plane profile after the first n_halo)."""
    profs = [g.mass for g in tracer.galaxies if g.redshift < 1.0 and hasattr(g, "mass")]
    return np.array([float(p.b0) for p in profs[n_halo:]]), np.array(
        [float(getattr(p, "ra", 0.0)) for p in profs[n_halo:]]
    )


def b0_stats(case):
    """Member b0 distribution of a set (one entry per model): median over all members, max, per-model sum."""
    import cases_elliptical as ce
    import cases_phase6 as C6

    out = {"set": case, "per_model": []}
    if case in ("real_a2744_ell", "real_a2744_ell_zc", "real_members_sweep"):
        probs = build(case)
        n_halo = 4
    elif case == "ell_wild_smacs":
        probs = ce.get_elliptical(case)
        n_halo = 5
    elif case in ("ell_members_p6", "ell_members_p6b", "ell_wild_smacs_p6"):
        probs = C6.build(case)
        n_halo = 5
    else:
        raise ValueError(case)
    seen = set()
    allb, allra = [], []
    for p in probs:
        k = id(p.lensmap.raw_tracer)
        if k in seen:
            continue
        seen.add(k)
        b, ra = member_b0(p.lensmap.raw_tracer, n_halo)
        allb.append(b)
        allra.append(ra)
        out["per_model"].append(
            {
                "label": p.label.rsplit("/", 1)[0],
                "n": len(b),
                "median": float(np.median(b)),
                "max": float(b.max()),
                "sum": float(b.sum()),
                "core_median": float(np.median(ra)),
            }
        )
    B = np.concatenate(allb)
    out.update(
        models=len(allb),
        members=len(B),
        b0_median=float(np.median(B)),
        b0_p90=float(np.percentile(B, 90)),
        b0_max=float(B.max()),
        sum_median=float(np.median([m["sum"] for m in out["per_model"]])),
        sum_max=float(max(m["sum"] for m in out["per_model"])),
        model_max_median=float(np.median([m["max"] for m in out["per_model"]])),
        core_median=float(np.median(np.concatenate(allra))),
    )
    return out


if __name__ == "__main__":
    import sys

    for c in sys.argv[1:]:
        s = b0_stats(c)
        print(json.dumps({k: v for k, v in s.items() if k != "per_model"}))
