"""Phase 8 (2026-12-02): test sets with ELLIPTICAL NFW haloes. Defined and frozen before any solver result was looked at.

Priors: the cluster workspace (autolens_workspace/scripts/cluster/mass_parameterizations_pyautolens.py: NFW halo with
ell_comps U(-0.5, 0.5)^2, kappa_s U(0.05, 0.5), scale_radius U(10, 60)"; main galaxies IsothermalSph b U(0, 3)"; scaling
galaxies zero-core dPIEMassB0Sph b0 = b_BCG L^0.5, rs = 5" L^0.7) for nfwe_open_fold; NFW by mass and Ludlow concentration
(al.mp.NFWMCRLudlow, z_l 0.3, normalised at z_s 3.0) for the cluster sets; the real Abell 2744 catalogue and the Lenstool
priors of cases_phase7 for nfwe_real_a2744 (haloes replaced by elliptical NFWs). Every model has a single lens plane.

Sets (2 sources per model; tuning half = even model index, validation half = odd, fixed here):
  nfwe_cluster     32 models: one elliptical NFWMCRLudlow halo (M200 log-U(2e14, 2e15) M_sun, q U(0.4, 0.95)), a cored
                   elliptical dPIEMassB0 BCG (ra U(0.1, 1)", rs U(20, 80)", b0 U(1, 4)", q U(0.5, 0.9)) offset U(0, 1)"
                   from the halo centre, 20..60 elliptical cored dPIEMassB0 members (ra 0.03", q U(0.5, 1), within 40" of
                   the BCG, L log-U(0.01, 1), b0 = b0* L^0.5, b0* U(0.4, 1.6)", rs = rs* L^0.5, rs* U(5, 30)"), shear
                   |gamma| U(0, 0.08). Sources z 1.5 (theta in r < 30") and z 3.0 (r < 20").
  nfwe_merger      32 models: two NFWMCRLudlow haloes (M200 log-U(3e14, 1e15) each, q U(0.4, 0.95)) 20..60" apart, a BCG
                   on each (offset U(0, 1)"), 30..60 members within 50" of the midpoint, shear. Sources r < 40" / 25".
  nfwe_real_a2744  32 models: cases_phase7's real_a2744_ell draws (seed 9901 sequence, same BCGs, 188 members, core
                   0.15 kpc) with the two Lenstool halo dPIEs replaced by NFWMCRLudlow haloes at the same centres and
                   shapes (q from the Lenstool ellipticity: q^2 = (1 - e)/(1 + e)): H1 M200 log-U(1e15, 3e15), H2 M200
                   log-U(1e14, 6e14). Sources as real_a2744_ell (z 1.5 r < 30"; z 3.0 r < 15").
  nfwe_galaxy      32 models: galaxy-scale elliptical NFW (kappa_s U(0.05, 0.3), r_s U(5, 30)", q U(0.4, 0.95)) + stars
                   (models with (m // 2) even: Isothermal b U(0.5, 1.5)", q U(0.5, 0.95); odd: cored dPIEMassB0 ra U(0.02,
                   0.2)", rs U(3, 10)", b0 U(0.8, 2)") + shear U(-0.05, 0.05); z_l 0.5, z_s 1.0; sources theta in r < 2".
  nfwe_pure        32 models: galaxy-scale elliptical NFW alone (m % 4 in {0, 1}) or with shear (2, 3): kappa_s U(0.15,
                   0.4), r_s U(5, 20)", q U(0.3, 1.0); source s0 at the centre's source position + offset (0, 1e-6, 1e-3,
                   0.01, 0.1" cycling with m, random direction; offset 0 = the root exactly on the centre), s1 theta in
                   r < 2".
  nfwe_open_fold   32 models: the workspace's NFW priors (above; q down to 0.17, about a tenth below 0.2: those must be
                   REFUSED; the 32 draws gave none, so models m28..m31 have q forced to 0.12, 0.15, 0.18, 0.199 in the drawn direction,
                   decided before any solver result on the set), NFW centre U(-2, 2)", 2 main IsothermalSph (b U(0, 3)", within 15"), 1 extra IsothermalSph
                   (b U(0, 1)", within 25"), 20 scaling zero-core dPIEMassB0Sph (b0 = b_main1 L^0.5, rs = 5 L^0.7, L log-U(0.01,
                   1), within 40"), shear U(-0.1, 0.1); sources theta in r < 30" (z 1.5) and beta uniform in r < 10" (z 3.0).
Cluster fields: 100" at (0, 0), start scale 2", oracle box +-60" h 0.1. Galaxy fields: 7" at (0, 0), scale 0.4", box +-4"
h 0.02. The recorded nfwe_real_a2744 results converted the halo masses with Planck15; since 2026-12-25 PyAutoGalaxy converts
them with the tracer's cosmology (that of cases_phase7), which moves these haloes by well under a per cent. Betas are frozen at first build in results/phase8/<set>__sources.json (cases_phase7.load's rule).
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import json
import math
import os
import subprocess

import numpy as np

import autolens as al
import cases as cs
from cases import Problem, LensMap, DeflectionCache

OUT = cs.RESULTS / "phase8"
CL_FIELD = {"origin": (0.0, 0.0), "size": 100.0}
CL_ORACLE = {"box": (-60.0, 60.0, -60.0, 60.0), "h": 0.1}
GAL_FIELD = {"origin": (0.0, 0.0), "size": 7.0}
GAL_ORACLE = {"box": (-4.0, 4.0, -4.0, 4.0), "h": 0.02}
SEEDS = {
    "nfwe_cluster": 8801,
    "nfwe_merger": 8802,
    "nfwe_real_a2744": 9901,
    "nfwe_galaxy": 8804,
    "nfwe_pure": 8805,
    "nfwe_open_fold": 8806,
}
SETS = tuple(SEEDS)
SCALE = {s: (0.4 if s in ("nfwe_galaxy", "nfwe_pure") else 2.0) for s in SETS}
N_MODELS = 32
Z_L, Z_REF = 0.3, 3.0
PURE_OFFSETS = (0.0, 1e-6, 1e-3, 0.01, 0.1)


def ell_from_q(q, ang):
    f = (1 - q) / (1 + q)
    return (f * math.sin(2 * math.radians(ang)), f * math.cos(2 * math.radians(ang)))


def half_of(label):
    m = int(label.split("/")[1][1:3])
    return "tune" if m % 2 == 0 else "val"


def _disc(rng, r):
    rr = r * math.sqrt(rng.uniform())
    t = rng.uniform(0, 2 * np.pi)
    return np.array([rr * math.sin(t), rr * math.cos(t)])


def _halo(rng, centre, lo, hi, qlo=0.4, qhi=0.95, z_l=Z_L):
    m200 = float(10 ** rng.uniform(math.log10(lo), math.log10(hi)))
    q = float(rng.uniform(qlo, qhi))
    return al.mp.NFWMCRLudlow(
        centre=tuple(float(v) for v in centre),
        ell_comps=ell_from_q(q, rng.uniform(0, 180)),
        mass_at_200=m200,
        redshift_object=z_l,
        redshift_source=Z_REF,
    ), {"M200": m200, "q": q}


def _members(rng, n, centre, rad):
    out = []
    b0s, rss = float(rng.uniform(0.4, 1.6)), float(rng.uniform(5, 30))
    for _ in range(n):
        L = float(10 ** rng.uniform(-2, 0))
        out.append(
            al.mp.dPIEMassB0(
                centre=tuple(float(v) for v in centre + _disc(rng, rad)),
                ell_comps=ell_from_q(rng.uniform(0.5, 1.0), rng.uniform(0, 180)),
                ra=0.03,
                rs=rss * L**0.5,
                b0=b0s * L**0.5,
            )
        )
    return out


def _bcg(rng, centre):
    return al.mp.dPIEMassB0(
        centre=tuple(float(v) for v in centre + _disc(rng, 1.0)),
        ell_comps=ell_from_q(rng.uniform(0.5, 0.9), rng.uniform(0, 180)),
        ra=float(rng.uniform(0.1, 1.0)),
        rs=float(rng.uniform(20, 80)),
        b0=float(rng.uniform(1, 4)),
    )


def _shear(rng, g):
    return al.mp.ExternalShear(gamma_1=float(rng.uniform(-g, g)), gamma_2=float(rng.uniform(-g, g)))


def _tracer(profs, zs, z_l=Z_L):
    return al.Tracer(
        galaxies=[al.Galaxy(redshift=z_l, mass=p) for p in profs]
        + [al.Galaxy(redshift=z) for z in zs],
        cosmology=al.cosmo.Planck15(),  # the default when the sets were frozen
    )


def _problems(case, m, tracer, srcs, field, oracle, meta):
    dc = DeflectionCache(max_entries=8)
    out = []
    for name, z, beta, extra in srcs:
        label = f"{case}/m{m:02d}/{name}"
        out.append(
            Problem(
                case,
                label,
                LensMap(tracer, z, cache=dc, name=label),
                np.asarray(beta, float),
                field,
                label,
                dict(oracle),
                dict(meta, source=name, redshift=z, draw=f"m{m:02d}", half=half_of(label), **extra),
            )
        )
    return out


def _img_src(tracer, specs):
    out = []
    for name, z, th in specs:
        out.append((name, z, LensMap(tracer, z).beta(th[None])[0], {"theta_planted": th.tolist()}))
    return out


def build(case):
    rng = np.random.default_rng(SEEDS[case])
    probs = []
    if case == "nfwe_cluster":
        for m in range(N_MODELS):
            h, hm = _halo(rng, rng.uniform(-3, 3, 2), 2e14, 2e15)
            c = np.asarray(h.centre)
            n = int(rng.integers(20, 61))
            profs = (
                [h, _bcg(rng, c)] + _members(rng, n, c, 40.0) + [_shear(rng, 0.08 / math.sqrt(2))]
            )
            tr = _tracer(profs, (1.5, 3.0))
            srcs = _img_src(
                tr, [("s0", 1.5, c + _disc(rng, 30.0)), ("s1", 3.0, c + _disc(rng, 20.0))]
            )
            probs += _problems(
                case, m, tr, srcs, CL_FIELD, CL_ORACLE, dict(hm, scale="cluster", n_members=n)
            )
    elif case == "nfwe_merger":
        for m in range(N_MODELS):
            d = float(rng.uniform(20, 60))
            t = rng.uniform(0, np.pi)
            u = np.array([math.sin(t), math.cos(t)]) * d / 2
            mid = rng.uniform(-3, 3, 2)
            h1, m1 = _halo(rng, mid + u, 3e14, 1e15)
            h2, m2 = _halo(rng, mid - u, 3e14, 1e15)
            n = int(rng.integers(30, 61))
            profs = (
                [h1, h2, _bcg(rng, mid + u), _bcg(rng, mid - u)]
                + _members(rng, n, mid, 50.0)
                + [_shear(rng, 0.08 / math.sqrt(2))]
            )
            tr = _tracer(profs, (1.5, 3.0))
            srcs = _img_src(
                tr, [("s0", 1.5, mid + _disc(rng, 40.0)), ("s1", 3.0, mid + _disc(rng, 25.0))]
            )
            probs += _problems(
                case,
                m,
                tr,
                srcs,
                CL_FIELD,
                CL_ORACLE,
                dict(
                    scale="cluster",
                    n_members=n,
                    separation=d,
                    M200_1=m1["M200"],
                    M200_2=m2["M200"],
                    q1=m1["q"],
                    q2=m2["q"],
                ),
            )
    elif case == "nfwe_real_a2744":
        import cases_phase7 as C7

        cat = C7.catalogue()
        kpc = C7.kpc_per_arcsec()
        for m in range(N_MODELS):
            d = C7.draw(rng)  # the real_a2744_ell draw sequence (seed 9901)
            tracer7, meta = C7.model(d, len(cat["L"]), 0.15, cat)
            th = [
                (name, z, C7._disc(rng, r)) for name, z, r in (("s0", 1.5, 30.0), ("s1", 3.0, 15.0))
            ]
            hr = np.random.default_rng(99010 + m)  # the NFW draws (masses) on their own stream
            c2 = C7.BCG2 - C7.BCG1
            profs7 = [g.mass for g in tracer7.galaxies if g.redshift < 1.0]
            halos = []
            for hd, cen, lo, hi in (
                (d["H1"], (d["H1"]["dy"], d["H1"]["dx"]), 1e15, 3e15),
                (d["H2"], (c2[0] + d["H2"]["dy"], c2[1] + d["H2"]["dx"]), 1e14, 6e14),
            ):
                q = math.sqrt((1 - hd["e"]) / (1 + hd["e"]))
                m200 = float(10 ** hr.uniform(math.log10(lo), math.log10(hi)))
                # Lenstool angle_pos is measured from the x axis; the library dPIEMass converts it to ell_comps the same
                # way, so reuse the dPIE's own ell_comps direction with the NFW axis ratio
                e1, e2 = (float(v) for v in profs7[len(halos)].ell_comps)
                ang = 0.5 * math.degrees(math.atan2(e1, e2))
                halos.append(
                    al.mp.NFWMCRLudlow(
                        centre=tuple(float(v) for v in cen),
                        ell_comps=ell_from_q(q, ang),
                        mass_at_200=m200,
                        redshift_object=C7.Z_L,
                        redshift_source=C7.Z_REF,
                    )
                )
            profs = halos + profs7[2:]
            cosmo = al.cosmo.FlatLambdaCDM(H0=C7.H0, Om0=C7.OM0, m_nu=0.0)
            tr = al.Tracer(
                galaxies=[al.Galaxy(redshift=C7.Z_L, mass=p) for p in profs]
                + [al.Galaxy(redshift=1.5), al.Galaxy(redshift=3.0)],
                cosmology=cosmo,
            )
            srcs = _img_src(tr, th)
            probs += _problems(
                case,
                m,
                tr,
                srcs,
                CL_FIELD,
                CL_ORACLE,
                dict(
                    scale="cluster",
                    n_members=len(cat["L"]),
                    M200_H1=float(halos[0].mass_at_200),
                    M200_H2=float(halos[1].mass_at_200),
                ),
            )
    elif case == "nfwe_galaxy":
        for m in range(N_MODELS):
            q = float(rng.uniform(0.4, 0.95))
            nfw = al.mp.NFW(
                centre=tuple(rng.uniform(-0.05, 0.05, 2)),
                ell_comps=ell_from_q(q, rng.uniform(0, 180)),
                kappa_s=float(rng.uniform(0.05, 0.3)),
                scale_radius=float(rng.uniform(5, 30)),
            )
            if (m // 2) % 2 == 0:
                star = al.mp.Isothermal(
                    centre=nfw.centre,
                    ell_comps=ell_from_q(rng.uniform(0.5, 0.95), rng.uniform(0, 180)),
                    einstein_radius=float(rng.uniform(0.5, 1.5)),
                )
            else:
                star = al.mp.dPIEMassB0(
                    centre=nfw.centre,
                    ell_comps=ell_from_q(rng.uniform(0.5, 0.95), rng.uniform(0, 180)),
                    ra=float(rng.uniform(0.02, 0.2)),
                    rs=float(rng.uniform(3, 10)),
                    b0=float(rng.uniform(0.8, 2.0)),
                )
            profs = [nfw, star, _shear(rng, 0.05)]
            tr = _tracer(profs, (1.0,), z_l=0.5)
            srcs = _img_src(tr, [("s0", 1.0, _disc(rng, 2.0)), ("s1", 1.0, _disc(rng, 2.0))])
            probs += _problems(
                case,
                m,
                tr,
                srcs,
                GAL_FIELD,
                GAL_ORACLE,
                dict(scale="galaxy", q=q, stars=type(star).__name__),
            )
    elif case == "nfwe_pure":
        for m in range(N_MODELS):
            q = float(rng.uniform(0.3, 1.0))
            nfw = al.mp.NFW(
                centre=tuple(rng.uniform(-0.3, 0.3, 2)),
                ell_comps=ell_from_q(q, rng.uniform(0, 180)),
                kappa_s=float(rng.uniform(0.15, 0.4)),
                scale_radius=float(rng.uniform(5, 20)),
            )
            profs = [nfw] + ([_shear(rng, 0.05)] if m % 4 >= 2 else [])
            tr = _tracer(profs, (1.0,), z_l=0.5)
            c = np.asarray(nfw.centre, float)
            bc = LensMap(tr, 1.0).beta(c[None])[0]
            off = PURE_OFFSETS[m % len(PURE_OFFSETS)]
            t = rng.uniform(0, 2 * np.pi)
            b0 = bc + off * np.array([math.sin(t), math.cos(t)])
            th1 = _disc(rng, 2.0)
            srcs = [
                ("s0", 1.0, b0, {"centre_offset": off}),
                ("s1", 1.0, LensMap(tr, 1.0).beta(th1[None])[0], {"theta_planted": th1.tolist()}),
            ]
            probs += _problems(
                case,
                m,
                tr,
                srcs,
                GAL_FIELD,
                GAL_ORACLE,
                dict(scale="galaxy", q=q, shear=m % 4 >= 2),
            )
    elif case == "nfwe_open_fold":
        for m in range(N_MODELS):
            ec = rng.uniform(-0.5, 0.5, 2)
            if (
                m >= N_MODELS - 4
            ):  # 2026-12-02: the 32 draws had none below q 0.2; force four (same direction)
                qf = (0.12, 0.15, 0.18, 0.199)[m - (N_MODELS - 4)]
                ec = ec / math.hypot(*ec) * (1 - qf) / (1 + qf)
            nfw = al.mp.NFW(
                centre=tuple(rng.uniform(-2, 2, 2)),
                ell_comps=(float(ec[0]), float(ec[1])),
                kappa_s=float(rng.uniform(0.05, 0.5)),
                scale_radius=float(rng.uniform(10, 60)),
            )
            mains = [
                al.mp.IsothermalSph(
                    centre=tuple(_disc(rng, 15.0)), einstein_radius=float(rng.uniform(0, 3))
                )
                for _ in range(2)
            ]
            extra = al.mp.IsothermalSph(
                centre=tuple(_disc(rng, 25.0)), einstein_radius=float(rng.uniform(0, 1))
            )
            sc = []
            for _ in range(20):
                L = float(10 ** rng.uniform(-2, 0))
                sc.append(
                    al.mp.dPIEMassB0Sph(
                        centre=tuple(_disc(rng, 40.0)),
                        ra=0.0,
                        rs=5.0 * L**0.7,
                        b0=max(float(mains[0].einstein_radius), 1e-3) * L**0.5,
                    )
                )
            profs = [nfw] + mains + [extra] + sc + [_shear(rng, 0.1)]
            tr = _tracer(profs, (1.5, 3.0))
            th = _disc(rng, 30.0)
            srcs = [
                ("s0", 1.5, LensMap(tr, 1.5).beta(th[None])[0], {"theta_planted": th.tolist()}),
                ("s1", 3.0, _disc(rng, 10.0), {}),
            ]
            eps = float(math.hypot(*ec))
            probs += _problems(
                case,
                m,
                tr,
                srcs,
                CL_FIELD,
                CL_ORACLE,
                dict(scale="cluster", q=(1 - eps) / (1 + eps)),
            )
    else:
        raise ValueError(case)
    return probs


def load(case):
    """Problems with betas frozen at first build (results/phase8/<case>__sources.json); refuses a different set."""
    probs = build(case)
    f = _paths.SOURCES / "phase8" / f"{case}__sources.json"  # was results/phase8/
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


def stable_problems(probs):
    """Copies of the problems on the STABLE tracer (elliptical NFW and dPIE through nfw_elliptical / pie_elliptical
    kernels), for the oracle and the NumPy truth; same labels, betas and truth keys."""
    import copy
    import nfw_elliptical_bounds as NB

    out, cache = [], {}
    for p in probs:
        k = id(p.lensmap.raw_tracer)
        if k not in cache:
            cache[k] = NB.stable_tracer_x(p.lensmap.raw_tracer)
        q = copy.copy(p)
        q.lensmap = LensMap(cache[k], p.lensmap.source_redshift, name=p.label + "/stable")
        out.append(q)
    return out


if __name__ == "__main__":
    import sys

    for c in sys.argv[1:]:
        ps = load(c)
        print(c, len(ps), "problems")
