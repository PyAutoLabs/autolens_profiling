"""Problem registry: ``get_problems(case, **options) -> list[Problem]``.

A problem is one (lens map, source-plane position, field) the solver is run on, plus the key
of its oracle truth in results/truth/<case>.json.

Cases
-----
galaxy           Isothermal (theta_E 1.6", ell_comps (0.1, 0.05)) + external shear (0.05, -0.03),
                 z 0.5 -> 1.0. Sources uniform (seeded) in a disc of radius 1.1 x the largest
                 caustic / cut radius. Field 7" (+-3.5"). Oracle box +-4", h 0.02.
                 Stratified so quads occur: even-numbered sources uniform in a disc of 1.1 x the
                 tangential caustic radius, odd-numbered in a disc of 1.1 x the larger of the
                 tangential caustic and cut radii (a single disc covering both gives ~0 quads).
galaxy_subhalo   As galaxy plus one subhalo per problem, alternating IsothermalSph and zero-core
                 dPIEMassB0Sph (rs 0.5"), theta_E U(0.02, 0.1)". It is placed U(0, 0.15)" from one
                 of the macro model's images of that source (found with the library solver at
                 0.05", placement only, never truth), i.e. near the Einstein ring where it matters.
simple           autolens_profiling ``simple`` (2 main dPIEMassB0Sph + 10 scaling + NFW, 13 profiles):
                 truth + n prior draws (seed 436) + n stress draws (seed 2436), both sources. The
                 model is ``_datasets.simple_model``; the dataset folder in autolens_profiling is a
                 legacy cache (no scaling_galaxies.csv) so ``load_case('simple')`` raises: the member
                 table is the simulator's constants and the observed positions (used only to
                 back-trace prior/stress betas, the sweep's convention) are read from the October
                 sweep JSON, so draws and betas equal the sweep's. Field 100" at (0, 0).
viz_cluster      ``_datasets.load_case('viz_cluster')``: truth + n prior draws (seed 436), both
                 sources. Field 100" at (0, 0). NB this truth is the autolens_visualization cluster
                 model, the tracer the 2026-11-28 diagnostics called "simple".
pandora          Abell 2744 quick-fit max-likelihood model (191 profiles): the 7 families at their
                 solved source centres + k random sources per family redshift drawn uniformly in the
                 source-plane box the families occupy (seed 7). Field 120" at (0, 0).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Path roots: _paths.py (autolens_profiling); the research project's PROJECT / PSR_* defaults are replaced there.
import _paths  # noqa: E402

HERE = _paths.HERE
RESULTS = _paths.RESULTS
_PROF_ROOT = _paths.ROOT
PROFILING_DIR = _paths.IMAGE_PLANE
PANDORA_DIR = _paths.PANDORA_DIR
A2744_DATASET = _paths.A2744_DATASET
SWEEP_JSON = _paths.SWEEP_JSON


def galaxy_head():
    """Short PyAutoGalaxy commit for provenance (_paths.galaxy_head: git, else $PSR_GALAXY_COMMIT)."""
    return _paths.galaxy_head()


import autolens as al  # noqa: E402

from lensmap import LensMap, DeflectionCache  # noqa: E402

GALAXY_FIELD = {"origin": (0.0, 0.0), "size": 7.0}
GALAXY_ORACLE = {"box": (-4.0, 4.0, -4.0, 4.0), "h": 0.02}
PANDORA_FIELD = {"origin": (0.0, 0.0), "size": 120.0}
PANDORA_ORACLE_HALF = 62.0
PANDORA_ORACLE_H = (
    0.2  # timed 2026-11-28: 70-90 s per problem at box +-62 (h 0.1 would exceed ~2 min)
)

# autolens_profiling scripts/misc/simulators/cluster.py member table (the simple truth's constants)
SIMPLE_SCALING_CENTRES = [
    (5.5, -6.5),
    (-7.5, 3.0),
    (12.0, -5.0),
    (-4.0, -9.0),
    (3.0, 13.0),
    (-14.0, 4.0),
    (15.0, 9.0),
    (-9.0, -12.0),
    (8.5, 5.5),
    (-6.5, 11.0),
]
SIMPLE_SCALING_LUMINOSITIES = [0.40, 0.32, 0.25, 0.20, 0.16, 0.13, 0.10, 0.08, 0.06, 0.05]
SIMPLE_PRIOR_SEED, SIMPLE_STRESS_SEED = 436, 2436
VIZ_PRIOR_SEED = 436


@dataclass
class Problem:
    case: str
    label: str
    lensmap: LensMap
    beta: np.ndarray
    field: dict
    truth_key: str
    oracle: dict  # {"box": (y0, y1, x0, x1), "h": float}
    meta: dict = field(default_factory=dict)

    def as_tuple(self):
        return self.label, self.lensmap, self.beta, self.field, self.truth_key


# ----------------------------------------------------------------------------- galaxy
def _galaxy_lenses(subhalo=None):
    mass = al.mp.Isothermal(centre=(0.0, 0.0), ell_comps=(0.1, 0.05), einstein_radius=1.6)
    shear = al.mp.ExternalShear(gamma_1=0.05, gamma_2=-0.03)
    gals = [al.Galaxy(redshift=0.5, mass=mass, shear=shear)]
    if subhalo is not None:
        gals.append(al.Galaxy(redshift=0.5, subhalo=subhalo))
    return gals + [al.Galaxy(redshift=1.0)]


def _caustic_radius(lm: LensMap) -> float:
    ys = np.arange(-3.5, 3.5 + 1e-9, 0.01)
    yy, xx = np.meshgrid(ys, ys, indexing="ij")
    pts = np.stack([yy.ravel(), xx.ravel()], axis=1)
    J = lm.jacobian(pts)
    det = (J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]).reshape(yy.shape)
    s = np.sign(det)
    edge = np.zeros_like(s, dtype=bool)
    edge[:-1] |= s[:-1] != s[1:]
    edge[:, :-1] |= s[:, :-1] != s[:, 1:]
    finite = np.isfinite(det).ravel() & (
        np.hypot(pts[:, 0], pts[:, 1]) > 0.05
    )  # skip the singular centre
    crit = pts[edge.ravel() & finite]
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    cut = 1e-3 * np.stack([np.sin(ang), np.cos(ang)], axis=1)  # image of the centre: the cut
    bt, bc = lm.beta(crit), lm.beta(cut)
    return float(np.hypot(bt[:, 0], bt[:, 1]).max()), float(np.hypot(bc[:, 0], bc[:, 1]).max())


def galaxy_problems(n=60, seed=1, subhalo=False):
    case = "galaxy_subhalo" if subhalo else "galaxy"
    macro = al.Tracer(galaxies=_galaxy_lenses())
    r_tan, r_cut = _caustic_radius(LensMap(macro, 1.0))
    rng = np.random.default_rng(seed)
    u = rng.uniform(size=(n, 2))  # row per source: the first m sources do not depend on n
    # even sources: disc covering the tangential caustic (quads); odd: disc covering every caustic and the cut
    radius = np.where(np.arange(n) % 2 == 0, 1.1 * r_tan, 1.1 * max(r_tan, r_cut))
    r = radius * np.sqrt(u[:, 0])
    a = 2 * np.pi * u[:, 1]
    betas = np.stack([r * np.sin(a), r * np.cos(a)], axis=1)
    probs = []
    srng = np.random.default_rng(seed + 100)
    if subhalo:
        import solver_proto as sp

        place_cfg = sp.SolverConfig(scale=0.05)
    for i, b in enumerate(betas):
        meta = {
            "source_disc_radius": float(radius[i]),
            "tangential_caustic_radius": r_tan,
            "cut_radius": r_cut,
        }
        tracer = macro
        if subhalo:
            imgs = sp.solve(LensMap(macro, 1.0), b, GALAXY_FIELD, place_cfg)["images"]
            if len(imgs):
                host = imgs[srng.integers(len(imgs))]
            else:
                t = srng.uniform(0, 2 * np.pi)
                host = 1.6 * np.array([np.sin(t), np.cos(t)])
            d, t = srng.uniform(0, 0.15), srng.uniform(0, 2 * np.pi)
            centre = (float(host[0] + d * np.sin(t)), float(host[1] + d * np.cos(t)))
            theta_e = float(srng.uniform(0.02, 0.1))
            if i % 2 == 0:
                sub = al.mp.IsothermalSph(centre=centre, einstein_radius=theta_e)
            else:
                sub = al.mp.dPIEMassB0Sph(centre=centre, ra=0.0, rs=0.5, b0=theta_e)
            tracer = al.Tracer(galaxies=_galaxy_lenses(sub))
            meta.update(
                subhalo_class=type(sub).__name__,
                subhalo_centre=list(centre),
                subhalo_theta_e=theta_e,
                subhalo_host_image=[float(host[0]), float(host[1])],
            )
        label = f"{case}/src{i:03d}"
        probs.append(
            Problem(
                case,
                label,
                LensMap(tracer, 1.0, name=label),
                np.asarray(b, float),
                GALAXY_FIELD,
                label,
                dict(GALAXY_ORACLE),
                meta,
            )
        )
    return probs


# ----------------------------------------------------------------------------- clusters
def _sweep_inputs():
    """Observed positions + reference/draw vectors of the October simple sweep (small cached extract)."""
    cache = RESULTS / "truth" / "simple_sweep_inputs.json"
    if cache.exists():
        return json.loads(cache.read_text())
    d = json.loads(SWEEP_JSON.read_text())
    out = {
        "source": str(SWEEP_JSON),
        "observed_positions": [s["observed_positions"] for s in d["sources"]],
        "source_redshifts": [s["redshift"] for s in d["sources"]],
        "reference_vector": d["reference"]["vector"],
        "vectors": d["draws"]["vectors"],
        "set_per_draw": d["draws"]["set_per_draw"],
        "oracle_box": d["oracle"]["box"],
        "oracle_h": d["oracle"]["h"],
        "per_draw": [
            {
                "betas": p["betas"],
                "roots": [
                    [
                        {
                            "position": r["position"],
                            "magnification": r["magnification"],
                            "accepted": r["accepted"],
                        }
                        for r in s["roots"]
                    ]
                    for s in p["sources"]
                ],
            }
            for p in d["oracle"]["per_draw"]
        ],
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def simple_case():
    import _datasets_72939f36 as ds

    inp = _sweep_inputs()
    table = SimpleNamespace(
        centres=SIMPLE_SCALING_CENTRES, luminosities=SIMPLE_SCALING_LUMINOSITIES
    )
    redshifts = [float(z) for z in inp["source_redshifts"]]
    model = ds.simple_model(table, max(redshifts))
    case = ds.ClusterCase(
        name="simple",
        model=model,
        source_names=["point_0", "point_1"],
        source_redshifts=redshifts,
        observed_positions=[np.atleast_2d(np.asarray(p, float)) for p in inp["observed_positions"]],
        position_sigma=0.005,
        production=ds.SIMPLE_PRODUCTION,
        oracle_box=(-60.0, 60.0, -60.0, 60.0),
        oracle_h=0.1,
        reference_vector=np.asarray(model.physical_values_from_prior_medians, float),
        reference_label="simulator truth (prior medians)",
        reference_available=True,
        provenance={"observed_positions": inp["source"]},
        fixed_galaxies=[al.Galaxy(redshift=z) for z in redshifts],
        truth_betas=np.asarray(ds.SIMPLE_TRUTH_SOURCE_CENTRES, float),
        draw_kind="prior",
        held_paths={"galaxies.host_halo.dark.mass_at_200": ds.SIMPLE_NFW_MASS},
    )
    case.reference_vector[case.paths.index("galaxies.host_halo.dark.mass_at_200")] = (
        ds.SIMPLE_NFW_MASS
    )
    return case


def _cluster_field(case):
    prod = case.production
    return {"origin": (0.0, 0.0), "size": float(prod["shape_native"][0] * prod["pixel_scale"])}


def cluster_problems(name, n=20, n_stress=None, cache=True):
    import _datasets_72939f36 as ds

    if name == "simple":
        case = simple_case()
        prior = case.draws(n, SIMPLE_PRIOR_SEED)
        ns = n if n_stress is None else n_stress
        stress = (
            case.stress_draws(ns, SIMPLE_STRESS_SEED)[0] if ns > 0 else np.zeros((0, len(prior[0])))
        )
    else:
        case = ds.load_case("viz_cluster")
        prior = case.draws(n, VIZ_PRIOR_SEED)
        stress = np.zeros((0, len(case.reference_vector)))
    draws = [("truth" if i == 0 else f"prior{i:02d}", v, i) for i, v in enumerate(prior)]
    draws += [(f"stress{j:02d}", v, -1) for j, v in enumerate(stress)]
    fld = _cluster_field(case)
    oracle = {"box": tuple(case.oracle_box), "h": float(case.oracle_h)}
    probs = []
    for tag, vec, bidx in draws:
        tracer = case.tracer_from_vector(vec)
        betas = case.betas(vec, bidx)
        dc = DeflectionCache(max_entries=8) if cache else None
        for k, (src, z) in enumerate(zip(case.source_names, case.source_redshifts)):
            label = f"{name}/{tag}/{src}"
            lm = LensMap(tracer, z, cache=dc, name=label)
            probs.append(
                Problem(
                    name,
                    label,
                    lm,
                    np.asarray(betas[k], float),
                    fld,
                    label,
                    dict(oracle),
                    {
                        "draw": tag,
                        "source": src,
                        "redshift": z,
                        "vector": [float(x) for x in vec],
                        "set": tag.rstrip("0123456789"),
                    },
                )
            )
    return probs


# ----------------------------------------------------------------------------- pandora
def pandora_tracer_and_families():
    if str(PANDORA_DIR) not in sys.path:
        sys.path.insert(0, str(PANDORA_DIR))
    import pandora_model as pm
    import grid_lib as gl

    pm.dataset_path = A2744_DATASET
    dataset_list, _ = pm.build()
    lens_tracer = al.from_json(str(PANDORA_DIR / "pandora_maxlike_tracer.json"))
    lenses = [g for g in lens_tracer.galaxies if g.redshift < 0.5]
    sources = [
        al.Galaxy(redshift=d.redshift, **{d.name: al.ps.PointSolved()}) for d in dataset_list
    ]
    tracer = al.Tracer(galaxies=lenses + sources)
    fams = []
    for d in dataset_list:
        c = gl.solved_centre(d, tracer)
        pos = al.Grid2DIrregular(np.atleast_2d(np.asarray(d.positions)))
        idx = tracer.plane_index_via_redshift_from(redshift=d.redshift)
        traced = np.asarray(tracer.traced_grid_2d_list_from(grid=pos)[idx])
        fams.append(
            dict(
                name=d.name,
                centre=np.asarray(c, float),
                redshift=float(d.redshift),
                traced=traced,
                observed=np.asarray(d.positions, float),
            )
        )
    return tracer, fams


def pandora_problems(k=2, seed=7, cache=True, oracle_h=None):
    tracer, fams = pandora_tracer_and_families()
    dc = DeflectionCache(max_entries=8) if cache else None
    oracle = {
        "box": (
            -PANDORA_ORACLE_HALF,
            PANDORA_ORACLE_HALF,
            -PANDORA_ORACLE_HALF,
            PANDORA_ORACLE_HALF,
        ),
        "h": float(PANDORA_ORACLE_H if oracle_h is None else oracle_h),
    }
    pts = np.concatenate([np.concatenate([f["centre"][None], f["traced"]]) for f in fams])
    lo, hi = pts.min(axis=0) - 1.0, pts.max(axis=0) + 1.0
    rng = np.random.default_rng(seed)
    probs = []
    for f in fams:
        label = f"pandora/{f['name']}"
        lm = LensMap(tracer, f["redshift"], cache=dc, share_across_planes=cache, name=label)
        probs.append(
            Problem(
                "pandora",
                label,
                lm,
                f["centre"],
                PANDORA_FIELD,
                label,
                dict(oracle),
                {
                    "family": f["name"],
                    "redshift": f["redshift"],
                    "observed": f["observed"].tolist(),
                },
            )
        )
    for f in fams:
        for j in range(k):
            b = rng.uniform(lo, hi)
            label = f"pandora/rand_{f['name']}_{j}"
            lm = LensMap(tracer, f["redshift"], cache=dc, share_across_planes=cache, name=label)
            probs.append(
                Problem(
                    "pandora",
                    label,
                    lm,
                    b,
                    PANDORA_FIELD,
                    label,
                    dict(oracle),
                    {"random": True, "redshift": f["redshift"], "box": [lo.tolist(), hi.tolist()]},
                )
            )
    return probs


# ----------------------------------------------------------------------------- registry
def get_problems(case: str, n: int | None = None, **opts) -> list[Problem]:
    """n: number of sources (galaxy), prior draws (clusters; stress draws = n_stress or n), random
    sources per family plane (pandora)."""
    if case == "galaxy":
        return galaxy_problems(60 if n is None else n, **opts)
    if case == "galaxy_subhalo":
        return galaxy_problems(60 if n is None else n, subhalo=True, **opts)
    if case in ("simple", "viz_cluster"):
        return cluster_problems(case, 20 if n is None else n, **opts)
    if case == "pandora":
        return pandora_problems(2 if n is None else n, **opts)
    raise ValueError(case)


DEFAULT_COUNTS = {"galaxy": 60, "galaxy_subhalo": 60, "simple": 20, "viz_cluster": 10, "pandora": 2}
CASES = tuple(DEFAULT_COUNTS)
