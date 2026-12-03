"""Wild prior-draw test sets (no tuning on these; they are a test). No oracle truth: scored against the
NumPy Certified solver run uncapped (run_wild.py).

    get_wild(name, n=None) -> list[cases.Problem]      (seeded, reproducible)

wild_galaxy   Isothermal (SIE) + ExternalShear, z 0.5 -> 1.0. Einstein radius U(0.5, 3)", ell_comps each
              N(0, 0.3) redrawn until the axis ratio >= 0.2, shear components U(-0.2, 0.2), centre U(-0.3, 0.3)".
              500 models + 100 near-ring models (|ell_comps|, |shear components| < 1e-3, drawn U(-7e-4, 7e-4)
              per component). 2 sources per model: src0 uniform in the disc of 1.5 theta_E about the lens
              centre; src1 by image-plane sampling, theta uniform in that disc, beta = beta(theta).
              Field 12" (+-6") so images of the largest, most sheared lenses stay inside.
wild_cluster  The 13-profile ``simple`` cluster model (cases.simple_case: 2 dPIEMassB0Sph main lenses with
              free centre / ra / rs / b0, 10 scaling members on a shared b0_ref, NFWMCRLudlowSph host with
              free centre, mass_at_200 held as in the prior family). Every free parameter is drawn from a
              Gaussian 20x broader than its 1 % prior: sigma = 20 max(1 % |mean|, floor), floor 0.01 (0.001
              for b0_ref); ra, rs, b0 and b0_ref are redrawn until positive and ra < rs. 200 models; both
              sources at the back-traced centroid of the truth images (ClusterCase.betas). Field 100".
wild_pandora  The start_here.py Abell 2744 model (scratch pandora_model.build with dataset_path patched, as
              cases.py does): its own priors on the 6 free parameters (two main-lens sigma U(50, 600) and
              r_cut U(2, 40), host mass_at_200 LogU(10^14.5, 10^16), scaling sigma_ref U(0, 300)), drawn
              from the unit cube (seed 7801). 100 models x 7 families; source = back-traced centroid of
              the family's observed images through the drawn model. Field 120".
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import math
import sys

import numpy as np

import cases as cs
from cases import Problem, LensMap

import autolens as al

GAL_FIELD = {"origin": (0.0, 0.0), "size": 12.0}
SEEDS = {
    "wild_galaxy": 7601,
    "wild_cluster": 7701,
    "wild_pandora": 7801,
    # phase 4 (2026-11-29): FRESH sets, new seeds, same priors and generators, nobody had looked at them before
    # the phase-4 configuration was written down (results/_progress_certified_jax.md)
    "wild_galaxy_p4": 8601,
    "wild_cluster_p4": 8701,
    "wild_pandora_p4": 8801,
}
FRESH = {
    "wild_galaxy_p4": dict(n=250, n_ring=50),  # 600 problems
    "wild_cluster_p4": dict(n=100),  # 200 problems
    "wild_pandora_p4": dict(n=50),
}  # 350 problems


def _sie_shear(rng, near_ring=False):
    theta_e = float(rng.uniform(0.5, 3.0))
    centre = tuple(float(v) for v in rng.uniform(-0.3, 0.3, 2))
    if near_ring:
        ell = tuple(float(v) for v in rng.uniform(-7e-4, 7e-4, 2))
        sh = tuple(float(v) for v in rng.uniform(-7e-4, 7e-4, 2))
    else:
        while True:
            e = rng.normal(0.0, 0.3, 2)
            fac = math.hypot(*e)
            if (1 - fac) / (1 + fac) >= 0.2:
                break
        ell = (float(e[0]), float(e[1]))
        sh = tuple(float(v) for v in rng.uniform(-0.2, 0.2, 2))
    mass = al.mp.Isothermal(centre=centre, ell_comps=ell, einstein_radius=theta_e)
    shear = al.mp.ExternalShear(gamma_1=sh[0], gamma_2=sh[1])
    tracer = al.Tracer(
        galaxies=[al.Galaxy(redshift=0.5, mass=mass, shear=shear), al.Galaxy(redshift=1.0)]
    )
    return tracer, {
        "theta_e": theta_e,
        "centre": centre,
        "ell_comps": ell,
        "shear": sh,
        "near_ring": near_ring,
    }


def wild_galaxy(n=500, n_ring=100, name="wild_galaxy"):
    rng = np.random.default_rng(SEEDS[name])
    probs = []
    for m in range(n + n_ring):
        ring = m >= n
        tracer, meta = _sie_shear(rng, ring)
        R = 1.5 * meta["theta_e"]
        c = np.asarray(meta["centre"])
        for k in range(2):
            r, t = R * math.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            p = c + r * np.array([math.sin(t), math.cos(t)])
            lm = LensMap(tracer, 1.0)
            beta = p if k == 0 else lm.beta(p[None])[0]
            label = f"{name}/{'ring' if ring else 'm'}{m:03d}/src{k}"
            probs.append(
                Problem(
                    name,
                    label,
                    lm,
                    np.asarray(beta, float),
                    GAL_FIELD,
                    label,
                    {},
                    {
                        **meta,
                        "scale": "galaxy",
                        "source_kind": "disc" if k == 0 else "image_plane",
                        "theta_sample": p.tolist() if k == 1 else None,
                    },
                )
            )
    return probs


def wild_cluster(n=200, name="wild_cluster"):
    rng = np.random.default_rng(SEEDS[name])
    case = cs.simple_case()
    ref = np.asarray(case.reference_vector, float)
    paths = case.paths
    fld = cs._cluster_field(case)
    held = {case.paths.index(p): v for p, v in case.held_paths.items()}
    sig = np.array(
        [
            20 * max(abs(v) * 0.01, 0.001 if p.endswith("b0_ref") else 0.01)
            for v, p in zip(ref, paths)
        ]
    )
    positive = [
        i
        for i, p in enumerate(paths)
        if p.split(".")[-1] in ("ra", "rs", "b0") or "b0" in p.split(".")[-1]
    ]
    probs = []
    for m in range(n):
        while True:
            v = ref + sig * rng.standard_normal(len(ref))
            for i, val in held.items():
                v[i] = val
            ok = all(v[i] > 0 for i in positive)
            for g in ("main_0", "main_1"):
                ira = [i for i, p in enumerate(paths) if g in p and p.endswith(".ra")]
                irs = [i for i, p in enumerate(paths) if g in p and p.endswith(".rs")]
                if ira and irs and not v[ira[0]] < v[irs[0]]:
                    ok = False
            if ok:
                break
        tracer = case.tracer_from_vector(v)
        betas = case.betas(v, -1)
        for k, (src, z) in enumerate(zip(case.source_names, case.source_redshifts)):
            label = f"{name}/d{m:03d}/{src}"
            probs.append(
                Problem(
                    name,
                    label,
                    LensMap(tracer, z),
                    np.asarray(betas[k], float),
                    fld,
                    label,
                    {},
                    {"scale": "cluster", "vector": v.tolist(), "source": src, "redshift": z},
                )
            )
    return probs


def wild_cluster_sigmas():
    case = cs.simple_case()
    ref = np.asarray(case.reference_vector, float)
    return {
        p: (float(r), float(20 * max(abs(r) * 0.01, 0.001 if p.endswith("b0_ref") else 0.01)))
        for p, r in zip(case.paths, ref)
    }


def wild_pandora(n=100, name="wild_pandora"):
    if str(cs.PANDORA_DIR) not in sys.path:
        sys.path.insert(0, str(cs.PANDORA_DIR))
    import pandora_model as pm
    import grid_lib as gl

    pm.dataset_path = cs.A2744_DATASET
    dataset_list, model = pm.build()
    rng = np.random.default_rng(SEEDS[name])
    probs = []
    for m in range(n):
        unit = rng.uniform(1e-4, 1 - 1e-4, model.prior_count)
        vec = np.asarray(model.vector_from_unit_vector(unit), float)
        inst = model.instance_from_vector(vector=vec)
        tracer = pm.tracer_from_instance(inst)
        for d in dataset_list:
            beta = np.asarray(gl.traced_centroid(d, tracer), float)
            label = f"{name}/d{m:03d}/{d.name}"
            probs.append(
                Problem(
                    name,
                    label,
                    LensMap(tracer, float(d.redshift)),
                    beta,
                    cs.PANDORA_FIELD,
                    label,
                    {},
                    {
                        "scale": "cluster",
                        "vector": vec.tolist(),
                        "family": d.name,
                        "redshift": float(d.redshift),
                        "observed": np.asarray(d.positions, float).tolist(),
                    },
                )
            )
    return probs, [str(p) for p in model.paths] if hasattr(model, "paths") else None


def _get_wild_raw(name, n=None):
    if name == "wild_galaxy":
        return wild_galaxy() if n is None else wild_galaxy(n, max(1, n // 5))
    if name == "wild_cluster":
        return wild_cluster() if n is None else wild_cluster(n)
    if name == "wild_pandora":
        return (wild_pandora() if n is None else wild_pandora(n))[0]
    if name in FRESH:  # phase 4 fresh sets
        kw = dict(FRESH[name], name=name)
        if name.startswith("wild_galaxy"):
            return wild_galaxy(**kw)
        if name.startswith("wild_cluster"):
            return wild_cluster(**kw)
        return wild_pandora(**kw)[0]
    raise ValueError(name)


def freeze_fresh(name):
    """Phase 4: write results/certified_jax/wild/<name>__sources.json from the current library (bf4d9552); refuses
    to overwrite an existing file."""
    import json
    import subprocess

    f = _paths.SOURCES / "wild" / f"{name}__sources.json"  # was results/certified_jax/wild/
    if f.exists():
        raise RuntimeError(f"{f} exists; not overwriting a frozen problem set")
    probs = _get_wild_raw(name)
    commit = subprocess.run(
        ["git", "-C", __import__("_paths").GALAXY_REPO, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    f.write_text(
        json.dumps(
            {
                "set": name,
                "seed": SEEDS[name],
                "generator": FRESH[name],
                "note": f"Frozen FRESH wild source positions (phase 4, 2026-11-29), generated with PyAutoGalaxy {commit}. "
                "cases_wild.get_wild uses these and raises if a regenerated beta is further than 1e-6 arcsec.",
                "betas": {p.label: p.beta.tolist() for p in probs},
            },
            indent=0,
        )
    )
    return len(probs)


FREEZE_TOL = 1e-6


def get_wild(name, n=None):
    """Phase 3 (2026-11-29): betas come from results/certified_jax/wild/<name>__sources.json (frozen with the
    phase-2 library); a regenerated beta further than FREEZE_TOL, or a label missing from the file, raises."""
    import json

    probs = _get_wild_raw(name, n)
    f = _paths.SOURCES / "wild" / f"{name}__sources.json"  # was results/certified_jax/wild/
    if not f.exists():
        print(
            f"[freeze] {name}: no frozen source file {f.name}; using the regenerated betas",
            flush=True,
        )
        return probs
    fr = json.loads(f.read_text())["betas"]
    missing = [p.label for p in probs if p.label not in fr]
    devs = [float(np.abs(np.asarray(fr[p.label]) - p.beta).max()) for p in probs if p.label in fr]
    if missing or (devs and max(devs) > FREEZE_TOL):
        raise RuntimeError(
            f"[freeze] {name}: {len(missing)} labels not in {f.name}, max |beta_regen - beta_frozen| "
            f"{max(devs) if devs else float('nan'):.2e}: REFUSING to run on a different problem set"
        )
    for p in probs:
        p.meta["beta_regen_dev"] = float(np.abs(np.asarray(fr[p.label]) - p.beta).max())
        p.beta = np.asarray(fr[p.label], float)
    print(
        f'[freeze] {name}: {len(probs)} problems, max |beta_regen - beta_frozen| {max(devs):.2e}"; frozen betas used',
        flush=True,
    )
    return probs
