"""
Cluster datasets, reference tracers and draw sets for the robust-settings sweep
==============================================================================

Two datasets (autolens_profiling#436, justified against
``autolens_workspace/scripts/cluster/``):

``simple`` (synthetic)
    The simulator caches the reviewed gallery tracer and noisy five-plus-two catalogue in
    ``dataset/cluster/simple``. The truth gate compares the fitted model with the stored
    tracer on both source planes. The timing simulator measures forward solving separately.

    Draws: the truth + ``n`` seeded draws from the main-lens centre, sigma and cut-radius
    priors, the shared scaling sigma normalisation and the NFW centre. Source-plane
    coordinates: the truth centres for the truth draw; for a prior draw, each
    system's observed images back-traced through that draw's tracer and
    averaged (the cell's step-1 convention, what a solved fit's beta* is close
    to).

``a2744`` (real, Bergamini et al. 2023 inputs)
    The four CSVs of ``autolens_workspace/dataset/cluster/a2744`` (never FITS)
    are copied into the gitignored ``dataset/cluster/a2744`` by
    :func:`produce_a2744`, with each file's sha256, the workspace path and its
    git SHA in ``provenance.json``. Model: the workspace ``start_here.py``
    model (2 core dPIE with free sigma / r_cut, 188 scaling dPIE on one shared
    sigma_ref with the reference-anchored relation, an NFW host with free
    mass_at_200), solved with the production solver 120 x 120 @ 1.0",
    precision 0.001, magnification threshold 0.1.

    **A2744 reference tracer unavailable** (recorded 2026-10-17): the issue asks
    for the Lenstool best fit "mapped through ``scripts/cluster/lenstool/``",
    falling back to the workspace model's maximum-likelihood result. Neither
    exists. ``scripts/cluster/lenstool/`` reconstructs the Mahler et al. 2023
    ``best.par`` of SMACS J0723 only; no Bergamini et al. 2023 best-fit
    parameter file is in the workspace (``dataset/cluster/a2744/mass.csv``'s
    sigma 290 km/s and r_cut 20" are, by ``prep.py``'s own comment,
    "initialization placeholders"), and no ``output/cluster/a2744`` result of a
    ``start_here.py`` fit exists. Parameters are never invented, so
    :func:`a2744_reference` raises :class:`ReferenceUnavailable` unless a
    reference file is supplied (``--a2744-reference PATH``): a JSON
    ``{"source": "<what it is and where it came from>", "parameters":
    {"<model path>": value, ...}}`` covering every free parameter of the
    workspace model exactly (``--list-a2744-parameters`` prints the paths),
    e.g. a ``start_here.py`` max-likelihood instance or a transcription of a
    published best fit. The perturbation draws are then the reference + ``n``
    seeded draws with every free parameter scaled by ``1 + N(0, frac)``. The
    special value ``prior-median-smoke`` runs the code path on the model's prior
    medians, labelled "A2744-geometry synthetic model (prior medians; not a
    fitted cluster model)" in the JSON and in every row: every row of such a
    run is diagnostic, the JSON is not quotable, and it is never the production
    model -- the human decides whether it is useful.

``viz_cluster`` (synthetic; autolens_profiling#439)
    The autolens_visualization cluster model (``true_models/cluster.py``): 2 main
    dPIEMassSph (sigma / r_core / r_cut) + 10 scaling dPIEMassSph members on one
    shared ``sigma_ref`` + an NFWMCRLudlowSph host (``mass_at_200`` 10^15.3) at
    z 0.5 = 13 mass components; sources ``point_0`` (z 1.0) and ``point_1`` (z 2.0).
    The same lens model as ``simple``, with independently traced, noise-free image positions. The constants are COPIED below (never imported across repos);
    the case metadata stamps the viz checkout SHA they were copied at, the sha256 of
    that source file, a sha256 of the copied constants (:func:`viz_constants_digest`)
    and, when a viz checkout is found beside this repo, its live HEAD and whether
    the live file still hashes the same. The "observed" positions are not solver
    output: :func:`produce_viz_cluster` derives them by tracing -- the independent
    oracle (``_oracle.py``) solves the explicit-constants truth tracer at the true
    source centres, and every accepted root above the solver's magnification
    threshold is kept (cached, with the constants digest, in the gitignored
    ``dataset/cluster/viz_cluster/positions.json``). The truth gate checks (i) the
    fused model's prior-median tracer reproduces the explicit-constants tracer's
    deflections (the ``simple`` gate's method) and (ii) every stored position
    back-traces onto its source centre. Draws: the truth + ``n`` seeded draws of a
    1 % Gaussian prior (floor 0.01) on every main-lens centre / sigma / r_cut, the
    shared ``sigma_ref`` and the host centre (``mass_at_200`` held at its value for
    prior draws, free for stress draws, as in ``simple``). The member-core centres
    (main + scaling) are recorded for the separation analysis
    (``separation_rule.py``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def profiling_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "ruff.toml").exists():
            return parent
    raise RuntimeError("autolens_profiling root (ruff.toml) not found")


ROOT = profiling_root()


STRESS_CENTRE_SHIFT = 0.5
STRESS_MASS_DEX = 0.3
STRESS_SCALING_FRAC = 0.15
STRESS_MASS_FRAC = 0.10


class ReferenceUnavailable(RuntimeError):
    """No reference tracer can be built from published / fitted values."""


A2744_SMOKE_LABEL = "A2744-geometry synthetic model (prior medians; not a fitted cluster model)"

A2744_REFERENCE_UNAVAILABLE = (
    "A2744 reference tracer unavailable: autolens_workspace/scripts/cluster/lenstool/ maps only "
    "the SMACS J0723 (Mahler+23) best.par; no Bergamini+23 best-fit parameters are in the "
    "workspace (dataset/cluster/a2744/mass.csv values are prep.py's initialization "
    "placeholders) and no start_here.py max-likelihood result exists; supply one with "
    "--a2744-reference PATH (see _datasets.py)"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {type(exc).__name__}"


def _digests(directory: Path, patterns=("*",)) -> dict[str, str]:
    files = sorted({p for pat in patterns for p in directory.glob(pat) if p.is_file()})
    return {p.name: sha256(p) for p in files}


@dataclass
class ClusterCase:
    """One dataset: model, sources, production solver, oracle box and draws."""

    name: str
    model: object
    source_names: list
    source_redshifts: list
    observed_positions: list
    position_sigma: float
    production: dict
    oracle_box: tuple
    oracle_h: float
    reference_vector: np.ndarray
    reference_label: str
    reference_available: bool
    provenance: dict
    fixed_galaxies: list = field(default_factory=list)
    truth_betas: np.ndarray | None = None
    draw_kind: str = "prior"
    perturbation_fraction: float | None = None
    held_paths: dict = field(default_factory=dict)
    member_cores: list = field(default_factory=list)

    # -- tracers -----------------------------------------------------------

    @property
    def cosmology(self):
        """The cosmology every case was recorded with (``simple_cluster.cosmology``)."""
        from simple_cluster import cosmology

        return cosmology()

    def galaxies_from_instance(self, instance) -> list:
        galaxies = list(instance.galaxies)
        if hasattr(instance, "scaling_galaxies"):
            galaxies += list(instance.scaling_galaxies)
        return galaxies + list(self.fixed_galaxies)

    def tracer_from_vector(self, vector, xp=np):
        import autolens as al

        instance = self.model.instance_from_vector(vector=vector, xp=xp)
        return al.Tracer(galaxies=self.galaxies_from_instance(instance), cosmology=self.cosmology)

    def mass_centres(self, vector) -> list[dict]:
        """Every lens galaxy's mass-profile centre for a draw: ``name``, ``kind``, ``centre``.

        ``kind`` is ``host`` for an NFW halo, ``main`` for a free main lens and ``scaling``
        for a scaling-relation member (names from the model's galaxy keys).
        """
        import autogalaxy as ag

        instance = self.model.instance_from_vector(vector=np.asarray(vector, dtype=float))
        named = list(instance.galaxies.items()) if hasattr(instance.galaxies, "items") else []
        if hasattr(instance, "scaling_galaxies"):
            named += [(f"scaling_{i}", g) for i, g in enumerate(instance.scaling_galaxies)]
        out = []
        for name, galaxy in named:
            for profile in vars(galaxy).values():
                if not isinstance(profile, ag.mp.MassProfile):
                    continue
                kind = (
                    "host"
                    if "nfw" in type(profile).__name__.lower()
                    else ("scaling" if "scaling" in name else "main")
                )
                out.append(
                    {"name": name, "kind": kind, "centre": [float(c) for c in profile.centre]}
                )
        return out

    def plane_indices(self, tracer) -> list[int]:
        return [
            int(tracer.plane_index_via_redshift_from(redshift=z)) for z in self.source_redshifts
        ]

    # -- draws ----------------------------------------------------------------

    def draws(self, n: int, seed: int) -> np.ndarray:
        """Row 0 = the reference / truth vector, then ``n`` seeded draws."""
        rng = np.random.default_rng(seed)
        out = [np.asarray(self.reference_vector, dtype=float)]
        for _ in range(n):
            if self.draw_kind == "prior":
                unit = rng.uniform(1e-4, 1 - 1e-4, size=self.model.prior_count)
                vec = np.asarray(self.model.vector_from_unit_vector(unit), dtype=float)
                for path, value in self.held_paths.items():
                    vec[self.paths.index(path)] = value
                out.append(vec)
            else:
                frac = float(self.perturbation_fraction)
                out.append(
                    self.reference_vector
                    * (1.0 + frac * rng.standard_normal(self.model.prior_count))
                )
        return np.stack(out)

    @property
    def paths(self) -> list[str]:
        return [".".join(p) for p in self.model.unique_prior_paths]

    def stress_draws(self, n: int, seed: int) -> tuple[np.ndarray, dict]:
        """``n`` broad draws about the reference (the phase-4a "stress" idea at cluster scale).

        Per free parameter, by path: a main-lens / host-halo centre shifts by N(0, 0.5")
        per axis; ``mass_at_200`` scales by 10^N(0, 0.3 dex); the shared scaling
        normalisation (``sigma_ref`` / ``b0_ref``) by 1 + N(0, 0.15); every other mass
        parameter (b0, ra, rs, sigma, r_cut) by 1 + N(0, 0.10). A scaled parameter that
        would go non-positive is clipped to 1e-3 x its reference value; clips are counted.
        """
        rng = np.random.default_rng(seed)
        ref = np.asarray(self.reference_vector, dtype=float)
        kinds = []
        for path in self.paths:
            leaf = path.split(".")[-1]
            if leaf in ("centre_0", "centre_1"):
                kinds.append("centre")
            elif leaf == "mass_at_200":
                kinds.append("dex")
            elif "scaling" in path:
                kinds.append("scaling_ref")
            else:
                kinds.append("mass")
        out, clips = [], {p: 0 for p in self.paths}
        for _ in range(n):
            v = ref.copy()
            for j, kind in enumerate(kinds):
                if kind == "centre":
                    v[j] = ref[j] + rng.normal(0.0, STRESS_CENTRE_SHIFT)
                elif kind == "dex":
                    v[j] = ref[j] * 10.0 ** rng.normal(0.0, STRESS_MASS_DEX)
                else:
                    frac = STRESS_SCALING_FRAC if kind == "scaling_ref" else STRESS_MASS_FRAC
                    v[j] = ref[j] * (1.0 + rng.normal(0.0, frac))
                    if v[j] <= 0.0:
                        v[j] = 1e-3 * ref[j]
                        clips[self.paths[j]] += 1
            out.append(v)
        info = {
            "rule": {
                "centre_shift_sigma_arcsec": STRESS_CENTRE_SHIFT,
                "mass_at_200_dex_sigma": STRESS_MASS_DEX,
                "scaling_ref_frac_sigma": STRESS_SCALING_FRAC,
                "mass_param_frac_sigma": STRESS_MASS_FRAC,
                "clip": "non-positive scaled parameter -> 1e-3 x reference",
            },
            "kinds": dict(zip(self.paths, kinds)),
            "clip_counts": {p: c for p, c in clips.items() if c},
            "n_clipped_values": int(sum(clips.values())),
            "seed": seed,
        }
        return np.stack(out).reshape(-1, len(ref)), info

    def betas(self, vector, index: int) -> np.ndarray:
        """Source-plane coordinates (n_src, 2) for a draw (truth centres for draw 0 if known)."""
        if index == 0 and self.truth_betas is not None:
            return np.asarray(self.truth_betas, dtype=float)
        import autolens as al

        tracer = self.tracer_from_vector(vector)
        out = []
        for pos, idx in zip(self.observed_positions, self.plane_indices(tracer)):
            traced = np.asarray(tracer.traced_grid_2d_list_from(grid=al.Grid2DIrregular(pos))[idx])
            out.append(traced.mean(axis=0))
        return np.asarray(out, dtype=float)

    def observed_bbox(self) -> tuple:
        p = np.concatenate([np.atleast_2d(x) for x in self.observed_positions])
        return (
            float(p[:, 0].min()),
            float(p[:, 0].max()),
            float(p[:, 1].min()),
            float(p[:, 1].max()),
        )


# ---------------------------------------------------------------------------
# simple
# ---------------------------------------------------------------------------

SIMPLE_PATH = ROOT / "dataset" / "cluster" / "simple"
SIMPLE_SIMULATOR_SEED = 1  # np.random.seed(1) in the simulator (imaging noise only)
# Production solver of autolens_workspace/scripts/cluster/modeling.py (the simple dataset's fit).
SIMPLE_PRODUCTION = {
    "shape_native": [100, 100],
    "pixel_scale": 1.0,
    "pixel_scale_precision": 0.001,
    "magnification_threshold": 0.1,
    "source": "autolens_workspace/scripts/cluster/modeling.py",
}


def produce_simple() -> dict:
    """Regenerate dataset/cluster/simple if missing (pinned seed); return its provenance."""
    from _profile_cli import auto_simulate_if_missing

    auto_simulate_if_missing(
        SIMPLE_PATH, dataset_type="cluster", instrument="simple", workspace_root=ROOT
    )
    simulator = ROOT / "scripts" / "misc" / "simulators" / "cluster.py"
    return {
        "path": "dataset/cluster/simple",
        "producer": "scripts/misc/simulators/cluster.py via _profile_cli.auto_simulate_if_missing",
        "simulator_sha256": sha256(simulator),
        "imaging_seed": SIMPLE_SIMULATOR_SEED,
        "observation_source": "pinned gallery catalogue (seeded 5 mas noise)",
        "positions_are_solver_output": False,
        "files_sha256": _digests(SIMPLE_PATH, ("*.csv", "*.json", "*.fits")),
    }


def load_simple(
    oracle_h: float | None = None, oracle_half_width: float | None = None
) -> ClusterCase:
    import autolens as al

    provenance = produce_simple()
    datasets = al.list_from_csv(file_path=SIMPLE_PATH / "point_datasets.csv")
    from simple_cluster import lens_model

    truth = al.from_json(file_path=SIMPLE_PATH / "tracer.json")
    lens_plane, *source_planes = truth.planes
    host_mass = lens_plane[-1].dark.mass_at_200
    redshifts = [float(d.redshift) for d in datasets]
    model = lens_model(lens_plane, free_host_mass=True)
    half = 60.0 if oracle_half_width is None else float(oracle_half_width)
    case = ClusterCase(
        name="simple",
        model=model,
        source_names=[d.name for d in datasets],
        source_redshifts=redshifts,
        observed_positions=[np.atleast_2d(np.asarray(d.positions, dtype=float)) for d in datasets],
        position_sigma=float(np.asarray(datasets[0].positions_noise_map).ravel()[0]),
        production=SIMPLE_PRODUCTION,
        oracle_box=(-half, half, -half, half),
        oracle_h=0.1 if oracle_h is None else float(oracle_h),
        reference_vector=np.asarray(model.physical_values_from_prior_medians, dtype=float),
        reference_label="simulator truth (prior medians of the cell's fused model)",
        reference_available=True,
        provenance=provenance,
        fixed_galaxies=[al.Galaxy(redshift=z) for z in redshifts],
        truth_betas=np.asarray([p[0].bulge.centre for p in source_planes]),
        draw_kind="prior",
        held_paths={"galaxies.host_halo.dark.mass_at_200": host_mass},
    )
    i = case.paths.index("galaxies.host_halo.dark.mass_at_200")
    case.reference_vector[i] = host_mass
    case.provenance["truth_gate"] = simple_truth_gate(case)
    return case


def simple_truth_gate(case: ClusterCase) -> dict:
    """The model's truth tracer reproduces the simulator's tracer.json deflections."""
    import autolens as al

    path = SIMPLE_PATH / "tracer.json"
    if not path.exists():
        return {"pass": None, "reason": "tracer.json missing"}
    stored = al.from_json(file_path=path)
    ours = case.tracer_from_vector(case.reference_vector)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-40, 40, size=(256, 2))
    worst = 0.0
    for z in case.source_redshifts:
        a = np.asarray(
            stored.traced_grid_2d_list_from(grid=al.Grid2DIrregular(pts))[
                stored.plane_index_via_redshift_from(redshift=z)
            ]
        )
        b = np.asarray(
            ours.traced_grid_2d_list_from(grid=al.Grid2DIrregular(pts))[
                ours.plane_index_via_redshift_from(redshift=z)
            ]
        )
        worst = max(worst, float(np.abs(a - b).max()))
    return {"max_abs_traced_difference_arcsec": worst, "pass": bool(worst < 1e-10)}


# ---------------------------------------------------------------------------
# a2744
# ---------------------------------------------------------------------------

A2744_PATH = ROOT / "dataset" / "cluster" / "a2744"
A2744_FILES = ("mass.csv", "point.csv", "point_datasets.csv", "scaling_galaxies.csv")
A2744_REDSHIFT_LENS = 0.308
A2744_PRODUCTION = {
    "shape_native": [120, 120],
    "pixel_scale": 1.0,
    "pixel_scale_precision": 0.001,
    "magnification_threshold": 0.1,
    "source": "autolens_workspace/scripts/cluster/start_here.py",
}


def _find_workspace() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        cand = parent / "autolens_workspace"
        if (cand / "dataset" / "cluster" / "a2744" / "point_datasets.csv").exists():
            return cand
    return None


def produce_a2744(workspace: Path | None = None) -> dict:
    """Copy the A2744 CSVs (never FITS) into the gitignored dataset dir with sha256 provenance."""
    workspace = Path(workspace) if workspace is not None else _find_workspace()
    prov_path = A2744_PATH / "provenance.json"
    if workspace is None:
        if prov_path.exists():
            prov = json.loads(prov_path.read_text())
            for name, digest in prov["files_sha256"].items():
                if sha256(A2744_PATH / name) != digest:
                    raise RuntimeError(
                        f"dataset/cluster/a2744/{name} changed since it was produced"
                    )
            prov["reused"] = True
            return prov
        raise FileNotFoundError(
            "autolens_workspace not found beside autolens_profiling and dataset/cluster/a2744 "
            "not produced; pass --a2744-workspace PATH"
        )
    source = workspace / "dataset" / "cluster" / "a2744"
    A2744_PATH.mkdir(parents=True, exist_ok=True)
    for name in A2744_FILES:
        shutil.copyfile(source / name, A2744_PATH / name)
    prov = {
        "path": "dataset/cluster/a2744",
        "producer": "scripts/cluster/image_plane/_datasets.py::produce_a2744 (CSV copy, no FITS)",
        "source": "autolens_workspace/dataset/cluster/a2744 (Bergamini et al. 2023, VizieR J/A+A/670/A60)",
        "autolens_workspace_sha": git_head(workspace),
        "source_files_sha256": {n: sha256(source / n) for n in A2744_FILES},
        "files_sha256": {n: sha256(A2744_PATH / n) for n in A2744_FILES},
    }
    prov_path.write_text(json.dumps(prov, indent=2))
    prov["reused"] = False
    return prov


def a2744_model(dataset_list, scaling_table):
    """The workspace start_here.py model (N = 6), sources excluded (fixed galaxies)."""
    import autofit as af
    import autolens as al

    mass_table = al.galaxy_models_from_csv(file_path=A2744_PATH / "mass.csv", family="mass")
    galaxy_models = al.galaxy_af_models_from_csv_tables(mass_table)
    for name in ("lens_0", "lens_1"):
        galaxy_models[name].mass.sigma = af.UniformPrior(lower_limit=50.0, upper_limit=600.0)
        galaxy_models[name].mass.r_cut = af.UniformPrior(lower_limit=2.0, upper_limit=40.0)
        galaxy_models[name].mass.H0 = 67.66
        galaxy_models[name].mass.Om0 = 0.30966
    galaxy_models["host_halo"].dark.mass_at_200 = af.LogUniformPrior(
        lower_limit=10**14.5, upper_limit=10**16.0
    )
    sigma_ref = af.UniformPrior(lower_limit=0.0, upper_limit=300.0)
    alpha, gamma = 0.25, 0.2
    beta_cut = 1.0 + gamma - 2.0 * alpha
    z_max = max(float(d.redshift) for d in dataset_list)
    scaling = []
    for centre, luminosity in zip(scaling_table.centres, scaling_table.luminosities):
        ratio = luminosity / 1.0
        mass = af.Model(al.mp.dPIEMassSph)
        mass.centre = tuple(centre)
        mass.sigma = sigma_ref * ratio**alpha
        mass.r_core = 0.0
        mass.r_cut = 5.0 * ratio**beta_cut
        mass.redshift_object = A2744_REDSHIFT_LENS
        mass.redshift_source = z_max
        mass.H0 = 67.66
        mass.Om0 = 0.30966
        scaling.append(af.Model(al.Galaxy, redshift=A2744_REDSHIFT_LENS, mass=mass))
    return af.Collection(
        galaxies=af.Collection(**galaxy_models), scaling_galaxies=af.Collection(scaling)
    )


def a2744_reference(model, reference: str | None) -> tuple[np.ndarray, str, bool]:
    """(vector, label, is_reference). Raises ReferenceUnavailable without a reference file."""
    if reference is None:
        raise ReferenceUnavailable(A2744_REFERENCE_UNAVAILABLE)
    if reference == "prior-median-smoke":
        return (
            np.asarray(model.physical_values_from_prior_medians, dtype=float),
            A2744_SMOKE_LABEL,
            False,
        )
    data = json.loads(Path(reference).read_text())
    params = data["parameters"]
    paths = [".".join(p) for p in model.unique_prior_paths]
    missing = [p for p in paths if p not in params]
    extra = [p for p in params if p not in paths]
    if missing or extra:
        raise ReferenceUnavailable(
            f"--a2744-reference {reference}: missing {missing}, unexpected {extra}"
        )
    return (
        np.asarray([float(params[p]) for p in paths]),
        f"{data.get('source', 'unlabelled reference')} (file sha256 {sha256(Path(reference))})",
        True,
    )


def load_a2744(
    reference: str | None,
    *,
    workspace: Path | None = None,
    perturbation: float = 0.02,
    oracle_h: float | None = None,
    oracle_half_width: float | None = None,
) -> ClusterCase:
    import autolens as al

    provenance = produce_a2744(workspace)
    datasets = al.list_from_csv(file_path=A2744_PATH / "point_datasets.csv")
    scaling_table = al.galaxy_table_from_csv(file_path=A2744_PATH / "scaling_galaxies.csv")
    model = a2744_model(datasets, scaling_table)
    vector, label, is_reference = a2744_reference(model, reference)
    redshifts = [float(d.redshift) for d in datasets]
    half = 80.0 if oracle_half_width is None else float(oracle_half_width)
    return ClusterCase(
        name="a2744",
        model=model,
        source_names=[d.name for d in datasets],
        source_redshifts=redshifts,
        observed_positions=[np.atleast_2d(np.asarray(d.positions, dtype=float)) for d in datasets],
        position_sigma=float(np.asarray(datasets[0].positions_noise_map).ravel()[0]),
        production=A2744_PRODUCTION,
        oracle_box=(-half, half, -half, half),
        oracle_h=0.2 if oracle_h is None else float(oracle_h),
        reference_vector=vector,
        reference_label=label,
        reference_available=is_reference,
        provenance=provenance,
        fixed_galaxies=[al.Galaxy(redshift=z) for z in redshifts],
        truth_betas=None,
        draw_kind="perturbation",
        perturbation_fraction=float(perturbation),
    )


def list_a2744_parameters(workspace: Path | None = None) -> list[str]:
    import autolens as al

    produce_a2744(workspace)
    datasets = al.list_from_csv(file_path=A2744_PATH / "point_datasets.csv")
    scaling_table = al.galaxy_table_from_csv(file_path=A2744_PATH / "scaling_galaxies.csv")
    return [".".join(p) for p in a2744_model(datasets, scaling_table).unique_prior_paths]


# ---------------------------------------------------------------------------
# viz_cluster (autolens_visualization true_models/cluster.py, autolens_profiling#439)
# ---------------------------------------------------------------------------

VIZ_PATH = ROOT / "dataset" / "cluster" / "viz_cluster"
VIZ_SOURCE = "autolens_visualization/true_models/cluster.py"
# The viz checkout and file the constants below were copied from (2026-10-23).
VIZ_COPIED_AT_SHA = "7a1b825bded160648a3b203febfb1b4bd03594d9"
VIZ_COPIED_FILE_SHA256 = "0b404bb4d8e5ff2f9d89907b7d53de07c9ed9014a3cb9f3e25410830c736787b"

# -- copied constants (true_models/cluster.py) --------------------------------------
VIZ_REDSHIFT_LENS = 0.5
VIZ_SOURCE_REDSHIFTS = [1.0, 2.0]
VIZ_SOURCE_CENTRES = [(0.3, 0.5), (-0.8, 1.2)]
VIZ_POSITION_NOISE = 0.005
VIZ_MAIN_LENS_CENTRES = [(0.0, 0.0), (10.0, 8.0)]
VIZ_MAIN_LENS_DPIE = [(0.0, 20.0, 330.0), (0.0, 12.0, 210.0)]  # (r_core, r_cut, sigma)
VIZ_MAIN_LENS_SERSIC = [(1.5, 3.0, 4.0), (0.8, 1.5, 3.5)]  # light only; digest completeness
VIZ_SCALING_CENTRES = [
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
VIZ_SCALING_LUMINOSITIES = [0.40, 0.32, 0.25, 0.20, 0.16, 0.13, 0.10, 0.08, 0.06, 0.05]
VIZ_SCALING_SIGMA_REF = 85.0
VIZ_SCALING_SIGMA_EXPONENT = 0.25
VIZ_SCALING_GAMMA = 0.2
VIZ_SCALING_RCUT_EXPONENT = 1.0 + VIZ_SCALING_GAMMA - 2.0 * VIZ_SCALING_SIGMA_EXPONENT
VIZ_SCALING_R_CUT_REF = 5.0
VIZ_NFW_MASS = 10**15.3
VIZ_NFW_CENTRE = (0.0, 0.0)
# -- end copied constants ----------------------------------------------------------

VIZ_N_COMPONENTS = len(VIZ_MAIN_LENS_CENTRES) + len(VIZ_SCALING_CENTRES) + 1
VIZ_ORACLE_HALF_WIDTH = 60.0
VIZ_ORACLE_H = 0.1
VIZ_POSITION_MAGNIFICATION_FLOOR = 0.1  # the solver's magnification threshold
# The workspace cluster example's solver (autolens_workspace/scripts/cluster/modeling.py
# ~L241-247), the grid whose 1.0" start is under test.
VIZ_PRODUCTION = dict(SIMPLE_PRODUCTION)


def viz_constants() -> dict:
    """The copied constants as one canonical dict (what :func:`viz_constants_digest` hashes)."""
    return {
        "REDSHIFT_LENS": VIZ_REDSHIFT_LENS,
        "SOURCE_REDSHIFTS": VIZ_SOURCE_REDSHIFTS,
        "SOURCE_CENTRES": [list(c) for c in VIZ_SOURCE_CENTRES],
        "POSITION_NOISE": VIZ_POSITION_NOISE,
        "MAIN_LENS_CENTRES": [list(c) for c in VIZ_MAIN_LENS_CENTRES],
        "MAIN_LENS_DPIE": [list(c) for c in VIZ_MAIN_LENS_DPIE],
        "MAIN_LENS_SERSIC": [list(c) for c in VIZ_MAIN_LENS_SERSIC],
        "SCALING_CENTRES": [list(c) for c in VIZ_SCALING_CENTRES],
        "SCALING_LUMINOSITIES": VIZ_SCALING_LUMINOSITIES,
        "SCALING_SIGMA_REF": VIZ_SCALING_SIGMA_REF,
        "SCALING_SIGMA_EXPONENT": VIZ_SCALING_SIGMA_EXPONENT,
        "SCALING_GAMMA": VIZ_SCALING_GAMMA,
        "SCALING_R_CUT_REF": VIZ_SCALING_R_CUT_REF,
        "NFW_MASS_AT_200": VIZ_NFW_MASS,
        "NFW_CENTRE": list(VIZ_NFW_CENTRE),
    }


def viz_constants_digest() -> str:
    blob = json.dumps(viz_constants(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _find_viz_repo() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        for cand in (parent / "autolens_visualization", parent / "lens" / "autolens_visualization"):
            if (cand / "true_models" / "cluster.py").exists():
                return cand
    return None


def viz_member_cores() -> list[dict]:
    """Main-lens and scaling-member mass centres of the truth (the host shares main_0's)."""
    out = [
        {"name": f"main_{i}", "kind": "main", "centre": list(c)}
        for i, c in enumerate(VIZ_MAIN_LENS_CENTRES)
    ]
    out += [
        {"name": f"scaling_{i}", "kind": "scaling", "centre": list(c), "luminosity": lum}
        for i, (c, lum) in enumerate(zip(VIZ_SCALING_CENTRES, VIZ_SCALING_LUMINOSITIES))
    ]
    return out


def viz_truth_galaxies() -> list:
    """The truth lens galaxies built directly from the constants (true_models/cluster.py's way)."""
    import autolens as al

    z_src = max(VIZ_SOURCE_REDSHIFTS)
    galaxies = []
    for centre, (r_core, r_cut, sigma) in zip(VIZ_MAIN_LENS_CENTRES, VIZ_MAIN_LENS_DPIE):
        galaxies.append(
            al.Galaxy(
                redshift=VIZ_REDSHIFT_LENS,
                mass=al.mp.dPIEMassSph(
                    centre=centre,
                    sigma=sigma,
                    r_core=r_core,
                    r_cut=r_cut,
                    redshift_object=VIZ_REDSHIFT_LENS,
                    redshift_source=z_src,
                ),
            )
        )
    for centre, lum in zip(VIZ_SCALING_CENTRES, VIZ_SCALING_LUMINOSITIES):
        galaxies.append(
            al.Galaxy(
                redshift=VIZ_REDSHIFT_LENS,
                mass=al.mp.dPIEMassSph(
                    centre=centre,
                    sigma=VIZ_SCALING_SIGMA_REF * lum**VIZ_SCALING_SIGMA_EXPONENT,
                    r_core=0.0,
                    r_cut=VIZ_SCALING_R_CUT_REF * lum**VIZ_SCALING_RCUT_EXPONENT,
                    redshift_object=VIZ_REDSHIFT_LENS,
                    redshift_source=z_src,
                ),
            )
        )
    galaxies.append(
        al.Galaxy(
            redshift=VIZ_REDSHIFT_LENS,
            dark=al.mp.NFWMCRLudlowSph(
                centre=VIZ_NFW_CENTRE,
                mass_at_200=VIZ_NFW_MASS,
                redshift_object=VIZ_REDSHIFT_LENS,
                redshift_source=z_src,
            ),
        )
    )
    return galaxies


def viz_truth_tracer():
    import autolens as al

    from simple_cluster import cosmology

    return al.Tracer(
        galaxies=viz_truth_galaxies() + [al.Galaxy(redshift=z) for z in VIZ_SOURCE_REDSHIFTS],
        cosmology=cosmology(),
    )


def viz_model():
    """Fit the gallery mass parameterization with a free halo for stress draws."""
    from simple_cluster import lens_model

    return lens_model(viz_truth_galaxies(), free_host_mass=True)


def _viz_provenance() -> dict:
    viz = _find_viz_repo()
    live = viz / "true_models" / "cluster.py" if viz is not None else None
    live_sha = sha256(live) if live is not None else None
    return {
        "source": VIZ_SOURCE,
        "copied_at_sha": VIZ_COPIED_AT_SHA,
        "copied_file_sha256": VIZ_COPIED_FILE_SHA256,
        "constants_sha256": viz_constants_digest(),
        "live_checkout_head": git_head(viz) if viz is not None else "unavailable: not found",
        "live_file_sha256": live_sha,
        "live_file_matches_copy": (live_sha == VIZ_COPIED_FILE_SHA256)
        if live_sha is not None
        else None,
        "note": "oracle positions use the shared gallery lens model",
    }


def produce_viz_cluster(oracle_h: float = VIZ_ORACLE_H) -> dict:
    """Derive the point positions by tracing (oracle on the truth tracer); cache + provenance."""
    import _oracle

    digest = viz_constants_digest()
    path = VIZ_PATH / "positions.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("constants_sha256") == digest and cached.get("oracle_h") == oracle_h:
            cached["reused"] = True
            return cached
    tracer = viz_truth_tracer()
    planes = [int(tracer.plane_index_via_redshift_from(redshift=z)) for z in VIZ_SOURCE_REDSHIFTS]
    eq = _oracle.LensEquation(tracer, planes=planes)
    half = VIZ_ORACLE_HALF_WIDTH
    box = (-half, half, -half, half)
    sources = []
    for name, pi, beta in zip(("point_0", "point_1"), planes, VIZ_SOURCE_CENTRES):
        res = _oracle.solve(eq, pi, np.asarray(beta, dtype=float), box, oracle_h)
        roots = [r for r in res["roots"] if r["accepted"]]
        kept = [r for r in roots if abs(r["magnification"]) >= VIZ_POSITION_MAGNIFICATION_FLOOR]
        sources.append(
            {
                "name": name,
                "plane_index": pi,
                "beta": list(beta),
                "positions": [r["position"] for r in kept],
                "magnifications": [r["magnification"] for r in kept],
                "n_accepted": len(roots),
                "n_below_magnification_floor": len(roots) - len(kept),
                "stable": res["stability"]["stable"],
            }
        )
    eq.clear_cache()
    out = {
        "producer": "scripts/cluster/image_plane/_datasets.py::produce_viz_cluster "
        "(_oracle.solve on the explicit-constants truth tracer; never the triangle solver)",
        "constants_sha256": digest,
        "oracle_h": oracle_h,
        "oracle_box": list(box),
        "magnification_floor": VIZ_POSITION_MAGNIFICATION_FLOOR,
        "sources": sources,
    }
    VIZ_PATH.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    out["reused"] = False
    return out


def load_viz_cluster(
    oracle_h: float | None = None, oracle_half_width: float | None = None
) -> ClusterCase:
    import autolens as al

    positions = produce_viz_cluster()
    model = viz_model()
    half = VIZ_ORACLE_HALF_WIDTH if oracle_half_width is None else float(oracle_half_width)
    case = ClusterCase(
        name="viz_cluster",
        model=model,
        source_names=[s["name"] for s in positions["sources"]],
        source_redshifts=list(VIZ_SOURCE_REDSHIFTS),
        observed_positions=[
            np.atleast_2d(np.asarray(s["positions"], dtype=float)) for s in positions["sources"]
        ],
        position_sigma=VIZ_POSITION_NOISE,
        production=VIZ_PRODUCTION,
        oracle_box=(-half, half, -half, half),
        oracle_h=VIZ_ORACLE_H if oracle_h is None else float(oracle_h),
        reference_vector=np.asarray(model.physical_values_from_prior_medians, dtype=float),
        reference_label="autolens_visualization true_models/cluster.py truth (copied constants)",
        reference_available=True,
        provenance={**_viz_provenance(), "positions": positions},
        fixed_galaxies=[al.Galaxy(redshift=z) for z in VIZ_SOURCE_REDSHIFTS],
        truth_betas=np.asarray(VIZ_SOURCE_CENTRES, dtype=float),
        draw_kind="prior",
        held_paths={"galaxies.host_halo.dark.mass_at_200": VIZ_NFW_MASS},
    )
    i = case.paths.index("galaxies.host_halo.dark.mass_at_200")
    case.reference_vector[i] = VIZ_NFW_MASS
    case.member_cores = viz_member_cores()
    case.provenance["n_mass_components"] = VIZ_N_COMPONENTS
    case.provenance["member_cores"] = case.member_cores
    case.provenance["truth_gate"] = viz_truth_gate(case)
    return case


def viz_truth_gate(case: ClusterCase) -> dict:
    """(i) model truth tracer == explicit-constants tracer; (ii) positions trace onto betas."""
    import autolens as al

    explicit = viz_truth_tracer()
    ours = case.tracer_from_vector(case.reference_vector)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-40, 40, size=(256, 2))
    worst = 0.0
    for z in case.source_redshifts:
        a = np.asarray(
            explicit.traced_grid_2d_list_from(grid=al.Grid2DIrregular(pts))[
                explicit.plane_index_via_redshift_from(redshift=z)
            ]
        )
        b = np.asarray(
            ours.traced_grid_2d_list_from(grid=al.Grid2DIrregular(pts))[
                ours.plane_index_via_redshift_from(redshift=z)
            ]
        )
        worst = max(worst, float(np.abs(a - b).max()))
    back = 0.0
    for pos, z, beta in zip(case.observed_positions, case.source_redshifts, case.truth_betas):
        traced = np.asarray(
            explicit.traced_grid_2d_list_from(grid=al.Grid2DIrregular(pos))[
                explicit.plane_index_via_redshift_from(redshift=z)
            ]
        )
        back = max(back, float(np.abs(traced - np.asarray(beta)[None, :]).max()))
    n_galaxies = len(
        case.galaxies_from_instance(case.model.instance_from_vector(case.reference_vector))
    )
    n_lenses = n_galaxies - len(case.fixed_galaxies)
    return {
        "max_abs_traced_difference_arcsec": worst,
        "max_position_back_trace_error_arcsec": back,
        "n_lens_galaxies": n_lenses,
        "pass": bool(worst < 1e-10 and back < 1e-8 and n_lenses == VIZ_N_COMPONENTS),
    }


def load_case(dataset: str, **kwargs) -> ClusterCase:
    """Dispatch by dataset name (``a2744`` needs ``reference`` in ``kwargs``)."""
    if dataset == "simple":
        return load_simple(kwargs.get("oracle_h"), kwargs.get("oracle_half_width"))
    if dataset == "viz_cluster":
        return load_viz_cluster(kwargs.get("oracle_h"), kwargs.get("oracle_half_width"))
    if dataset == "a2744":
        return load_a2744(kwargs.pop("reference", None), **kwargs)
    raise ValueError(f"unknown cluster dataset {dataset!r}")
