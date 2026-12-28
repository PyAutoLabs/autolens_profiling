"""
JAX Profiling: MGE Interferometer Likelihood
=============================================

Profiles the JAX likelihood function for an interferometer dataset where the
source galaxy's light is modelled with a multi-Gaussian expansion (MGE) and
the lens galaxy is an Isothermal + ExternalShear.

Unlike the imaging MGE profiling script, this script deliberately does not
per-step JIT the inversion pipeline. The interferometer path exercises a
Fourier-transformed mapping matrix, a visibilities-space data vector /
curvature matrix, and an NNLS solve. Per-step decomposition risks missing
cross-step XLA fusion that matters in practice, and the full-pipeline JIT
is the production cost a sampler actually pays. Once the per-step
breakdown stabilises across the three interferometer model variants
(mge / pixelization / delaunay), it can land as a follow-up.

The Fourier transform uses the JAX-native ``al.TransformerNUFFT``
(nufftax-backed) by default — at SMA's 190 visibilities it is roughly
comparable to ``TransformerDFT``, but the choice scales to ALMA-class
visibility counts. Pass ``--use-dft`` for an apples-to-apples comparison
against the historical SMA baseline (``EXPECTED_LOG_LIKELIHOOD_SMA``)
or against the pixelization / delaunay scripts (which remain on
``TransformerDFT`` because their ``apply_sparse_operator`` path is not
yet compatible with the new nufftax-backed adjoint — see
``PyAutoArray/autoarray/dataset/interferometer/dataset.py:261``).

Instead, this script measures:

1. Eager baseline: ``FitInterferometer`` with ``xp=np``, print
   ``figure_of_merit`` / ``log_likelihood``.
2. Full-pipeline JIT: ``jax.jit(analysis.log_likelihood_function)`` on a
   pytree-registered ``ModelInstance``. Measure lower / compile / first-call /
   steady-state per-call.
3. Batched evaluation: ``jax.jit(jax.vmap(full_pipeline))``. Measure
   per-likelihood cost and speedup vs the single-JIT path.
4. Correctness: eager vs JIT log-likelihood agreement at ``rtol=1e-4``.
5. Static memory analysis of the batched program.
6. Results JSON + PNG written to ``results/`` using the same schema as the
   imaging profiling scripts so they can be compared side-by-side.

Pytree-native parameter inputs
------------------------------

Uses ``af.ModelInstance`` as the JIT input via PyAutoFit's opt-in pytree
registration (``autofit.jax.register_model``). This matches the pattern in
``likelihood/imaging/mge.py`` and exercises the ``TuplePrior`` pytree
support landed in PyAutoFit#1222.
"""

import sys as _sys
from pathlib import Path as _Path


def _profiling_root() -> _Path:
    for _p in _Path(__file__).resolve().parents:
        if (_p / "ruff.toml").exists():
            return _p
    raise RuntimeError("autolens_profiling root (ruff.toml) not found")


_misc_dir = str(_profiling_root() / "scripts" / "misc")
if _misc_dir not in _sys.path:
    _sys.path.insert(0, _misc_dir)


# ---------------------------------------------------------------------------
# Instrument configuration
# ---------------------------------------------------------------------------
# AUTOLENS_PROFILING_SMOKE=1 short-circuit (Phase 5 / CI lint smoke).
# Verifies the import graph + module-level setup succeeded without running
# the full profiling pipeline. Skipped entirely when the env var is unset.
import os as _smoke_os
import subprocess
import sys
import sys as _smoke_sys
import time
from contextlib import contextmanager
from pathlib import Path

import autofit as af
import autolens as al
import jax
import jax.numpy as jnp
import numpy as np
from autofit.jax import register_model as _register_model_pytrees

if _smoke_os.environ.get("AUTOLENS_PROFILING_SMOKE") == "1":
    print(f"[smoke] {__file__}: imports + module setup OK; exiting.")
    _smoke_sys.exit(0)

# Sweep-driver CLI args (--config-name / --output-dir / --use-mixed-precision).
# Plus this script's own --use-dft override to compare NUFFT against the
# historical DFT baseline on SMA.
sys.path.insert(0, str(_profiling_root()))
from likelihood_breakdown.timing import headline_steady_median  # noqa: E402
from simulators.interferometer import INSTRUMENTS  # noqa: E402
from vram import (  # noqa: E402
    probe_vmap_memory,
    recommend_batch_size,
    resolve_vmap_batch,
    write_probe_json,
)

from _profile_cli import (
    auto_simulate_if_missing,
    check_pinned,
    device_info_dict,
    legacy_landing_dir,
    parse_profile_cli,
    record_pinned_check,  # noqa: E402
    render_fit_png,
    resolve_output_paths,
    resources_dict,
    write_parity_json,
)

_cli = parse_profile_cli()

import argparse as _argparse  # noqa: E402

_local_parser = _argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_local_parser.add_argument("--use-dft", action="store_true")
_local_args, _ = _local_parser.parse_known_args()
USE_DFT = bool(_local_args.use_dft)

instrument = _cli.instrument or "sma"  # default; override via --instrument


# ---------------------------------------------------------------------------
# Profiling helpers (copied verbatim from imaging/mge.py)
# ---------------------------------------------------------------------------


class Timer:
    """Accumulates named timing measurements and prints a summary."""

    def __init__(self):
        self.records: list[tuple[str, float]] = []

    @contextmanager
    def section(self, label: str):
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        self.records.append((label, elapsed))
        print(f"  [{label}] {elapsed:.4f} s")


def block(x):
    """Call block_until_ready if available (JAX arrays)."""
    if hasattr(x, "block_until_ready"):
        x.block_until_ready()
    return x


def jit_profile(func, label, *args, n_repeats=10):
    """JIT-compile *func*, time lower / compile / first call / steady state."""
    jitted = jax.jit(func)

    with timer.section(f"{label}_lower"):
        lowered = jitted.lower(*args)

    with timer.section(f"{label}_compile"):
        compiled = lowered.compile()

    with timer.section(f"{label}_first_call"):
        result = compiled(*args)
        block(result)

    with timer.section(f"{label}_steady_x{n_repeats}"):
        for _ in range(n_repeats):
            result = compiled(*args)
            block(result)

    per_call = timer.records[-1][1] / n_repeats
    print(f"    -> per-call avg: {per_call:.6f} s")
    return compiled, result


timer = Timer()

# ===================================================================
# PART A — Setup (not JIT-compiled)
# ===================================================================

# ---------------------------------------------------------------------------
# 1. Dataset
# ---------------------------------------------------------------------------

print(f"\n--- Dataset loading [{instrument}] ---")

_script_dir = Path(__file__).resolve().parent
_workspace_root = _profiling_root()
pixel_scale = INSTRUMENTS[instrument]["pixel_scale"]
real_space_shape = INSTRUMENTS[instrument]["real_space_shape"]
dataset_path = Path("dataset") / "interferometer" / instrument

auto_simulate_if_missing(
    dataset_path,
    dataset_type="interferometer",
    instrument=instrument,
    workspace_root=_workspace_root,
)

mask_radius = INSTRUMENTS[instrument]["mask_radius"]

real_space_mask = al.Mask2D.circular(
    shape_native=real_space_shape,
    pixel_scales=pixel_scale,
    radius=mask_radius,
)

_transformer_class = al.TransformerDFT if USE_DFT else al.TransformerNUFFT
print(f"  Transformer:             {_transformer_class.__name__}")

with timer.section("dataset_load"):
    dataset = al.Interferometer.from_fits(
        data_path=dataset_path / "data.fits",
        noise_map_path=dataset_path / "noise_map.fits",
        uv_wavelengths_path=dataset_path / "uv_wavelengths.fits",
        real_space_mask=real_space_mask,
        transformer_class=_transformer_class,
    )

n_visibilities = dataset.uv_wavelengths.shape[0]
print(f"  Total visibilities: {n_visibilities}")

# ---------------------------------------------------------------------------
# 2. Model construction
# ---------------------------------------------------------------------------

print("\n--- Model construction ---")

with timer.section("model_build"):
    # GaussianPrior(mean=truth, sigma=small) centres prior-median at the
    # simulator truth while keeping params free so gradient diagnostics
    # have dimensionality.
    mass = af.Model(al.mp.Isothermal)
    mass.centre.centre_0 = af.GaussianPrior(mean=0.0, sigma=0.005)
    mass.centre.centre_1 = af.GaussianPrior(mean=0.0, sigma=0.005)
    mass.einstein_radius = af.GaussianPrior(mean=1.6, sigma=0.05)
    _lens_mass_ell = al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0)
    mass.ell_comps.ell_comps_0 = af.GaussianPrior(mean=_lens_mass_ell[0], sigma=0.01)
    mass.ell_comps.ell_comps_1 = af.GaussianPrior(mean=_lens_mass_ell[1], sigma=0.01)

    shear = af.Model(al.mp.ExternalShear)
    shear.gamma_1 = af.GaussianPrior(mean=0.05, sigma=0.005)
    shear.gamma_2 = af.GaussianPrior(mean=0.05, sigma=0.005)

    lens = af.Model(al.Galaxy, redshift=0.5, mass=mass)
    field = af.Model(al.MassField, redshift=0.5, shear=shear)

    # Simulator truth source centre is (0.1, 0.1); set via mge_model_from's
    # centre kwarg so the shared centre prior's median lands there.
    source_bulge = al.model_util.mge_model_from(
        mask_radius=mask_radius,
        total_gaussians=20,
        centre_prior_is_uniform=False,
        centre=(0.1, 0.1),
        centre_sigma=0.005,
    )

    source = af.Model(al.Galaxy, redshift=1.0, bulge=source_bulge)

    model = af.Collection(galaxies=af.Collection(lens=lens, source=source), fields=field)

print(f"  Total free parameters: {model.total_free_parameters}")

# ---------------------------------------------------------------------------
# 3. Instantiate concrete objects from prior medians
# ---------------------------------------------------------------------------

print("\n--- Instantiate concrete model ---")

with timer.section("instance_from_vector"):
    param_vector = model.physical_values_from_prior_medians
    instance = model.instance_from_vector(vector=param_vector)

with timer.section("register_pytrees"):
    _register_model_pytrees(model)

# JIT input: the instance itself, with all parameter leaves promoted to JAX
# arrays. The eager NumPy instance is retained for the eager FitInterferometer
# baseline below.
params_tree = jax.tree_util.tree_map(jnp.asarray, instance)

tracer = al.Tracer(galaxies=list(instance.galaxies), fields=[instance.fields])

print(f"  Tracer planes: {tracer.total_planes}")

# ---------------------------------------------------------------------------
# 4. Configuration summary
# ---------------------------------------------------------------------------

from autogalaxy.profiles.basis import Basis as _Basis

_basis_list = [b for g in instance.galaxies for b in g.cls_list_from(cls=_Basis)]
n_linear_gaussians = sum(len(b.profile_list) for b in _basis_list)

print("\n--- Configuration (determines run time) ---")
print(f"  Instrument:              {instrument}")
print(f"  Pixel scale:             {pixel_scale} arcsec/pixel")
print(f"  Real-space mask radius:  {mask_radius} arcsec")
print(f"  Real-space grid shape:   {real_space_shape[0]} x {real_space_shape[1]}")
print(f"  Visibilities:            {n_visibilities}")
print(f"  Linear Gaussians:        {n_linear_gaussians}")

# ---------------------------------------------------------------------------
# 5. Full-pipeline reference (FitInterferometer) — eager baseline
# ---------------------------------------------------------------------------

print("\n--- Full FitInterferometer (eager baseline) ---")

with timer.section("fit_interferometer_eager"):
    fit = al.FitInterferometer(
        dataset=dataset,
        tracer=tracer,
        settings=al.Settings(use_mixed_precision=_cli.use_mixed_precision),
        xp=np,
    )
    figure_of_merit_ref = fit.figure_of_merit
    log_likelihood_ref = fit.log_likelihood

print(f"  figure_of_merit = {figure_of_merit_ref}")
print(f"  log_likelihood  = {log_likelihood_ref}")


# ===================================================================
# PART B — Full-pipeline JIT
# ===================================================================

print("\n" + "=" * 70)
print("FULL-PIPELINE JIT")
print("=" * 70)

analysis = al.AnalysisInterferometer(
    dataset=dataset,
    settings=al.Settings(use_mixed_precision=_cli.use_mixed_precision),
    use_jax=True,
)


def full_pipeline_from_params(params_tree):
    """Full interferometer likelihood from a pytree-shaped ``ModelInstance``.

    No flat-vector unpacking inside the trace — the instance crosses the JIT
    boundary directly, with constants (redshifts, etc.) kept static via the
    ``aux_data`` partition set up by ``autofit.jax.register_model``.
    """
    return analysis.log_likelihood_function(instance=params_tree)


# Phase 6 (#507): ``--gradient`` measures this cell's own fused likelihood (same dataset,
# transformer, model and instance as the runtime row) and writes ``gradient.json`` instead.
from gradient import harness as _gradient_harness  # noqa: E402

if _gradient_harness.gradient_requested():
    _gradient_harness.run_gradient(
        full_pipeline_from_params,
        params_tree,
        point=_gradient_harness.POINT_PRIOR_MEDIANS,
        dataset_type="interferometer",
        variant="mge",
        instrument=instrument,
        setup_id=(
            f"jax_{'gpu' if jax.default_backend() in ('gpu', 'cuda') else 'cpu'}_"
            f"{'sparse' if _cli.use_sparse_operator else 'dense'}_fp64_"
            f"{'dft' if USE_DFT else 'nufft'}"
        ),
        path=getattr(_cli, "output_path", None),
        configuration={"transformer": _transformer_class.__name__},
    )
    sys.exit(0)

# ``--properties`` runs the six likelihood checks (scripts/misc/hazards) and exits before any timing.
from hazards import property_cell as _property_cell  # noqa: E402

if _property_cell.properties_requested():
    _property_cell.run_properties(
        model,
        analysis,
        _property_cell.interferometer_point(model),
        **_property_cell.interferometer_point_labels(),
        dataset_type="interferometer",
        variant="mge",
        instrument=instrument,
        setup_id=(
            f"jax_{'gpu' if jax.default_backend() in ('gpu', 'cuda') else 'cpu'}_dense_fp64_"
            f"{'dft' if USE_DFT else 'nufft'}"
        ),
        path=_cli.output_path,
        configuration={"transformer": _transformer_class.__name__},
    )
    sys.exit(0)

full_compiled, full_result = jit_profile(full_pipeline_from_params, "full_pipeline", params_tree)
full_pipeline_per_call = timer.records[-1][1] / 10
# Timing-noise audit P8 (#362): ``full_pipeline_single_jit`` above stays the legacy block mean;
# the steady median of the same compiled pipeline is written beside it (no timer section).
full_pipeline_median = headline_steady_median(
    full_compiled, params_tree, block_mean_s=full_pipeline_per_call
)

print(f"  full log_likelihood = {full_result}")

# ===================================================================
# PART B.5 — vmap-probe mode (early exit)
# ===================================================================
#
# When ``--vmap-probe`` is set the script JIT-vmaps the pipeline at the
# configured batch sizes, reads ``compiled.memory_analysis()``, writes a
# ``vmap_probe.json`` with the recommended A100 batch_size, and exits
# before the full vmap timing loop. See ``vram/README.md`` for methodology.

if _cli.vmap_probe:
    probe = probe_vmap_memory(
        full_pipeline_from_params,
        params_tree,
        batch_sizes=(1, 4, 16),
        dataset="interferometer",
        model="mge",
        instrument=instrument,
    )
    recommended = recommend_batch_size(probe)
    probe_path = (
        _cli.output_dir
        or legacy_landing_dir(_workspace_root / "results" / "runtime" / "interferometer" / "mge")
    ) / ("vmap_probe_mge_sparse.json" if _cli.use_sparse_operator else "vmap_probe_mge.json")
    write_probe_json(probe, recommended, probe_path)
    print(f"\n  vmap_probe samples: {probe.samples}")
    print(f"  per_replica:        {probe.per_replica_mb:.1f} MB / replica")
    print(f"  recommended batch:  {recommended}")
    print(f"  written to:         {probe_path}")
    sys.exit(0)

# ===================================================================
# PART C — vmap + correctness
# ===================================================================

print("\n--- vmap batched evaluation ---")

_batch_resolved, _batch_source = resolve_vmap_batch(
    "interferometer",
    "mge",
    instrument,
    output_dir=_cli.output_dir
    or legacy_landing_dir(_workspace_root / "results" / "runtime" / "interferometer" / "mge"),
    path="sparse" if _cli.use_sparse_operator else "dense",
    backend=jax.default_backend(),
)
print(f"  vmap batch_size: {_batch_resolved} (source: {_batch_source})")
batch_size = _batch_resolved or 3

parameters = jax.tree_util.tree_map(
    lambda leaf: jnp.broadcast_to(leaf, (batch_size, *leaf.shape)),
    params_tree,
)

vmapped_full = jax.jit(jax.vmap(full_pipeline_from_params))

with timer.section("vmap_first_call"):
    result_vmap = vmapped_full(parameters)
    block(result_vmap)

n_vmap_repeats = 10
with timer.section(f"vmap_steady_x{n_vmap_repeats}"):
    for _ in range(n_vmap_repeats):
        result_vmap = vmapped_full(parameters)
        block(result_vmap)

vmap_batch_time = timer.records[-1][1] / n_vmap_repeats
vmap_per_call = vmap_batch_time / batch_size
vmap_speedup = full_pipeline_per_call / vmap_per_call

print(f"  batch results = {result_vmap}")
print(f"  vmap batch of {batch_size}:   {vmap_batch_time:.6f} s")
print(f"  vmap per call:         {vmap_per_call:.6f} s")
print(f"  single JIT per call:   {full_pipeline_per_call:.6f} s")
print(f"  vmap speedup:          {vmap_speedup:.1f}x faster per likelihood")

# Correctness: full-pipeline JIT must match eager FitInterferometer.log_likelihood
# (NOT figure_of_merit — the analysis.log_likelihood_function returns the
# log-likelihood scalar directly, whereas FitInterferometer.figure_of_merit may
# be a log-evidence when an inversion is present).
np.testing.assert_allclose(
    float(full_result),
    float(log_likelihood_ref),
    rtol=1e-4,
    err_msg="interferometer/mge: JIT log_likelihood does not match eager FitInterferometer",
)
print("  Eager-vs-JIT correctness PASSED")

np.testing.assert_allclose(
    np.array(result_vmap),
    float(full_result),
    rtol=1e-4,
    err_msg="interferometer/mge: JAX vmap likelihood mismatch",
)
print("  vmap-vs-single-JIT correctness PASSED")

# ===================================================================
# PART D — Static memory analysis
# ===================================================================

print("\n--- Static memory analysis ---")

lowered_batched = vmapped_full.lower(parameters)
compiled_batched = lowered_batched.compile()

memory_analysis = compiled_batched.memory_analysis()
print(f"  Output size:  {memory_analysis.output_size_in_bytes / 1024**2:.3f} MB")
print(f"  Temp size:    {memory_analysis.temp_size_in_bytes / 1024**2:.3f} MB")
print(
    f"  Total:        "
    f"{(memory_analysis.output_size_in_bytes + memory_analysis.temp_size_in_bytes) / 1024**2:.3f} MB"
)

# ===================================================================
# JAX Likelihood Function Summary + artefacts
# ===================================================================

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

al_version = al.__version__

print("\n" + "=" * 70)
print(f"JAX LIKELIHOOD FUNCTION SUMMARY — {instrument.upper()} — v{al_version}")
print("=" * 70)
print(f"  Instrument:              {instrument}")
print(f"  Pixel scale:             {pixel_scale} arcsec/pixel")
print(f"  Real-space mask radius:  {mask_radius} arcsec")
print(f"  Real-space grid shape:   {real_space_shape[0]} x {real_space_shape[1]}")
print(f"  Visibilities:            {n_visibilities}")
print(f"  Linear Gaussians:        {n_linear_gaussians}")
print("-" * 70)
print(f"  Eager log_likelihood:    {log_likelihood_ref}")
print(f"  JIT  log_likelihood:     {float(full_result)}")
print("-" * 70)
print(f"  Full pipeline per call:  {full_pipeline_per_call:.6f} s")
print(f"  vmap batch={batch_size} per call:   {vmap_per_call:.6f} s")
print(f"  vmap speedup:            {vmap_speedup:.1f}x")
print("=" * 70)

# --- Save results dictionary ---

likelihood_summary = {
    "autolens_version": al_version,
    "device": device_info_dict(),
    "resources": resources_dict("jax"),
    "instrument": instrument,
    "model": "mge",
    "transformer": _transformer_class.__name__,
    "use_mixed_precision": _cli.use_mixed_precision,
    "configuration": {
        "pixel_scale_arcsec": pixel_scale,
        "mask_radius_arcsec": mask_radius,
        "real_space_shape": list(real_space_shape),
        "visibilities": int(n_visibilities),
        "linear_gaussians": int(n_linear_gaussians),
    },
    "log_likelihood_eager": float(log_likelihood_ref),
    "log_likelihood_jit": float(full_result),
    "full_pipeline_single_jit": full_pipeline_per_call,
    **full_pipeline_median,
    "vmap": {
        "batch_size": batch_size,
        "batch_time": vmap_batch_time,
        "per_call": vmap_per_call,
        "speedup_vs_single_jit": round(vmap_speedup, 1),
    },
    "memory_mb": {
        "output": memory_analysis.output_size_in_bytes / 1024**2,
        "temp": memory_analysis.temp_size_in_bytes / 1024**2,
    },
}

dict_path, chart_path = resolve_output_paths(
    _cli,
    default_dir=_workspace_root / "results" / "runtime" / "interferometer" / "mge",
    default_basename=f"mge_likelihood_summary_{instrument}_v{al_version}",
    # The payload does not record the transformer class; the placement needs it (#442 PR 3b).
    hints={**likelihood_summary, "transformer": _transformer_class.__name__},
)
dict_path.write_text(json.dumps(likelihood_summary, indent=2))
print(f"\n  Results dict saved to: {dict_path}")

# --- Save bar chart ---

labels = [
    "Full pipeline (single JIT)",
    f"vmap batch={batch_size} (per call)",
]
times = [full_pipeline_per_call, vmap_per_call]

fig, ax = plt.subplots(figsize=(10, 3.5))
y_pos = range(len(labels))
bars = ax.barh(y_pos, times, color=["#4C72B0", "#55A868"], edgecolor="white", height=0.55)

for bar, t in zip(bars, times):
    ax.text(
        bar.get_width() + max(times) * 0.01,
        bar.get_y() + bar.get_height() / 2,
        f"{t:.6f} s",
        va="center",
        fontsize=9,
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Time per call (s)", fontsize=11)
fig.suptitle(
    f"MGE Interferometer Likelihood — {instrument.upper()}",
    fontsize=12,
    fontweight="bold",
)
ax.set_title(
    f'AutoLens v{al_version}  |  {pixel_scale}"/px  |  '
    f"{real_space_shape[0]}x{real_space_shape[1]} real-space  |  "
    f"{n_visibilities} visibilities  |  {n_linear_gaussians} Gaussians  |  "
    f"vmap speedup: {vmap_speedup:.1f}x",
    fontsize=9,
)
ax.margins(x=0.2)
fig.tight_layout()

fig.savefig(chart_path, dpi=150)
plt.close(fig)
print(f"  Bar chart saved to:    {chart_path}")


# ===================================================================
# Regression assertion — realistic-scale deterministic log-likelihood
# ===================================================================
#
# Simulator truth parameters via GaussianPrior(mean=truth, sigma=small)
# make the full-pipeline log-likelihood deterministic at the prior median.
# Pinned empirically per instrument; ``None`` means "skip the assertion and
# print the value so it can be pasted in here on a clean run". sma was
# bumped to mask_radius=3.5 in 2026-05-21's INSTRUMENTS refactor — the
# old mask_radius=3.0 value no longer applies and needs re-measuring.
_pinned_drift: list = []
_pinned_expected = None

EXPECTED_LOG_LIKELIHOOD = {
    "sma": None,
    "alma": None,
    "alma_high": None,
}

expected_log_likelihood = EXPECTED_LOG_LIKELIHOOD.get(instrument)
_pinned_expected = expected_log_likelihood

if expected_log_likelihood is None:
    print(
        f"  Regression assertion SKIPPED for {instrument} "
        f"(no pinned value). Eager log_likelihood = {log_likelihood_ref}"
    )
else:
    # mp paths shift the inversion's compute dtype to fp32, which can push the
    # full-pipeline log-likelihood by O(1e-4) relative on this regime. Loosen
    # the rtol when the user asked for mixed precision.
    _regression_rtol = 1e-3 if _cli.use_mixed_precision else 1e-4
    transformer_label = "DFT" if USE_DFT else "NUFFT"
    _rec = check_pinned(log_likelihood_ref, _pinned_expected, label="eager", rtol=_regression_rtol)
    if _rec is not None:
        _pinned_drift.append(_rec)
    _rec = check_pinned(float(full_result), _pinned_expected, label="full", rtol=_regression_rtol)
    if _rec is not None:
        _pinned_drift.append(_rec)
    _rec = check_pinned(
        np.array(result_vmap), _pinned_expected, label="vmap", rtol=_regression_rtol
    )
    if _rec is not None:
        _pinned_drift.append(_rec)


# Pinned-value outcome -> result JSON: profiling records and flags drift,
# never adjudicates library correctness (autolens_workspace_test's remit;
# boundary rule in wiki/campaigns/misc/design_lock_in.md). PyAutoHeart's vitals
# scan reads the pinned_drift field.
record_pinned_check(dict_path, _pinned_expected, _pinned_drift)
if _pinned_expected is not None and not _pinned_drift:
    print("  Pinned-value check PASSED (recorded in result JSON).")


# Parity witness (likelihood-lifecycle 2b, #469): the JIT full pipeline against the eager NumPy
# FitInterferometer computed above on the same dataset (no sparse operator: the dense route, with
# this cell's transformer), model and instance, written beside the row after every timed region.
# Tolerance 1e-8 x |reference| in fp64 (ruling R7), 1e-3 mixed precision.
write_parity_json(
    dict_path.parent,
    log_likelihood=float(full_result),
    reference_log_likelihood=float(figure_of_merit_ref),
    use_mixed_precision=_cli.use_mixed_precision,
    reference_source=(
        "eager NumPy FitInterferometer(xp=np).figure_of_merit in the same process: "
        f"{instrument}, {'TransformerDFT' if USE_DFT else 'TransformerNUFFT'}, "
        f"{n_linear_gaussians} linear Gaussians, same dataset, model and instance"
    ),
    autolens_version=al_version,
    quantity="log_likelihood_function (JIT cell vs eager NumPy dense reference)",
    dataset_type="interferometer",
)

# Fit figure (likelihood-lifecycle 1B): the eager fit, drawn after every timed region and kept as
# fit.png beside this row. Off under AUTOLENS_PROFILING_SMOKE and with --no-fit-png.
render_fit_png(fit, dict_path.parent, dataset_type="interferometer", cli=_cli)
