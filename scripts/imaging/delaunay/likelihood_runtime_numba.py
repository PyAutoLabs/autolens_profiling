"""
Numba CPU Profiling: Delaunay Imaging Likelihood (Runtime)
==========================================================

Profiles the per-evaluation runtime of the **numba CPU sparse-operator**
likelihood for the production Delaunay fiducial — the mesh the large
Euclid-resolution CPU campaigns use:

- Hilbert image-mesh (1250 vertices) placed from the lensed-source adapt image
  (one-off per analysis; passed in via ``al.AdaptImages``).
- ``al.mesh.Delaunay`` source pixelization + split regularization —
  ``AdaptSplit`` by default (what production pairs Delaunay with);
  ``--regularization constant_split`` selects the ``ConstantSplit(1.0)``
  scheme this cell's pre-2026-09-08 rows were measured with.
- MGE-60 linear lens light, Isothermal + shear mass.
- ``dataset.apply_sparse_operator_cpu()`` + ``al.AnalysisImaging(use_jax=False)``
  — the numba route of the workspace ``cpu_fast_modeling.py`` example.

Timed quantities (mirrors ``pixelization_numba.py``):

1. One-off ``apply_sparse_operator_cpu()`` setup cost + operator memory, and
   the one-off Hilbert image-mesh placement.
2. First likelihood call (lazy numba compile; warm-up only — on a COLD numba
   cache the first call is additionally known to return garbage, see the
   ``pixelization_numba.py`` hazard note).
3. Steady-state per-call average of ``analysis.log_likelihood_function``.

Output
------
A legacy name, placed in the mirrored ``results/`` tree by ``_profile_cli`` (#442):
``results/runtime/imaging/delaunay_numba/delaunay_numba_likelihood_summary_<instrument>_v<version>.json``
(the runtime variant writes no per-step chart — see the breakdown sibling).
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

_sys.path.insert(0, str(_profiling_root()))

# The CLI is parsed and the thread environment pinned BEFORE numpy is imported:
# OpenBLAS / MKL read their thread-count variables once, when the shared library
# loads, so pinning after `import numpy` has no effect on the pools the timings
# actually run through. Both modules are stdlib-only at import time.
from _production_config import (
    numba_worker_route_pin as _numba_worker_route_pin,
)
from _production_config import (  # noqa: E402
    observe_thread_env as _observe_thread_env,
)
from _production_config import (
    pin_thread_env as _pin_thread_env,
)
from _profile_cli import parse_profile_cli as _parse_profile_cli  # noqa: E402

_cli = _parse_profile_cli()

thread_env = _pin_thread_env(1) if _cli.variant == "production" else _observe_thread_env()

import argparse as _argparse  # noqa: E402

# ``--mesh-class delaunay_nn`` builds ``al.mesh.DelaunayNN`` (Sibson natural-neighbour weights) in
# place of ``al.mesh.Delaunay``, everything else unchanged: the numba CPU leg of the
# ``imaging/delaunay_nn`` cells (likelihood-lifecycle 2a). Its rows belong to the delaunay_nn
# variant, which the legacy name does not encode, so it needs an explicit ``--output-path``.
# It is read here, before numpy / numba are imported, because of the pin below.
_mesh_parser = _argparse.ArgumentParser(add_help=False)
_mesh_parser.add_argument("--mesh-class", choices=("delaunay", "delaunay_nn"), default="delaunay")
MESH_CLASS = _mesh_parser.parse_known_args()[0].mesh_class
if MESH_CLASS == "delaunay_nn" and _cli.output_path is None:
    raise SystemExit("--mesh-class delaunay_nn needs --output-path (the legacy name says delaunay)")

# DelaunayNN runs the numba Sibson interpolator, a ``prange`` kernel. Production runs it inside
# Nautilus' multiprocessing workers, which take its serial compilation (PyAutoArray#677), so the
# production variant pins NUMBA_NUM_THREADS=1 now (numba reads it once, at import) and forces the
# worker route after the imports: ``_production_config.numba_worker_route_pin``,
# autolens_profiling#519. Plain Delaunay runs no prange kernel and is left exactly as it was.
numba_worker_route = (
    _numba_worker_route_pin()
    if MESH_CLASS == "delaunay_nn" and _cli.variant == "production"
    else None
)
import json
import os

# AUTOLENS_PROFILING_SMOKE=1 short-circuit (CI lint smoke).
import os as _smoke_os
import sys as _smoke_sys
import time
from contextlib import contextmanager
from pathlib import Path

import autofit as af
import autolens as al
import numpy as np

if numba_worker_route is not None:
    from _production_config import apply_numba_worker_route  # noqa: E402

    apply_numba_worker_route(numba_worker_route)

if _smoke_os.environ.get("AUTOLENS_PROFILING_SMOKE") == "1":
    print(f"[smoke] {__file__}: imports + module setup OK; exiting.")
    _smoke_sys.exit(0)

from simulators.imaging import INSTRUMENTS  # noqa: E402

from _adapt_image_util import adapt_image_for_dataset  # noqa: E402
from _production_config import (  # noqa: E402
    adapt_image_capped,
    adapt_images_for,
    analysis_settings,
    apply_production_over_sampling,
    iid_instances,
    mge_lens_bulge,
    numpy_dense_twin,
    positions_likelihood,
    preset_for,
    production_image_mesh_grid,
    production_mesh,
    production_model,
    production_standard_data,
    regularization_model,
    standard_size_preset,
    timing_summary,
    witness_for,
    witness_verdict,
)
from _profile_cli import (  # noqa: E402
    auto_simulate_if_missing,
    check_pinned,
    delaunay_regularization,
    device_info_dict,
    record_pinned_check,
    render_fit_png,
    requested_source_pixels,
    resolve_output_paths,
    resources_dict,
    write_parity_json,
)

instrument = _cli.instrument or "euclid"  # default; override via --instrument


# ``--standard-size`` (likelihood-lifecycle phase 2): the production preset at the standard
# source-pixel count, for every instrument (``standard_size_preset``; jwst / ao borrow the hst
# reference). The preset records why in ``size_override``, which retires its pin and witness.
if _cli.standard_size:
    if _cli.variant != "production":
        raise SystemExit("--standard-size resizes the production preset; it has no legacy form")
    preset = standard_size_preset("delaunay_numba", instrument)
else:
    preset = preset_for("delaunay_numba", instrument=instrument, variant=_cli.variant)
_requested_pixels = requested_source_pixels(_cli, MESH_CLASS) if _cli.standard_size else None

print(f"\n--- Preset [{preset.name} / {preset.variant}] ---")
print(f"  {preset.provenance}")
if thread_env["overridden"]:
    print(f"  WARNING: thread env overridden from {thread_env['overridden']} to 1.")

if _cli.use_mixed_precision:
    print("NOTE: --use-mixed-precision has no effect on the numba CPU path (fp64 numpy).")


class Timer:
    """Accumulates named timing measurements and prints them."""

    def __init__(self):
        self.records: list[tuple[str, float]] = []

    @contextmanager
    def section(self, label: str):
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        self.records.append((label, elapsed))
        print(f"  [{label}] {elapsed:.4f} s")


timer = Timer()

# ===================================================================
# PART A — Setup (mirrors the JAX delaunay.py fiducial)
# ===================================================================

print(f"\n--- Dataset loading & masking [{instrument}] ---")

_workspace_root = _profiling_root()
pixel_scale = INSTRUMENTS[instrument]["pixel_scale"]
dataset_path = Path("dataset") / "imaging" / instrument

auto_simulate_if_missing(
    dataset_path,
    dataset_type="imaging",
    instrument=instrument,
    workspace_root=_workspace_root,
)

with timer.section("dataset_load"):
    dataset = al.Imaging.from_fits(
        data_path=dataset_path / "data.fits",
        psf_path=dataset_path / "psf.fits",
        noise_map_path=dataset_path / "noise_map.fits",
        pixel_scales=pixel_scale,
    )

with timer.section("mask_and_oversample"):
    mask_radius = 3.5

    mask = al.Mask2D.circular(
        shape_native=dataset.shape_native,
        pixel_scales=dataset.pixel_scales,
        radius=mask_radius,
    )

    dataset = dataset.apply_mask(mask=mask)

    if preset.production_data:
        # --standard-size: production's data (human ruling 2026-10-24): the subtracted S/N
        # adapt image, the over-sampling cut on the UNCAPPED map, the cap for the mesh and
        # regularization only — the one construction the JAX standard-size cells share.
        dataset, adapt_image, _production_data_record = production_standard_data(
            dataset, dataset_path, preset, sparse="cpu"
        )
    else:
        _production_data_record = None
        # The source adapt image, capped at the preset's S/N if it has one — the
        # same map that drives the Hilbert mesh, the adaptive regularization AND the
        # pixelization over-sampling rule, exactly as production.
        adapt_image = adapt_image_capped(
            adapt_image_for_dataset(dataset_path=dataset_path, dataset=dataset),
            preset,
        )

        # Light-profile radial bins, then the S/N-driven pixelization map, then the
        # sparse CPU operator — production's order. `apply_over_sampling` returns a
        # fresh `Imaging` that drops the precomputed operator, so it is re-applied
        # last or the fit silently falls back to the dense inversion.
        dataset = apply_production_over_sampling(dataset, adapt_image, preset)

with timer.section("apply_sparse_operator_cpu"):
    dataset = dataset.apply_sparse_operator_cpu()

sparse_operator_setup_s = timer.records[-1][1]

_op = dataset.sparse_operator
sparse_operator_nbytes = int(
    _op.psf_precision_operator_sparse.nbytes + _op.indexes.nbytes + _op.lengths.nbytes
)
print(f"  sparse operator memory: {sparse_operator_nbytes / 1024**2:.1f} MB")

# ---------------------------------------------------------------------------
# Adapt image + Hilbert image mesh (one-off per analysis — vertices are passed
# to the fit via AdaptImages, not recomputed per evaluation)
# ---------------------------------------------------------------------------

print("\n--- Adapt image + Hilbert image mesh ---")

with timer.section("image_mesh_hilbert"):
    # The preset's Hilbert mesh plus its zeroed circle-edge points (the one definition the
    # JAX standard-size cells share: _production_config.production_image_mesh_grid).
    image_plane_mesh_grid = production_image_mesh_grid(dataset, adapt_image, preset, mask_radius)

n_mesh_vertices = int(image_plane_mesh_grid.shape[0])
hilbert_mesh_s = timer.records[-1][1]
print(f"  Mesh vertices placed: {image_plane_mesh_grid.shape[0]}")

# ---------------------------------------------------------------------------
# Model construction — same fiducial as the JAX delaunay cell
# ---------------------------------------------------------------------------

print("\n--- Model construction ---")

with timer.section("model_build"):
    # The cell model: the preset's MGE lens light, Isothermal + shear mass and this source
    # pixelization, from the one definition the JAX standard-size cells share
    # (_production_config.production_model; human ruling N1 on #456).
    mesh = production_mesh(
        preset,
        n_vertices=n_mesh_vertices,
        mesh_class=al.mesh.DelaunayNN if MESH_CLASS == "delaunay_nn" else al.mesh.Delaunay,
    )
    # Production samples the regularization coefficients (a free AdaptSplit with the production
    # priors); `--variant legacy` keeps #232's fixed `--regularization` choice.
    if preset.variant == "production":
        regularization = None  # production_model makes the free AdaptSplit after the lens priors
        reg_scheme = preset.regularization
        reg_provenance = preset.as_json()["regularization"]
    else:
        reg_scheme, regularization, reg_provenance = delaunay_regularization(_cli)
    model = production_model(preset, mask_radius, mesh, regularization=regularization)

print(f"  Total free parameters: {model.total_free_parameters}")
print(f"  Regularization: {reg_scheme} ({reg_provenance})")

# The instance sequence. Production's Nautilus pool hands each worker draws
# that are, from that worker's point of view, unrelated — so the profiled stream
# is `--n-instances` iid draws from the central 20 % of every prior. Repeating
# one instance instead lets the NNLS cross-evaluation warm-start memo seed
# itself from a 100 %-correct previous solve, which production never gets. The
# legacy variant keeps the single prior-median instance the historic rows used.
n_instances = max(int(_cli.n_instances), 2 + int(_cli.cold_evals))
n_cold = int(_cli.cold_evals)

with timer.section("instance_sequence"):
    if preset.sequence == "iid":
        instances = iid_instances(model, n_instances, preset)
    else:
        _median = model.instance_from_vector(vector=model.physical_values_from_prior_medians)
        instances = [_median] * n_instances

instance = instances[0]

# `--memo` only applies to the production variant: the legacy variant must
# leave both memo gates untouched (`library_default`), because the historic rows
# it exists to reproduce were measured with the library default (`true`).
memo = _cli.memo if preset.variant == "production" else preset.memo

settings, memo_provenance = analysis_settings(preset, memo)
print(
    f"  memo: requested {memo_provenance['requested']}, "
    f"Settings.nnls_warm_start_memo={memo_provenance['settings_nnls_warm_start_memo']}, "
    f"AUTOARRAY_NNLS_WARM_START={memo_provenance['env_AUTOARRAY_NNLS_WARM_START']}"
)

# The Euclid stage carries a positions penalty; the subhalo `source_pix[2]`
# stage does not. It is a per-evaluation cost (the positions are ray-traced
# every call), so it belongs inside the timed likelihood.
positions_lh = positions_likelihood(
    preset,
    dataset_path=dataset_path,
    tracer=al.Tracer(galaxies=list(instance.galaxies), fields=[instance.fields]),
)
positions_likelihood_list = [positions_lh] if positions_lh is not None else None
if positions_lh is not None:
    print(
        f"  positions penalty: {len(positions_lh.positions)} images, "
        f"threshold {positions_lh.threshold:.4f}"
    )


def analysis_for(one_instance):
    """A fresh `AnalysisImaging` for one instance of the sequence.

    The adapt-image dicts are keyed on the instance's own source-galaxy object,
    so they cannot be shared across the sequence. The adapt image is passed
    unconditionally — `ConstantSplit` ignores it, so the variants differ only in
    the scheme.
    """
    return al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images_for(
            one_instance,
            image_plane_mesh_grid=image_plane_mesh_grid,
            adapt_image=adapt_image,
        ),
        positions_likelihood_list=positions_likelihood_list,
        settings=settings,
        use_jax=False,
    )


adapt_images = adapt_images_for(
    instance,
    image_plane_mesh_grid=image_plane_mesh_grid,
    adapt_image=adapt_image,
)

n_image_pixels = dataset.data.shape[0]
n_over_sampled_pixels = dataset.grids.lp.over_sampled.shape[0]
n_source_pixels = n_mesh_vertices

print("\n--- Configuration (determines run time) ---")
print(f"  Instrument:              {instrument}")
print(f"  Pixel scale:             {pixel_scale} arcsec/pixel")
print(f"  Mask radius:             {mask_radius} arcsec")
print(f"  Image pixels (masked):   {n_image_pixels}")
print(f"  Over-sampled pixels:     {n_over_sampled_pixels}")
print(f"  Delaunay vertices:       {n_source_pixels}")
print(f"  OMP_NUM_THREADS:         {os.environ.get('OMP_NUM_THREADS', '(unset)')}")

# ===================================================================
# PART B — Likelihood evaluation (numba CPU path)
# ===================================================================

print("\n--- Likelihood evaluation (use_jax=False) ---")

analysis = analysis_for(instance)

# ``--properties`` runs the six likelihood checks (scripts/misc/hazards) and exits before any timing.
from hazards import property_cell as _property_cell  # noqa: E402

if _property_cell.properties_requested():
    _property_cell.run_properties(
        model,
        _property_cell.PerModelAnalysis(analysis_for),
        _property_cell.imaging_truth_vector(model),
        point="simulator_truth",
        point_description="The true lens mass and shear of the simulated image, with the lens "
        "light centred on the lens and as elongated as the simulated bulge",
        dataset_type="imaging",
        variant="delaunay",
        instrument=instrument,
        setup_id="numba_cpu_sparse_fp64",
        path=_cli.output_path,
        configuration={"preset": preset.name, "variant": preset.variant, "memo": memo},
    )
    _sys.exit(0)

from autoarray.inversion.inversion.imaging_numba.sparse import (  # noqa: E402
    InversionImagingSparseNumba,
)

fit_check = analysis.fit_from(instance=instance)
assert isinstance(fit_check.inversion, InversionImagingSparseNumba), (
    f"Expected InversionImagingSparseNumba, got {type(fit_check.inversion).__name__} — "
    "the numba sparse-operator path is not engaged."
)
print(f"  inversion class: {type(fit_check.inversion).__name__} (numba sparse path confirmed)")
del fit_check

# One timed evaluation per instance of the sequence. Instance 0 is warm-up only
# and is discarded: it pays the lazy numba compilation of every jitted kernel,
# and on a COLD numba cache the first call of `psf_weighted_data_from` returns
# uninitialized-memory garbage (~1e299). Instances 1..n_cold are the cold
# evaluations — the quantity comparable to PyAutoFit's logged "Log Likelihood
# Function Evaluation Time" — and the rest are warm.
per_eval_s: list[float] = []
log_likelihoods: list[float] = []

for _index, _one_instance in enumerate(instances):
    _analysis = analysis if _index == 0 else analysis_for(_one_instance)
    _start = time.perf_counter()
    _ll = _analysis.log_likelihood_function(instance=_one_instance)
    per_eval_s.append(time.perf_counter() - _start)
    log_likelihoods.append(float(_ll))
    if _index == 0:
        print(f"  [instance 0 warm-up] {per_eval_s[0]:.4f} s (log_likelihood = {_ll})")
    elif _index <= n_cold:
        print(f"  [instance {_index} cold] {per_eval_s[_index]:.4f} s")

first_call_s = per_eval_s[0]
first_call_finite = bool(np.isfinite(log_likelihoods[0]))
if not first_call_finite:
    print("  WARNING: first call non-finite (known cold-numba-cache first-call hazard).")

timing = timing_summary(per_eval_s, n_cold=n_cold)
per_call = timing["warm_iid_median_s"]  # headline: the warm iid MEDIAN
log_likelihood = log_likelihoods[-1]

print(f"  cold eval median:   {timing['cold_eval_median_s']:.6f} s (n = {timing['n_cold']})")
print(f"  warm iid median:    {timing['warm_iid_median_s']:.6f} s (n = {timing['n_warm']})")
print(f"  warm iid mean:      {timing['warm_iid_mean_s']:.6f} s")

# P5 (#362 fix phase 6): PASS / FAIL only on a reference host class, else INCONCLUSIVE.
witness = witness_for(
    preset, timing["cold_eval_median_s"], instrument, _cli.config_name, mesh_class=MESH_CLASS
)
if witness.get("verdict") in ("PASS", "FAIL", "INCONCLUSIVE"):
    print(
        f"  witness vs production job {witness['job']} "
        f"({witness['reference_cold_eval_s']} s, x{witness['factor']}): {witness['verdict']}"
        f" ({witness['reason']})"
    )

# NOTE: the Delaunay numba likelihood is bistable at the ~1e-8 relative level
# (summation-order nondeterminism). Under an iid sequence every draw is a
# different model, so there is no repeat-spread to measure; the legacy variant,
# which does repeat one instance, still asserts determinism at 1e-7.
_ll_arr = np.array(log_likelihoods[1:])
if preset.sequence == "iid":
    log_likelihood_spread = None
else:
    log_likelihood_spread = float(np.max(_ll_arr) - np.min(_ll_arr))
    np.testing.assert_allclose(
        _ll_arr,
        float(log_likelihood),
        rtol=1e-7,
        err_msg="numba CPU likelihood is not deterministic across repeats of one instance",
    )
    print(f"  repeat spread: {log_likelihood_spread:.3e}")

# ===================================================================
# Summary + JSON
# ===================================================================

al_version = al.__version__

print("\n" + "=" * 70)
print(f"NUMBA CPU DELAUNAY LIKELIHOOD SUMMARY — {instrument.upper()} — v{al_version}")
print("=" * 70)
print(f"  Sparse operator setup:      {sparse_operator_setup_s:>12.4f} s (one-off)")
print(f"  Sparse operator memory:     {sparse_operator_nbytes / 1024**2:>12.1f} MB")
print(f"  Hilbert image mesh:         {hilbert_mesh_s:>12.4f} s (one-off)")
print(f"  Warm-up (numba compile):    {first_call_s:>12.4f} s (discarded)")
print(f"  Cold eval median:           {timing['cold_eval_median_s']:>12.6f} s")
print(f"  Warm iid median per call:   {per_call:>12.6f} s")
print(f"  Warm iid mean per call:     {timing['warm_iid_mean_s']:>12.6f} s")
print("=" * 70)

likelihood_summary = {
    "autolens_version": al_version,
    "device": device_info_dict(),
    "resources": resources_dict("numba"),
    "instrument": instrument,
    "configuration": {
        **preset.as_json(),
        "pixel_scale_arcsec": pixel_scale,
        "mask_radius_arcsec": mask_radius,
        "image_pixels_masked": int(n_image_pixels),
        "over_sampled_pixels": int(n_over_sampled_pixels),
        "mesh_shape": [n_mesh_vertices],
        "source_pixels": int(n_source_pixels),
        # ``--standard-size``: what was asked for (1250 / 1225); the count built is above.
        "source_pixels_requested": _requested_pixels,
        "standard_size": bool(_cli.standard_size),
        **(
            {"production_data_record": _production_data_record}
            if _production_data_record is not None
            else {}
        ),
        "mesh_class": MESH_CLASS,
        "inversion_path": "sparse_numba",
        "use_jax": False,
        "n_instances": n_instances,
        "thread_env": thread_env,
        **({"numba_worker_route": numba_worker_route} if numba_worker_route is not None else {}),
        "memo_provenance": memo_provenance,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", None),
    },
    # Regularization scheme + coefficients. Pre-2026-09-08 rows carry the flat
    # string ``configuration.regularization = "constant_split"`` instead.
    "regularization": reg_provenance,
    # Headline key aggregate.py reads. Since 2026-09-08 it is the warm iid
    # MEDIAN, not the arithmetic mean of ten repeats of one instance — the
    # pre-#235 rows are a different quantity and are not comparable.
    "full_pipeline_single_jit": per_call,
    **timing,
    "witness": witness,
    "first_call_incl_numba_compile_s": first_call_s,
    "first_call_finite": first_call_finite,
    "sparse_operator_setup_s": sparse_operator_setup_s,
    "sparse_operator_nbytes": sparse_operator_nbytes,
    "hilbert_image_mesh_s": hilbert_mesh_s,
    "log_likelihood": float(log_likelihood),
    "log_likelihood_sequence": log_likelihoods,
    "log_likelihood_repeat_spread": log_likelihood_spread,
}

dict_path, chart_path = resolve_output_paths(
    _cli,
    default_dir=_workspace_root / "results" / "runtime" / "imaging" / "delaunay_numba",
    # `--variant legacy` writes its own basename so a legacy row can never
    # overwrite (or be mistaken for) the production row of the same instrument.
    default_basename=(
        f"delaunay_numba_likelihood_summary_{instrument}"
        f"{'' if preset.variant == 'production' else '_' + preset.variant}"
        f"_v{al_version}"
    ),
    hints=likelihood_summary,
)
dict_path.write_text(json.dumps(likelihood_summary, indent=2))
print(f"\n  Results dict saved to: {dict_path}")
print(f"  Bar chart path:        {chart_path} (no per-step chart in runtime variant)")

# ===================================================================
# Pinned-value drift record (soft — profiling records drift, never adjudicates
# correctness; boundary rule in wiki/campaigns/misc/design_lock_in.md).
# ===================================================================

_pinned_drift: list = []

# Keyed by variant, then instrument, then (legacy only) `--regularization`.
#
# Every pre-2026-09-08 pin is GONE, not moved: autolens_profiling#235 replaced
# this cell's fiducial with the production configuration per instrument (Euclid
# `vis_pix`: Hilbert 500 + 30 zeroed edge points, weights 3.5/0.01, free
# AdaptSplit sampled from the production priors, MGE 20x2, the S/N>3 4/2
# pixelization map, a positions penalty; HST `source_pix[2]`: Hilbert 1250 + 30,
# S/N-3-capped adapt image, free AdaptSplit, MGE 30x2), and the stream became
# iid rather than one prior-median draw repeated. The old values —
#
#   constant_split  euclid 7215.3687893658935   hst 29090.527192092646
#   adapt_split     euclid 5579.104036561161    hst 29212.44050977029  (#232)
#
# describe a model that no longer exists here; they are recorded in
# `wiki/campaigns/imaging/production_representative_cells.md`. The `legacy` variant is
# the closest thing that remains, and it no longer reproduces them exactly
# either: the light-profile radial bins moved from [4, 2, 1] to [4, 2, 2]
# repo-wide (sub-size 1 causes gradient issues).
#
# Delaunay repeats are bistable at the ~1e-8 relative level (summation-order
# nondeterminism) — rtol=1e-6 covers it. A missing entry resolves to None and
# skips the check, printing the measured value to paste back in.
# Pinned 2026-09-08 from this cell's first production run per instrument on the
# local WSL host (fp64 numba sparse path, threads pinned to 1, memo off,
# --n-instances 20 --cold-evals 3, seed 235): the value is the LAST instance of
# the seeded iid sequence, so it is a deterministic function of
# (model, seed, n_instances). Libraries: PyAutoArray 47a00e8c, PyAutoFit
# 08207bad0, PyAutoGalaxy ec5ce75d, PyAutoLens 08a05858a, PyAutoNerves 0e7163b,
# autolens 2026.8.17.1.
#
# Euclid RE-PINNED 2026-09-08 (autolens_profiling#237): the Euclid presets'
# light-profile radial bins moved from `[4, 2, 2]` to `[4, 4, 2]`, following
# euclid_strong_lens_modeling_pipeline#56 (`util.py:931-937`) — sub-size 2 in
# the 0.1-0.3" annulus under-integrates a compact source. Over-sampled pixels
# 15424 -> 15664. A control run of `likelihood_runtime/delaunay_numba.py` with
# the Euclid presets put back to `[4, 2, 2]`, on the same libraries, re-PASSED
# its old pin unchanged, so the whole move is the bin change, none of it drift. HST is
# untouched (subhalo_validation still runs `[4, 2, 2]`).
EXPECTED_LOG_LIKELIHOOD: dict[str, dict] = {
    "production": {
        "euclid": 5818.189684514178,
        "hst": 23996.231413329842,
    },
    "legacy": {},
}

if preset.variant == "production":
    _pinned_expected = EXPECTED_LOG_LIKELIHOOD["production"].get(instrument)
else:
    _pinned_expected = EXPECTED_LOG_LIKELIHOOD["legacy"].get(instrument, {}).get(reg_scheme)

if preset.size_override is not None or MESH_CLASS == "delaunay_nn":
    # The pins describe the production preset as recorded (Delaunay mesh); not this one.
    print(f"  Pinned check SKIPPED: {preset.size_override or 'DelaunayNN mesh'}")
    _pinned_expected = None

if _pinned_expected is None:
    print(
        f"  Pinned check SKIPPED for {instrument}/{reg_scheme} (no pinned value). "
        f"log_likelihood = {float(log_likelihood)!r}"
    )
else:
    _rec = check_pinned(float(log_likelihood), _pinned_expected, label="numba_cpu", rtol=1e-6)
    if _rec is not None:
        _pinned_drift.append(_rec)

record_pinned_check(dict_path, _pinned_expected, _pinned_drift)
if _pinned_expected is not None and not _pinned_drift:
    print("  Pinned-value check PASSED (recorded in result JSON).")


# Parity witness (likelihood-lifecycle 2a): the numba sparse likelihood at the profiled instance
# against the eager NumPy dense-mapping likelihood (``numpy_dense_twin``: no sparse operator,
# ``xp=np``) on the same dataset, mesh, model and instance, both evaluated after every timed region
# and written beside the row (the placement and guards of fit.png).
try:
    _parity_cell = float(analysis.log_likelihood_function(instance=instance))
    _parity_reference_analysis = al.AnalysisImaging(
        dataset=numpy_dense_twin(dataset),
        adapt_images=adapt_images_for(
            instance, image_plane_mesh_grid=image_plane_mesh_grid, adapt_image=adapt_image
        ),
        positions_likelihood_list=positions_likelihood_list,
        settings=settings,
        use_jax=False,
    )
    _parity_reference = float(_parity_reference_analysis.log_likelihood_function(instance=instance))
except Exception as _exc:  # noqa: BLE001 — a failed reference must not cost the row
    print(f"  WARNING: parity reference failed: {type(_exc).__name__}: {_exc}")
    _parity_cell = _parity_reference = float("nan")
write_parity_json(
    dict_path.parent,
    log_likelihood=_parity_cell,
    reference_log_likelihood=_parity_reference,
    use_mixed_precision=False,
    reference_source=(
        "eager NumPy dense-mapping al.AnalysisImaging(use_jax=False, no sparse operator) in the "
        f"same process: {instrument}, {n_source_pixels} source pixels, same dataset, mesh, "
        "model and instance"
    ),
    autolens_version=al_version,
    source_pixels=int(n_source_pixels),
    source_pixels_requested=_requested_pixels,
    quantity="log_likelihood_function (the cell's figure of merit, incl. any positions penalty)",
)


# Fit figure (likelihood-lifecycle 1B): the numba fit at the first profiled instance (the setup
# guard's fit, rebuilt here because the guard drops it), drawn after every timed region and kept
# as fit.png beside this row. Off under AUTOLENS_PROFILING_SMOKE and with --no-fit-png.
render_fit_png(
    analysis.fit_from(instance=instance), dict_path.parent, dataset_type="imaging", cli=_cli
)
