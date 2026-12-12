"""MACS J0416 family scaling: the solved arm's JIT cost at the first N families (#555).

Run from the profiling checkout root with the CPU environment active::

    python <this folder>/measure.py source_plane 1 f01.json
    python <this folder>/measure.py image_plane 1 f01.json   # certified solver, fallback settings

Builds the solved likelihood of ``cluster_standard`` (``--instrument macs_j0416``) on the first N
families, then times lowering, compilation, the first call and the warm median (200 calls for
the source plane, 20 for the image plane, after five warm-ups), and compares the JIT value with
the eager NumPy value of the same model. It writes one JSON with the HLO size, the in-process
peak RSS (``resources``) and the standard ``device`` provenance block. Only the solved arm is
compiled: the full runtime row also compiles the plain arm and a vmap.
"""

import json
import sys
import time
from pathlib import Path

root = Path.cwd()
sys.path[:0] = [str(root), str(root / "scripts/misc")]
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import autolens as al  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from autofit.jax import register_model  # noqa: E402
from likelihood_breakdown import cluster_standard as cluster  # noqa: E402
from likelihood_breakdown import timing  # noqa: E402

from _profile_cli import device_info_dict, resources_dict  # noqa: E402

likelihood, n_families, output = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
cell = cluster.load_cell(root, "macs_j0416", n_families=n_families)
solver, settings = None, None
if likelihood == "image_plane":
    settings = cluster.solver_settings(True, "macs_j0416")
    solver = cluster.build_solver(settings, point_solver="certified", certified_settings="fallback")
model = cluster.model(cell, solved=True, point_centres=[None] * n_families)
register_model(model)
params = jnp.asarray(model.physical_values_from_prior_medians)
instance = model.instance_from_vector(vector=model.physical_values_from_prior_medians)
assert jax.default_backend() == "cpu" and params.dtype == jnp.float64

eager_analyses = cluster.analyses(cell, likelihood, "solved", solver, use_jax=False)
t0 = time.perf_counter()
eager = float(sum(a.log_likelihood_function(instance=instance) for a in eager_analyses))
eager_s = time.perf_counter() - t0
print(f"eager NumPy log L {eager!r} ({eager_s:.2f} s)", flush=True)

full = cluster.summed_likelihood(
    model, cluster.analyses(cell, likelihood, "solved", solver, use_jax=True)
)
t0 = time.perf_counter()
lowered = jax.jit(full).lower(params)
lower_s = time.perf_counter() - t0
hlo_chars = len(lowered.as_text())
t0 = time.perf_counter()
compiled = lowered.compile()
compile_s = time.perf_counter() - t0
t0 = time.perf_counter()
value = float(compiled(params))
first_call_s = time.perf_counter() - t0
print(f"lower {lower_s:.1f} s, compile {compile_s:.1f} s, JIT log L {value!r}", flush=True)
steady = timing.steady_median_profile(
    compiled, params, n_warm=5, n_timed=cluster.headline_n_timed("macs_j0416", likelihood)
)
print(f"warm median {steady['median_s'] * 1e3:.2f} ms", flush=True)

status = None
if likelihood == "image_plane":
    fits = [a.fit_from(instance=instance) for a in eager_analyses]
    centres = [[float(v) for v in f.positions.source_plane_coordinate] for f in fits]
    tracer = al.Tracer(galaxies=list(instance.galaxies), cosmology=cell["cosmology"])
    status = cluster.certified_solve_status(cell, solver, tracer, centres)

result = {
    "experiment": "macs_j0416 family scaling (autolens_profiling#555)",
    "instrument": "macs_j0416",
    "likelihood": likelihood,
    "fit_positions_cls": cluster.FIT_CLASS_NAMES[likelihood]["solved"],
    "arm": "solved only (no plain arm, no vmap)",
    "n_families": n_families,
    "families": [d.name for d in cell["dataset_list"]],
    "n_images": int(sum(len(p) for p in cell["positions_list"])),
    "n_planes": len(cell["tracer"].planes),
    "n_mass_profiles": cell["n_mass_profiles"],
    "free_parameters": int(model.prior_count),
    "solver": cluster.settings_record(settings) if settings else None,
    "certified_settings": "fallback" if settings else None,
    "eager_log_likelihood": eager,
    "eager_single_call_s": eager_s,
    "log_likelihood_jit": value,
    "jax_numpy_abs_diff": abs(value - eager) if np.isfinite(value) else None,
    "lower_s": lower_s,
    "compile_s": compile_s,
    "first_call_s": first_call_s,
    "hlo_text_chars": hlo_chars,
    "steady": steady,
    "certified_solve_status": status,
    "gallery_revision": cell["gallery_revision"],
    "inputs": cell["inputs"],
    "resources": resources_dict("jax"),
    "device": device_info_dict(),
}
output.write_text(json.dumps(result, indent=2, default=float) + "\n")
print(f"wrote {output}", flush=True)
