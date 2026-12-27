"""
Time the gradient of the imaging MGE likelihood on JAX CPU before and after a library change
============================================================================================

The Gaussians of a galaxy share a centre and a shape. The changed library evaluates their shared elliptical
radius once under JAX, so the gradient passes through it once instead of once per Gaussian. Both arms use
the same installed library: the old arm puts back the old property, copied below.

``--measure gradient`` is `jax.value_and_grad` of the likelihood as a search calls it, from one vector.
``--measure vector`` is the likelihood alone. ``--measure instance`` is the gradient when every Gaussian has
its own inputs, so nothing is shared. ``--measure batch`` is the gradient of four models under `vmap`.
``--measure circle`` times nothing: it compares the gradients at the prior medians, where every galaxy is
exactly round, and the old gradient with itself under another compiler setting.
``--measure profile`` splits the gradient call into its XLA operations, forward and backward.

    python scripts/misc/likelihood_breakdown/mge_gradient.py --instrument jwst --output out.json
"""

import argparse
import gzip
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "misc")]

from likelihood_breakdown.psf_image_fft import load_dataset, paired_summary  # noqa: E402

MEASURES = ("gradient", "vector", "instance", "batch", "circle", "profile")


def old_operated_mapping_matrix(self):
    """The JAX branch of `LightProfileLinearObjFuncList.operated_mapping_matrix_override` before the change."""
    columns = []
    for light_profile in self.light_profile_list:
        image_2d = light_profile.image_2d_from(grid=self.grid, xp=self._xp)
        blurring_image_2d = light_profile.image_2d_from(grid=self.blurring_grid, xp=self._xp)
        columns.append(
            self.psf.convolved_image_from(
                image=image_2d, blurring_image=blurring_image_2d, xp=self._xp
            ).array
        )
    return self._xp.stack(columns, axis=1)


def profile_from(compiled, x, repeats=6):
    """Milliseconds per call by pass and JAX primitive, from the JAX profiler's trace."""
    import jax

    names = {}
    for line in compiled.as_text().splitlines():
        found = re.match(r"\s*(?:ROOT )?%?([\w.\-]+) = ", line)
        if found:
            label = re.search(r'op_name="([^"]*)"', line)
            names[found.group(1)] = label.group(1) if label else ""
    with tempfile.TemporaryDirectory() as folder:
        with jax.profiler.trace(folder, create_perfetto_trace=True):
            for _ in range(repeats):
                jax.block_until_ready(compiled(x))
        trace = next(Path(folder).rglob("perfetto_trace.json.gz"))
        events = json.loads(gzip.decompress(trace.read_bytes()))["traceEvents"]
    table = {"forward": {}, "backward": {}}
    for event in events:
        if event.get("ph") == "X" and "hlo_op" in event.get("args", {}):
            label = names.get(event["name"], "")
            rows = table["backward" if "transpose(" in label else "forward"]
            primitive = label.split("/")[-1] or "copy or unnamed"
            rows[primitive] = rows.get(primitive, 0.0) + event["dur"] / 1e3 / repeats
    return {
        direction: {"total": sum(rows.values()), **dict(sorted(rows.items(), key=lambda r: -r[1]))}
        for direction, rows in table.items()
    }


def gradient_difference(old, new):
    """The largest difference of each gradient, relative to the old gradient's largest component."""
    old, new = np.asarray(old), np.asarray(new)
    axes = tuple(range(1, old.ndim))
    return np.max(np.abs(new - old), axis=axes) / np.max(np.abs(old), axis=axes)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--instrument", default="jwst")
    parser.add_argument("--measure", choices=MEASURES, default="gradient")
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_dataset(args.instrument)

    import jax
    import jax.numpy as jnp
    from autofit.jax import register_model
    from autogalaxy.profiles.light.linear.abstract import LightProfileLinearObjFuncList
    from cell_builders.imaging_mge import build_analysis, build_model

    model, analysis = build_model(), build_analysis(dataset)
    register_model(model)

    name = "operated_mapping_matrix_override"
    library = LightProfileLinearObjFuncList.__dict__[name]
    old_operated_mapping_matrix.__name__ = name
    properties = {"new": library, "old": type(library)(old_operated_mapping_matrix)}

    rng = np.random.default_rng(args.seed)
    units = 0.4 + 0.2 * rng.random((args.draws + 1, 4, model.prior_count))
    vectors = np.array(
        [[model.vector_from_unit_vector(list(u)) for u in batch] for batch in units], dtype=float
    )
    if args.measure == "instance":
        instances = [model.instance_from_vector(list(v[0])) for v in vectors]
        structure = jax.tree_util.tree_structure(instances[0])
        inputs = [
            jax.tree_util.tree_unflatten(
                structure, [jnp.asarray(leaf, dtype=float) for leaf in jax.tree_util.tree_leaves(i)]
            )
            for i in instances
        ]
    elif args.measure == "batch":
        inputs = [jnp.asarray(v) for v in vectors]
    else:
        inputs = [jnp.asarray(v[0]) for v in vectors]

    programs, programs_lowered, temporary_mb = {}, {}, {}

    def compiled(arm):
        def from_vector(x):
            return analysis.log_likelihood_function(model.instance_from_vector(x, xp=jnp))

        # A new function for each arm: `jax.jit` would otherwise hand the second arm the first's trace.
        gradient = jax.value_and_grad(lambda x: from_vector(x))
        call = {
            "gradient": lambda x: gradient(x),
            "circle": lambda x: gradient(x),
            "profile": lambda x: gradient(x),
            "vector": lambda x: from_vector(x),
            "instance": lambda x: jax.value_and_grad(
                lambda i: analysis.log_likelihood_function(i), allow_int=True
            )(x),
            "batch": lambda x: jax.vmap(gradient)(x),
        }[args.measure]
        setattr(LightProfileLinearObjFuncList, name, properties[arm])
        lowered = jax.jit(call).lower(inputs[0])
        programs_lowered[arm] = lowered
        programs[arm] = hashlib.sha256(lowered.as_text().encode()).hexdigest()
        out = lowered.compile()
        temporary_mb[arm] = out.memory_analysis().temp_size_in_bytes / 1e6
        return out

    calls = {arm: compiled(arm) for arm in ("old", "new")}
    result = {
        "instrument": args.instrument,
        "measure": args.measure,
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "jax": jax.__version__,
        "image_pixels": int(dataset.data.shape[0]),
        "program_sha256": programs,
        "temporary_memory_mb": temporary_mb,
    }

    if args.measure == "profile":
        for arm in calls:
            jax.block_until_ready(calls[arm](inputs[0]))
        result["milliseconds_by_operation"] = {
            arm: profile_from(calls[arm], inputs[0]) for arm in calls
        }
    elif args.measure == "circle":
        x = np.array(model.physical_values_from_prior_medians, dtype=float)
        gradients = {arm: np.asarray(calls[arm](jnp.asarray(x))[1]) for arm in calls}
        result["gradient_max_relative_difference"] = float(
            gradient_difference([gradients["old"]], [gradients["new"]])[0]
        )
        result["gradient"] = {arm: g.tolist() for arm, g in gradients.items()}
        other = programs_lowered["old"].compile(
            compiler_options={"xla_backend_optimization_level": 0}
        )
        result["old_with_another_compiler_setting"] = float(
            gradient_difference([gradients["old"]], [other(jnp.asarray(x))[1]])[0]
        )
    else:
        block = np.random.default_rng(0).normal(size=(900, 900))
        block = block @ block.T + 900.0 * np.eye(900)

        def timed(arm, x):
            begin = time.perf_counter()
            for _ in range(3):
                np.linalg.cholesky(block)
            reference = time.perf_counter() - begin
            begin = time.perf_counter()
            out = jax.block_until_ready(calls[arm](x))
            return time.perf_counter() - begin, reference, out

        for arm in ("old", "new") * 2:
            timed(arm, inputs[0])
        seconds = {"old": [], "new": []}
        values = {"old": [], "new": []}
        gradients = {"old": [], "new": []}
        reference = []
        for i, x in enumerate(inputs[1:]):
            for arm in ("old", "new") if i % 2 == 0 else ("new", "old"):
                call_s, reference_s, out = timed(arm, x)
                seconds[arm].append(call_s)
                reference.append(reference_s)
                if args.measure != "vector":
                    out, gradient = out
                    leaves = [
                        np.asarray(leaf)
                        for leaf in jax.tree_util.tree_leaves(gradient)
                        if leaf.dtype == np.float64
                    ]
                    gradients[arm].append(np.stack(leaves))
                values[arm].append(np.asarray(out))
        result.update(
            draws=args.draws,
            seed=args.seed,
            **paired_summary(
                seconds["old"], seconds["new"], values["old"], values["new"], reference
            ),
        )
        if args.measure != "vector":
            # One row per model, so a batch is not judged by its largest gradient alone.
            models = args.draws * (4 if args.measure == "batch" else 1)
            old, new = (np.array(gradients[arm]).reshape(models, -1) for arm in ("old", "new"))
            result["gradient_max_relative_difference"] = float(gradient_difference(old, new).max())
        result["calls"] = {
            "seconds": seconds,
            "reference_s": reference,
            "log_likelihood": {arm: np.array(v).tolist() for arm, v in values.items()},
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "calls"}))


if __name__ == "__main__":
    main()
