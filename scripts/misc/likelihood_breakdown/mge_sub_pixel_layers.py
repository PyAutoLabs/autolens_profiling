"""
The sub-pixel average of Gaussian-light images on JAX, old against new, on the whole likelihood
================================================================================================

A paired comparison for the imaging Gaussian-light (MGE) likelihood. `new` is PyAutoGalaxy on the branch
`adaptation/shared-radii-sub-pixels`, which averages each pixel's sub-pixels while it evaluates a Gaussian.
`old` is what it replaced, kept here: it stores the over-sampled image of every Gaussian and then bins it.
The plan and the rule are in `wiki/research/adaptation_mge_mapping_matrix.md`.

Both are compiled once, before anything is timed. Then every draw is evaluated with both, the order
swapped every draw, with a fixed factorisation timed before each call.

    python scripts/misc/likelihood_breakdown/mge_sub_pixel_layers.py --instrument jwst --draws 20 \
        --seed 8000 --output out.json

`--measure` picks the call: `vector` (parameters in, log likelihood out, as a search calls it), `instance`
(as `likelihood_runtime.py` calls it, with every Gaussian's centre a separate input), `gradient` (value and
gradient) or `batch` (four models at once with `vmap`). `--sub-sizes` replaces the over-sampling of the
cell, from the centre outwards.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from psf_image_fft import load_dataset, paired_summary

MEASURES = ("vector", "instance", "gradient", "batch")


def old_image_slim_list_from(self, grid, light_profile_list, xp=np):
    """`_shared_eccentric_radii_image_slim_list_from` before the change."""
    first = light_profile_list[0]
    transformed = first.transformed_to_reference_frame_grid_from(grid.over_sampled, xp)
    radii = first.eccentric_radii_grid_from(grid=transformed, xp=xp)
    return [
        grid.over_sampler.binned_array_2d_from(
            array=profile.image_2d_via_radii_from(radii, xp), xp=xp
        ).slim.array
        for profile in light_profile_list
    ]


def median_interval(old, new, seed=0):
    """A 95% bootstrap interval for the median saving over the pairs."""
    saving = 1.0 - np.asarray(new) / np.asarray(old)
    picks = np.random.default_rng(seed).integers(0, saving.size, size=(4000, saving.size))
    return [float(x) for x in np.percentile(np.median(saving[picks], axis=1), [2.5, 97.5])]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--instrument", default="jwst")
    parser.add_argument("--measure", choices=MEASURES, default="vector")
    parser.add_argument("--sub-sizes", type=int, nargs=3, default=None)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--seed", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()

    dataset = load_dataset(args.instrument)

    import autogalaxy
    import autolens as al
    import jax
    import jax.numpy as jnp
    from autofit.jax import register_model
    from autogalaxy.profiles.light.linear.abstract import LightProfileLinearObjFuncList
    from cell_builders.imaging_mge import build_analysis, build_model

    if args.sub_sizes is not None:
        dataset = dataset.apply_over_sampling(
            over_sample_size_lp=al.util.over_sample.over_sample_size_via_radial_bins_from(
                grid=dataset.grid,
                sub_size_list=args.sub_sizes,
                radial_list=[0.1, 0.3],
                centre_list=[(0.0, 0.0)],
            )
        )

    name = "_shared_eccentric_radii_image_slim_list_from"
    library = getattr(LightProfileLinearObjFuncList, name)
    assert hasattr(LightProfileLinearObjFuncList, "_image_slim_list_via_sub_pixel_layers_from"), (
        f"{autogalaxy.__file__} does not have the change"
    )

    model, analysis = build_model(), build_analysis(dataset)
    register_model(model)

    rng = np.random.default_rng(args.seed)
    units = 0.4 + 0.2 * rng.random((args.draws + 1, 4, model.prior_count))
    vectors = np.array(
        [[model.vector_from_unit_vector(list(u)) for u in batch] for batch in units], dtype=float
    )

    if args.measure == "instance":
        # The instances differ in bookkeeping that JAX compares, so all take the first one's structure.
        instances = [model.instance_from_vector(list(v[0])) for v in vectors]
        structure = jax.tree_util.tree_structure(instances[0])
        inputs = [
            jax.tree_util.tree_unflatten(
                structure, [jnp.asarray(leaf) for leaf in jax.tree_util.tree_leaves(instance)]
            )
            for instance in instances
        ]
    elif args.measure == "batch":
        inputs = [jnp.asarray(v) for v in vectors]
    else:
        inputs = [jnp.asarray(v[0]) for v in vectors]

    compile_s = {}

    def compiled(arm):
        def from_vector(x):
            return analysis.log_likelihood_function(model.instance_from_vector(x, xp=jnp))

        # A new function for each arm: `jax.jit` would otherwise hand the second arm the first's trace.
        call = {
            "vector": lambda x: from_vector(x),
            "instance": lambda x: analysis.log_likelihood_function(x),
            "gradient": lambda x: jax.value_and_grad(from_vector)(x),
            "batch": lambda x: jax.vmap(from_vector)(x),
        }[args.measure]
        setattr(
            LightProfileLinearObjFuncList,
            name,
            library if arm == "new" else old_image_slim_list_from,
        )
        begin = time.perf_counter()
        out = jax.jit(call).lower(inputs[0]).compile()
        compile_s[arm] = time.perf_counter() - begin
        return out

    # The compile times are only comparable if neither program is read back from a cache on disk.
    jax.config.update("jax_enable_compilation_cache", False)
    calls = {arm: compiled(arm) for arm in ("old", "new")}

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
            if args.measure == "gradient":
                gradients[arm].append(np.asarray(out[1]))
                out = out[0]
            values[arm].append(np.asarray(out))

    sub_sizes, counts = np.unique(
        np.asarray(dataset.grids.lp.over_sampler.sub_size.array), return_counts=True
    )
    result = {
        "instrument": args.instrument,
        "measure": args.measure,
        "draws": args.draws,
        "seed": args.seed,
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "jax": jax.__version__,
        "pixels_per_sub_size": {str(int(s)): int(n) for s, n in zip(sub_sizes, counts)},
        "compile_s": compile_s,
        "temporary_mb": {
            a: calls[a].memory_analysis().temp_size_in_bytes / 1e6 for a in ("old", "new")
        },
        **paired_summary(seconds["old"], seconds["new"], values["old"], values["new"], reference),
        "saving_median_95": median_interval(seconds["old"], seconds["new"]),
    }
    if args.measure == "gradient":
        old, new = (np.array(gradients[arm]) for arm in ("old", "new"))
        scale = np.max(np.abs(old), axis=1, keepdims=True)
        result["gradient_max_relative_difference"] = float(np.max(np.abs(new - old) / scale))
    result["calls"] = {
        "seconds": seconds,
        "reference_s": reference,
        "log_likelihood": {a: np.array(v).tolist() for a, v in values.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "calls"}))


if __name__ == "__main__":
    main()
