"""
The PSF blur of light-profile images on JAX, old against new, on the whole likelihood
====================================================================================

A paired comparison for the imaging Gaussian-light (MGE) likelihood. `new` is PyAutoArray's own
`Convolver.convolved_image_from` on the branch `adaptation/psf-image-fft`. `old` is what it replaced, kept
here: a larger FFT frame, filled by two scatters and read back through a roll, a slice and a gather. The
plan and the rule are in `wiki/research/adaptation_psf_image_fft.md`.

Both are compiled once, before anything is timed. Then every draw is evaluated with both, the order
swapped every draw, with a fixed factorisation timed before each call.

    python scripts/misc/likelihood_breakdown/psf_image_fft.py --instrument jwst --draws 20 --seed 6000 \
        --output out.json

`--measure` picks the call: `vector` (parameters in, log likelihood out, as a search calls it), `instance`
(as `likelihood_runtime.py` calls it, with every Gaussian's centre a separate input), `gradient`
(value and gradient), `batch` (four models at once with `vmap`) or `mapping_matrix` (only the blur of a
400-column mapping matrix, which shares the new frame).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "misc")]

MEASURES = ("vector", "instance", "gradient", "batch", "mapping_matrix")


def old_state_from(kernel, mask):
    """The `ConvolverState` with the frame it had before: never smaller than `full_shape`."""
    import scipy.fft
    from autoarray.mask.mask_2d_util import trimmed_shape_for_kernel
    from autoarray.operators.convolver import ConvolverState

    state = ConvolverState(kernel=kernel, mask=mask)
    frame = trimmed_shape_for_kernel(np.array(mask), kernel.shape_native, buffer=1)
    full = [
        int(np.ptp(index)) + 2 * (k // 2) + k - 1
        for index, k in zip(np.where(~np.array(mask)), kernel.shape_native)
    ]
    shape = tuple(scipy.fft.next_fast_len(int(max(s)), real=True) for s in zip(full, frame))
    state.fft_shape = shape
    state.mask, state.blurring_mask = state._resized_masks_from(
        mask=mask, blurring_mask=None, fft_shape=shape
    )
    state.fft_kernel = np.fft.rfft2(kernel.native.array, s=shape)
    state.fft_kernel_mapping = np.expand_dims(state.fft_kernel, 2)
    state.fft_kernel_c64 = state.fft_kernel.astype(np.complex64)
    return state


def old_convolved_image_from(self, image, blurring_image, xp=np, **kwargs):
    """The double-precision JAX FFT branch of `Convolver.convolved_image_from` before the change."""
    import jax
    import jax.numpy as jnp
    from autoarray.structures.arrays.uniform_2d import Array2D

    state = self.state_from(mask=image.mask)
    native = xp.zeros(state.fft_shape, dtype=jnp.float64)
    native = native.at[state.mask.slim_to_native_tuple].set(
        jnp.asarray(image.array, dtype=jnp.float64)
    )
    native = native.at[state.blurring_mask.slim_to_native_tuple].set(
        jnp.asarray(blurring_image.array, dtype=jnp.float64)
    )
    transform = xp.fft.rfft2(native, s=state.fft_shape, axes=(0, 1))
    full = xp.fft.irfft2(state.fft_kernel * transform, s=state.fft_shape, axes=(0, 1))
    ky, kx = self.kernel.shape_native
    off_y, off_x = (ky - 1) // 2, (kx - 1) // 2
    full = xp.roll(full, shift=(-off_y, -off_x), axis=(0, 1))
    blurred = jax.lax.dynamic_slice(full, (off_y, off_x), state.fft_shape)
    return Array2D(values=blurred[state.mask.slim_to_native_tuple], mask=image.mask)


def load_dataset(instrument):
    import autolens as al
    from cell_builders.imaging_mge import prepare_dataset
    from simulators.imaging import INSTRUMENTS

    from _profile_cli import auto_simulate_if_missing

    path = ROOT / "dataset" / "imaging" / instrument
    auto_simulate_if_missing(
        path, dataset_type="imaging", instrument=instrument, workspace_root=ROOT
    )
    return prepare_dataset(
        al.Imaging.from_fits(
            data_path=path / "data.fits",
            psf_path=path / "psf.fits",
            noise_map_path=path / "noise_map.fits",
            pixel_scales=INSTRUMENTS[instrument]["pixel_scale"],
        )
    )


def paired_summary(old, new, old_values, new_values, reference):
    """The numbers the rule reads. `old` and `new` are seconds, one entry per draw."""
    old, new = np.asarray(old), np.asarray(new)
    old_values, new_values = np.asarray(old_values), np.asarray(new_values)
    saving = 1.0 - new / old
    return {
        "whole_call_ms_median": {
            "old": float(np.median(old) * 1e3),
            "new": float(np.median(new) * 1e3),
        },
        "saving_median": float(np.median(saving)),
        "saving_quartiles": [float(x) for x in np.percentile(saving, [25, 75])],
        "saving_worst_draw": float(saving.min()),
        "max_relative_difference": float(
            np.max(np.abs(new_values - old_values)) / np.max(np.abs(old_values))
        ),
        "reference_p90_over_p10": float(np.divide(*np.percentile(reference, [90, 10]))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--instrument", default="jwst")
    parser.add_argument("--measure", choices=MEASURES, default="vector")
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--seed", type=int, default=6000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_dataset(args.instrument)

    import jax
    import jax.numpy as jnp
    from autoarray.operators.convolver import Convolver, ConvolverState
    from autofit.jax import register_model
    from cell_builders.imaging_mge import build_analysis, build_model

    model, analysis = build_model(), build_analysis(dataset)
    register_model(model)
    kernel, mask = dataset.psf.kernel, dataset.mask

    rng = np.random.default_rng(args.seed)
    units = 0.4 + 0.2 * rng.random((args.draws + 1, 4, model.prior_count))
    vectors = np.array(
        [[model.vector_from_unit_vector(list(u)) for u in batch] for batch in units], dtype=float
    )

    if args.measure == "mapping_matrix":
        columns = rng.integers(0, 400, size=(args.draws + 1, dataset.data.shape[0]))
        inputs = [jnp.asarray(np.eye(400)[c]) for c in columns]
    elif args.measure == "instance":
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

    def compiled(arm):
        def from_vector(x):
            return analysis.log_likelihood_function(model.instance_from_vector(x, xp=jnp))

        # A new function for each arm: `jax.jit` would otherwise hand the second arm the first's trace.
        call = {
            "vector": lambda x: from_vector(x),
            "instance": lambda x: analysis.log_likelihood_function(x),
            "gradient": lambda x: jax.value_and_grad(from_vector)(x),
            "batch": lambda x: jax.vmap(from_vector)(x),
            "mapping_matrix": lambda x: dataset.psf.convolved_mapping_matrix_from(x, mask, xp=jnp),
        }[args.measure]
        build = ConvolverState if arm == "new" else old_state_from
        dataset.psf._state = build(kernel=kernel, mask=mask)
        Convolver.convolved_image_from = library if arm == "new" else old_convolved_image_from
        frames[arm] = [int(n) for n in dataset.psf._state.fft_shape]
        return jax.jit(call).lower(inputs[0]).compile()

    library, frames = Convolver.convolved_image_from, {}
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
        seconds = time.perf_counter() - begin
        return seconds, reference, out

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

    result = {
        "instrument": args.instrument,
        "measure": args.measure,
        "draws": args.draws,
        "seed": args.seed,
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "jax": jax.__version__,
        "image_pixels": int(dataset.data.shape[0]),
        "fft_shape": frames,
        **paired_summary(seconds["old"], seconds["new"], values["old"], values["new"], reference),
    }
    if args.measure == "gradient":
        old, new = (np.array(gradients[arm]) for arm in ("old", "new"))
        scale = np.max(np.abs(old), axis=1, keepdims=True)
        result["gradient_max_relative_difference"] = float(np.max(np.abs(new - old) / scale))
    result["calls"] = {
        "seconds": seconds,
        "reference_s": reference,
        **(
            {}
            if args.measure == "mapping_matrix"
            else {"log_likelihood": {a: np.array(v).tolist() for a, v in values.items()}}
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "calls"}))


if __name__ == "__main__":
    main()
