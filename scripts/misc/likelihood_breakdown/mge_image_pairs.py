"""
Two Gaussian images in each Fourier transform on JAX CPU, old against new, on the whole likelihood
==================================================================================================

A paired comparison for the Gaussian-light (MGE) likelihoods. `new` is PyAutoArray and PyAutoGalaxy with the
patches beside the results. The images go straight into the FFT frame in the order they are evaluated in, and
two of them share one complex transform. `old` is the code this replaced, kept here: every image is put in
order, and then has a real transform of its own. The plan and the rule are in
`wiki/research/adaptation_mge_several_galaxies.md`.

Both are compiled once, before anything is timed. Then every draw is evaluated with both, the order swapped
every draw, with a fixed factorisation timed before each call.

    python scripts/misc/likelihood_breakdown/mge_image_pairs.py --cell group --draws 40 --seed 9000 \
        --output out.json

`--measure` picks the call: `vector` (one parameter vector in, one log likelihood out, as a search calls it),
`batch` (four models at once with `vmap`) or `gradient` (value and gradient). `--whole-prior` draws from the
whole of every prior instead of its central 20%, which reaches models whose narrow Gaussians are almost empty.
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from mge_call_parts import CELLS, load_cell, vectors_from
from mge_sub_pixel_layers import median_interval
from psf_image_fft import paired_summary

MEASURES = ("vector", "batch", "gradient")


def old_operated_mapping_matrix(self):
    """The JAX path of `LightProfileLinearObjFuncList.operated_mapping_matrix_override` before the change."""
    import autoarray as aa

    image_list, blurring_image_list = (
        [
            aa.Array2D(values=image, mask=grid.mask)
            for image in self._image_slim_list_from(grid=grid, xp=self._xp)
        ]
        for grid in (self.grid, self.blurring_grid)
    )
    return self._xp.stack(
        [
            self.psf.convolved_image_from(
                image=image, blurring_image=blurring_image, mask=None, xp=self._xp
            ).array
            for image, blurring_image in zip(image_list, blurring_image_list)
        ],
        axis=1,
    )


def program_sha256(text):
    """A fingerprint of a compiled program, without the line numbers of the source it came from."""
    text = re.sub(r", metadata=\{[^}]*\}", "", text)
    text = text.split("\nFileNames")[0]
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--measure", choices=MEASURES, default="vector")
    parser.add_argument("--whole-prior", action="store_true")
    parser.add_argument("--draws", type=int, default=40)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()

    import autogalaxy
    import jax
    import jax.numpy as jnp
    from autogalaxy.profiles.light.linear.abstract import LightProfileLinearObjFuncList

    name = "_operated_mapping_matrix_via_image_pairs_from"
    library = getattr(LightProfileLinearObjFuncList, name, None)
    assert library is not None, f"{autogalaxy.__file__} does not have the change"

    model, analysis, dataset = load_cell(args.cell)
    models = (4,) if args.measure == "batch" else ()
    limits = (0.001, 0.999) if args.whole_prior else (0.4, 0.6)
    inputs = [
        jnp.asarray(v) for v in vectors_from(model, args.seed, (args.draws + 1, *models), *limits)
    ]
    compile_s, fingerprint = {}, {}

    def compiled(arm):
        def from_vector(x):
            return analysis.log_likelihood_function(model.instance_from_vector(x, xp=jnp))

        # A new function for each arm: `jax.jit` would otherwise hand the second arm the first's trace.
        call = {
            "vector": lambda x: from_vector(x),
            "batch": lambda x: jax.vmap(from_vector)(x),
            "gradient": lambda x: jax.value_and_grad(from_vector)(x),
        }[args.measure]
        setattr(
            LightProfileLinearObjFuncList,
            name,
            library if arm == "new" else old_operated_mapping_matrix,
        )
        begin = time.perf_counter()
        out = jax.jit(call).lower(inputs[0]).compile()
        compile_s[arm] = time.perf_counter() - begin
        fingerprint[arm] = program_sha256(out.as_text())
        return out

    # The compile times are only comparable if neither program is read back from a cache on disk.
    jax.config.update("jax_enable_compilation_cache", False)
    calls = {arm: compiled(arm) for arm in ("old", "new")}

    block = np.random.default_rng(0).normal(size=(900, 900))
    block = block @ block.T + 900.0 * np.eye(900)

    def timed(arm, x):
        begin = time.perf_counter()
        np.linalg.cholesky(block)
        reference = time.perf_counter() - begin
        begin = time.perf_counter()
        out = jax.block_until_ready(calls[arm](x))
        return time.perf_counter() - begin, reference, out

    for arm in ("old", "new") * 2:
        timed(arm, inputs[0])
    seconds, values, gradients = ({"old": [], "new": []} for _ in range(3))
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

    summary = paired_summary(
        seconds["old"], seconds["new"], values["old"], values["new"], reference
    )
    old_values, new_values = np.array(values["old"]), np.array(values["new"])
    result = {
        "cell": args.cell,
        "measure": args.measure,
        "draws_from": "the whole of every prior" if args.whole_prior else "the central 20%",
        "draws": args.draws,
        "seed": args.seed,
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "jax": jax.__version__,
        "image_pixels": int(dataset.data.shape[0]),
        "fft_shape": [int(n) for n in dataset.psf.state_from(mask=dataset.mask).fft_shape],
        "compile_s": compile_s,
        "program_sha256": fingerprint,
        "temporary_mb": {
            a: calls[a].memory_analysis().temp_size_in_bytes / 1e6 for a in ("old", "new")
        },
        **summary,
        "saving_median_95": median_interval(seconds["old"], seconds["new"]),
        # Of each draw's own value, not of the largest.
        "max_relative_difference": float(np.max(np.abs(new_values / old_values - 1.0))),
        "finite": {a: int(np.isfinite(v).sum()) for a, v in values.items()},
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
