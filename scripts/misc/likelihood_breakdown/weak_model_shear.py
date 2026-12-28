"""
The model shear of the weak-lensing likelihood on JAX, old against new, on the whole likelihood
================================================================================================

A paired comparison for the weak-lensing likelihood. `new` is PyAutoGalaxy on the branch
`adaptation/concrete-cosmology-distances`: cosmological distances between fixed redshifts are numbers, not
integrals inside the compiled call, and the lensing Hessian is differentiated on the whole catalogue at once.
`old` is what they replaced, kept here. The plan and the rule are in
`wiki/research/adaptation_weak_model_shear.md`.

One call takes under 0.1 ms, so a draw's time is the median of `--repeats` calls in a row. The order is
swapped every draw.

    python scripts/misc/likelihood_breakdown/weak_model_shear.py --draws 40 --seed 8300 --output out.json

`--measure` picks the call: `vector` (one model), `batch` (32 models at once with `vmap`, as the runtime row
reports) or `gradient` (value and gradient). `--mass nfw` replaces the isothermal lens by an elliptical NFW.
`--likelihood imaging_mge` times the imaging Gaussian-light likelihood on `hst`. `--arms` leaves out one of
the two parts of the change.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from mge_sub_pixel_layers import median_interval
from psf_image_fft import ROOT, load_dataset, paired_summary


def old_hessian_via_jax(self, grid, xp):
    """`LensCalc._hessian_via_jax` before the change."""
    import jax
    import jax.numpy as jnp

    pixel_scales = getattr(grid, "pixel_scales", (0.05, 0.05))
    y, x = jnp.array(grid[:, 0]), jnp.array(grid[:, 1])

    def single(y_scalar, x_scalar):
        return jnp.stack(
            jax.jacfwd(self.deflections_yx_scalar, argnums=(0, 1))(y_scalar, x_scalar, pixel_scales)
        )

    h = jnp.vectorize(single, signature="(),()->(i,i)")(y, x)
    return h[..., 0, 0], h[..., 0, 1], h[..., 1, 0], h[..., 1, 1]


def old_distance(self, z1, z2, n_steps=8193, xp=np):
    """`FlatLambdaCDM.angular_diameter_distance_kpc_z1z2` before the change, on JAX."""
    from autogalaxy.cosmology import model as cosmology

    if xp is np:
        return NEW_DISTANCE(self, z1, z2, n_steps, xp=np)
    return cosmology._angular_diameter_distance_kpc_from(
        z1, z2, n_steps, self.H0, self._densities_from(xp=xp), xp=xp
    )


def weak_likelihood(mass):
    import autofit as af
    import autolens as al

    from likelihood_breakdown import weak_standard

    dataset, model, _ = weak_standard.load_cell("simple", ROOT)
    if mass == "nfw":
        nfw = af.Model(al.mp.NFW)
        nfw.kappa_s = af.UniformPrior(lower_limit=0.1, upper_limit=0.4)
        nfw.scale_radius = af.UniformPrior(lower_limit=20.0, upper_limit=60.0)
        model.galaxies.lens.mass = nfw
    return model, al.AnalysisWeak(dataset=dataset, use_jax=True)


def main():
    global NEW_DISTANCE

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--likelihood", choices=("weak", "imaging_mge"), default="weak")
    parser.add_argument("--mass", choices=("isothermal", "nfw"), default="isothermal")
    parser.add_argument("--measure", choices=("vector", "batch", "gradient"), default="vector")
    parser.add_argument("--arms", choices=("both", "distance", "hessian"), default="both")
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=8400)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()

    import autogalaxy
    import jax
    import jax.numpy as jnp
    from autofit.jax import register_model
    from autogalaxy.cosmology.model import FlatLambdaCDM
    from autogalaxy.operate.lens_calc import LensCalc

    sys.path.insert(0, str(ROOT))
    assert hasattr(FlatLambdaCDM, "_is_concrete"), f"{autogalaxy.__file__} does not have the change"
    NEW_DISTANCE = FlatLambdaCDM.angular_diameter_distance_kpc_z1z2
    new_hessian = LensCalc._hessian_via_jax

    if args.likelihood == "weak":
        model, analysis = weak_likelihood(args.mass)
    else:
        from cell_builders.imaging_mge import build_analysis, build_model

        model, analysis = build_model(), build_analysis(load_dataset("hst"))
    register_model(model)

    size = 32 if args.measure == "batch" else 1
    rng = np.random.default_rng(args.seed)
    units = 0.4 + 0.2 * rng.random((args.draws + 1, size, model.prior_count))
    vectors = [
        jnp.asarray([model.vector_from_unit_vector(list(u)) for u in batch], dtype=float)
        for batch in units
    ]
    inputs = vectors if args.measure == "batch" else [v[0] for v in vectors]

    jax.config.update("jax_enable_compilation_cache", False)
    compile_s = {}

    def compiled(arm):
        def from_vector(x):
            return analysis.log_likelihood_function(model.instance_from_vector(x, xp=jnp))

        # A new function for each arm: `jax.jit` would otherwise hand the second arm the first's trace.
        call = {
            "vector": lambda x: from_vector(x),
            "gradient": lambda x: jax.value_and_grad(from_vector)(x),
            "batch": lambda x: jax.vmap(from_vector)(x),
        }[args.measure]
        FlatLambdaCDM.angular_diameter_distance_kpc_z1z2 = (
            NEW_DISTANCE if arm == "new" and args.arms != "hessian" else old_distance
        )
        LensCalc._hessian_via_jax = (
            new_hessian if arm == "new" and args.arms != "distance" else old_hessian_via_jax
        )
        begin = time.perf_counter()
        out = jax.jit(call).lower(inputs[0]).compile()
        compile_s[arm] = time.perf_counter() - begin
        return out

    calls = {arm: compiled(arm) for arm in ("old", "new")}

    block = np.random.default_rng(0).normal(size=(400, 400))
    block = block @ block.T + 400.0 * np.eye(400)

    def timed(arm, x):
        begin = time.perf_counter()
        for _ in range(3):
            np.linalg.cholesky(block)
        reference = time.perf_counter() - begin
        taken = []
        for _ in range(args.repeats):
            begin = time.perf_counter()
            out = jax.block_until_ready(calls[arm](x))
            taken.append(time.perf_counter() - begin)
        return float(np.median(taken)), reference, out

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
        "likelihood": args.likelihood,
        "mass": args.mass if args.likelihood == "weak" else None,
        "measure": args.measure,
        "models_per_call": size,
        "arms": args.arms,
        "draws": args.draws,
        "repeats_per_draw": args.repeats,
        "seed": args.seed,
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "jax": jax.__version__,
        "compile_s": compile_s,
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
