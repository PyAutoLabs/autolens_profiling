"""
Where one call of a Gaussian-light likelihood spends its time on JAX CPU, in parts that do not overlap
======================================================================================================

The committed breakdowns of the Gaussian-light (MGE) cells time a chain of separately compiled programs, whose
rows overlap: in the group cell they add up to two calls. This script compiles the likelihood once, as a search
calls it (one parameter vector in, one log likelihood out, the Gaussians of a galaxy sharing their inputs), and
reads the JAX profiler's record of that program. Every operation is counted once, in one part, less the time of
any operation inside it. The time the profiler does not give to an operation is a part of its own, so the parts
add up to the call.

An operation belongs to a part by the library function it was traced from. XLA joins neighbouring steps into one
operation. A joined operation goes to the function of its last step, so a part can hold a little of the step
before it.

    python scripts/misc/likelihood_breakdown/mge_call_parts.py --cell group --output out.json

The plan is in `wiki/research/adaptation_mge_several_galaxies.md`.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "misc")]

CELLS = ("group", "multi_galaxy", "jwst", "hst", "euclid")

NO_OPERATION = "Between operations"
OTHER = "Everything else"

ORDER = "Gaussians: put the pixels in order"
NOT_LINEAR = "Blur of the image without linear light (zeros here)"
FFT, KERNEL, FRAME = (
    "Blur: Fourier transforms",
    "Blur: kernel product",
    "Blur: fill the frame, read the pixels",
)
EVALUATE, RADII = "Gaussians: evaluate and average", "Gaussians: shared radii"
COLLECT = "Collect the images in one matrix"
MODEL_IMAGE = "Model image, chi-squared and evidence"

#: The part of each library function. The innermost function of an operation's stack which is here gives it.
PARTS = {
    "convolved_image_from": FRAME,
    "convolved_image_list_from": FRAME,
    "_eccentric_radii_from": RADII,
    "_image_slim_list_via_sub_pixel_layers_from": EVALUATE,
    "_image_parts_list_via_sub_pixel_layers_from": EVALUATE,
    "_image_slim_list_from": EVALUATE,
    "deflections_yx_2d_from": "Ray tracing",
    "traced_grid_2d_list_from": "Ray tracing",
    "operated_mapping_matrix_override": COLLECT,
    "_operated_mapping_matrix_via_image_pairs_from": COLLECT,
    "operated_mapping_matrix": COLLECT,
    "data_vector": "Data vector",
    "curvature_matrix": "Curvature matrix",
    "curvature_reg_matrix": "Curvature matrix",
    "solve_nnls": "Positive-only solver",
    "reconstruction": "Positive-only solver",
    "_mapped_reconstructed_data_dict_from": MODEL_IMAGE,
    "log_likelihood_function": MODEL_IMAGE,
}


def load_cell(name):
    """`(model, analysis, dataset)` of a cell. The galaxy and group cells are their committed ones."""
    import autolens as al
    from autofit.jax import register_model

    if name in ("group", "multi_galaxy"):
        from cell_builders import galaxy_group

        cell = galaxy_group.standard_cell(name, "mge", root=ROOT)
        model, dataset = cell["model"], cell["dataset"]
        analysis = al.AnalysisImaging(dataset=dataset, settings=cell["settings"], use_jax=True)
    else:
        from cell_builders.imaging_mge import build_analysis, build_model
        from psf_image_fft import load_dataset

        dataset = load_dataset(name)
        model, analysis = build_model(), build_analysis(dataset)
    register_model(model)
    return model, analysis, dataset


def vectors_from(model, seed, shape, low=0.4, high=0.6):
    """Parameter vectors drawn from the same fraction of every prior, the central 20% unless asked."""
    units = low + (high - low) * np.random.default_rng(seed).random((*shape, model.prior_count))
    flat = [model.vector_from_unit_vector(list(u)) for u in units.reshape(-1, model.prior_count)]
    return np.array(flat, dtype=float).reshape(units.shape)


def part_from(op_name, functions):
    """The part of an operation, from its JAX name and the functions of its stack, innermost first."""
    ending = op_name.split("/")[-1].split("[")[0]
    if "_blurred_image_2d_from" in functions:
        return NOT_LINEAR
    part = next((PARTS[f] for f in functions if f in PARTS), None)
    if part == FRAME:
        return {"fft": FFT, "mul": KERNEL}.get(ending, FRAME)
    if part == EVALUATE and ending in ("scatter", "convert_element_type"):
        return ORDER
    return part


def self_times_from(events):
    """`(name, nanoseconds)` of every event of one thread, less the events inside it."""
    out, stack = [], []
    for start, end, name in sorted(events, key=lambda e: (e[0], -e[1])):
        while stack and stack[-1][0] <= start:
            stack.pop()
        if stack:
            out[stack[-1][1]][1] -= end - start
        stack.append((end, len(out)))
        out.append([name, end - start])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--seed", type=int, default=9300)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp
    from xla_attribution import StackFrameIndex, constituents_of, find_xplane, hlo_index

    model, analysis, dataset = load_cell(args.cell)
    inputs = [jnp.asarray(v) for v in vectors_from(model, args.seed, (args.draws,))]

    call = (
        jax.jit(lambda x: analysis.log_likelihood_function(model.instance_from_vector(x, xp=jnp)))
        .lower(inputs[0])
        .compile()
    )
    proto = call.runtime_executable().hlo_modules()[0].as_serialized_hlo_module_proto()
    index = hlo_index(call.as_text(), StackFrameIndex.from_module_proto(proto))

    pixels = dataset.data.shape[0]

    def functions_of(instruction):
        return [f.function.split(".")[-1] for f in instruction.frames]

    def part_of(name):
        """The part of an operation. One without a source takes that of the steps joined in it."""
        instruction = index.get(name)
        if instruction is None:
            return None
        part = part_from(instruction.op_name, functions_of(instruction))
        if part is None and not instruction.op_name:
            # XLA names no source for a few operations, but their shapes say what they are: its copies of the
            # zeros which each image is written into, and two products with the matrix of images.
            part = {
                (pixels,): ORDER,
                (pixels, 1): MODEL_IMAGE,
                (1, instruction.dims[-1] if instruction.dims else 0): "Data vector",
            }.get(instruction.dims)
        if part is None:
            for step in reversed(constituents_of(instruction, index)):
                part = part or part_from(step.op_name, functions_of(step))
        return part

    # The merged speed-ups of the one-lens notes, by the library function each of them added.
    traced_from = {f for name in index for f in functions_of(index[name])}
    gathers = [
        instruction
        for instruction in index.values()
        if instruction.op_name.endswith("/gather")
        and functions_of(instruction)[:1] == ["convolved_image_from"]
    ]
    speed_ups_used = {
        "PyAutoArray#796, one gather into the FFT frame": bool(gathers),
        "PyAutoGalaxy#929, radii once per galaxy": "_eccentric_radii_from" in traced_from,
        "PyAutoGalaxy#933, no stored over-sampled images": (
            "_image_slim_list_via_sub_pixel_layers_from" in traced_from
            or "_image_parts_list_via_sub_pixel_layers_from" in traced_from
        ),
    }

    def timed(x):
        begin = time.perf_counter()
        jax.block_until_ready(call(x))
        return time.perf_counter() - begin

    for x in inputs[:3]:
        timed(x)
    plain = [timed(x) for x in inputs]
    with tempfile.TemporaryDirectory() as folder:
        with jax.profiler.trace(folder):
            traced = [timed(x) for x in inputs]
        planes = jax.profiler.ProfileData.from_file(find_xplane(folder)).planes
        threads = [
            [
                (e.start_ns, e.start_ns + e.duration_ns, e.name)
                for e in line.events
                if "hlo_op" in dict(e.stats)
            ]
            for plane in planes
            for line in plane.lines
        ]

    parts, unplaced = {}, {}
    for name, nanoseconds in (row for events in threads for row in self_times_from(events)):
        part, ms = part_of(name), nanoseconds / 1e6 / args.draws
        parts[part or OTHER] = parts.get(part or OTHER, 0.0) + ms
        if part is None:
            unplaced[name] = unplaced.get(name, 0.0) + ms
    parts[NO_OPERATION] = float(np.mean(traced) * 1e3) - sum(parts.values())
    parts = dict(sorted(parts.items(), key=lambda row: -row[1]))
    total = sum(parts.values())

    sub_sizes, counts = np.unique(
        np.asarray(dataset.grids.lp.over_sampler.sub_size.array), return_counts=True
    )
    result = {
        "cell": args.cell,
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "jax": jax.__version__,
        "draws": args.draws,
        "seed": args.seed,
        "image_pixels": int(dataset.data.shape[0]),
        "pixels_per_sub_size": {str(int(s)): int(n) for s, n in zip(sub_sizes, counts)},
        "fft_shape": [int(n) for n in dataset.psf.state_from(mask=dataset.mask).fft_shape],
        "speed_ups_used": speed_ups_used,
        "call_ms_median": {
            "plain": float(np.median(plain) * 1e3),
            "with_profiler": float(np.median(traced) * 1e3),
        },
        "call_ms_mean_with_profiler": float(np.mean(traced) * 1e3),
        "part_ms": parts,
        "part_fraction": {part: ms / total for part, ms in parts.items()},
        "largest_unplaced_ms": dict(sorted(unplaced.items(), key=lambda row: -row[1])[:5]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
