"""
Where the time goes in the image-plane point-source and cluster likelihoods, in parts that do not overlap
==========================================================================================================

The committed breakdowns of these cells time separately compiled pieces, and their steps add up to 1.9 and 29.5
calls. This script instead runs the whole compiled likelihood under the JAX profiler. XLA's CPU runtime reports the
start and end of every kernel it runs. A kernel's own time is its duration minus that of the kernels inside it, and
each kernel belongs to the library function it was traced from. Where two threads run kernels at once, the time is
divided between them. The parts therefore cannot overlap, and they add up to the traced call.

    python scripts/misc/likelihood_breakdown/point_solver_parts.py --cell cluster --models 100 --output out.json

`--cell` is `point` (the triangle solver, its cell's own) or `cluster` (the certified solver), or `point_certified`
or `pandora`. `--models 100` is one batch of the Nautilus search at its default settings. Draws are from the central
20% of each prior.

A kernel can hold operations of several parts, because XLA joins neighbours. It is counted under the part with the
most arithmetic, which is the number of its operations times the numbers each makes. `mixed_percent` is the share of
the time in kernels where that part has under 80% of the arithmetic.
"""

import argparse
import collections
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "misc")]

CELLS = ("point", "cluster", "point_certified", "pandora")
#: Rows of the first grid of triangles; the later steps of a solve never have an axis this long.
FIRST_GRID = 4000

#: Operations that only move or repeat numbers.
MOVES = """parameter constant broadcast bitcast copy reshape transpose slice concatenate pad iota tuple
get-tuple-element convert reverse dynamic-slice dynamic-update-slice gather fusion call""".split()

SELECT = ("select_top", "top_k")
TESTS = ("compacted_cut", "keep_rule_core_cut", "cut_exclude", "core_cut_exclude")
BOUNDS = ("eps_parts", "sing_select", "core_select", "singular_setup", "core_setup", "delta_fp")


def load_likelihood(cell):
    """`(model, likelihood of a parameter vector, shared state of an instance or None)` as a search builds them."""
    import autofit as af
    import autolens as al
    import jax.numpy as jnp
    from autofit.jax import register_model

    from _profile_cli import auto_simulate_if_missing
    from likelihood_breakdown import cluster_standard, point_solvers

    if cell in ("cluster", "pandora"):
        dataset = "simple" if cell == "cluster" else cell
        loaded = cluster_standard.load_cell(ROOT, dataset)
        solver = cluster_standard.build_solver(
            cluster_standard.solver_settings(True, dataset),
            point_solver=point_solvers.canonical("cluster/image_plane"),
        )
        model = cluster_standard.model(
            loaded, solved=True, point_centres=cluster_standard.backtraced_centres(loaded)
        )
        register_model(model)
        analyses = cluster_standard.analyses(
            loaded, "image_plane", "solved", solver, use_jax=True, shared=True
        )
        return model, cluster_standard.summed_likelihood(model, analyses), analyses[0]

    path = ROOT / "dataset" / "point_source" / "simple"
    auto_simulate_if_missing(
        path, dataset_type="point_source", instrument="simple", workspace_root=ROOT
    )
    dataset = al.from_json(file_path=path / "point_dataset_positions_only.json")
    kind = "certified"
    if cell == "point":
        kind = point_solvers.canonical("point_source_image/image_plane")
    solver = point_solvers.build(
        kind,
        al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.2),
        triangle_kwargs={"pixel_scale_precision": 0.001, "magnification_threshold": 0.1},
        magnification_threshold=0.1,
    )
    # The model of `scripts/point_source_image/image_plane/likelihood_runtime_solved.py`.
    mass = af.Model(al.mp.Isothermal)
    mass.centre.centre_0 = af.GaussianPrior(mean=0.0, sigma=0.005)
    mass.centre.centre_1 = af.GaussianPrior(mean=0.0, sigma=0.005)
    mass.einstein_radius = af.GaussianPrior(mean=1.6, sigma=0.05)
    mass.ell_comps.ell_comps_0 = af.GaussianPrior(mean=0.05263158, sigma=0.01)
    mass.ell_comps.ell_comps_1 = af.GaussianPrior(mean=0.0, sigma=0.01)
    lens = af.Model(al.Galaxy, redshift=0.5, mass=mass)
    source = af.Model(al.Galaxy, redshift=1.0, point_0=af.Model(al.ps.PointSolved))
    model = af.Collection(galaxies=af.Collection(lens=lens, source=source))
    register_model(model)
    analysis = al.AnalysisPoint(
        dataset=dataset,
        solver=solver,
        fit_positions_cls=al.FitPositionsImagePairAllSolved,
        use_jax=True,
    )

    def likelihood(vector):
        return analysis.log_likelihood_function(model.instance_from_vector(vector, xp=jnp))

    return model, likelihood, analysis


def draw_vectors(model, count, models, seed, half_width=0.1):
    """`count` inputs of `models` parameter vectors each, from the central part of every prior."""
    import jax.numpy as jnp

    units = np.random.default_rng(seed).random((count * models, model.prior_count))
    units = 0.5 + half_width * (2.0 * units - 1.0)
    vectors = np.array([model.vector_from_unit_vector(list(u)) for u in units], dtype=float)
    vectors = jnp.asarray(vectors).reshape(count, models, -1)
    return [v if models > 1 else v[0] for v in vectors]


def part_of(instruction):
    """The part of the likelihood that an instruction of the compiled program belongs to."""
    names = {frame.function.split(".")[-1] for frame in instruction.frames}
    files = {frame.file.split("autolens/point/")[-1] for frame in instruction.frames}
    first = "first grid" if max(lengths(instruction), default=0) >= FIRST_GRID else "later steps"

    if "solver/certified/refine.py" in files:
        return "certified: refine unproven cells"
    if "solver/certified/finish.py" in files:
        return "certified: Newton and proof of each image"
    if "solver/certified/search.py" in files:
        step = "levels" if names & {"level", "level_of"} else "first grid"
        if names & set(TESTS):
            work = "tests beside a galaxy centre"
        elif names & set(BOUNDS):
            work = "error bounds"
        elif names & {"deflections", "deflections_parts"}:
            work = "deflections"
        elif names & set(SELECT):
            work = "sort and keep"
        else:
            work = "distance to the source"
        return f"certified: {step}, {work}"
    if "solver/shape_solver.py" in files or "solver/point_solver.py" in files:
        if "_filter_low_magnification" in names:
            return "triangle: magnification filter"
        if "_filter_large_residual" in names:
            return "triangle: residual filter"
        if "_plane_grid" in names:
            return f"triangle: {first}, ray trace"
        if "containing_indices" in names:
            return f"triangle: {first}, which triangles hold the source"
        return f"triangle: {first}, keep, add neighbours and split"
    if any(name.startswith("fit/positions/") for name in files):
        return "chi squared"
    if "fit/solved.py" in files or "model/family.py" in files:
        return "source centre and its magnifications"
    return "other"


def lengths(instruction):
    """The axis lengths of an instruction's output (of the first array of a tuple)."""
    found = re.search(r"\[([\d,]*)\]", instruction.shape)
    return [int(n) for n in found.group(1).split(",") if n] if found else []


def place(instruction, members):
    """`(part, share of the arithmetic that is that part's)` of a kernel made of the instructions `members`."""
    arithmetic = collections.Counter()
    for member in members:
        if member.frames and member.opcode not in MOVES:
            arithmetic[part_of(member)] += math.prod(lengths(member))
    if instruction.opcode != "fusion" or not arithmetic:
        return part_of(instruction), 1.0
    part, most = arithmetic.most_common(1)[0]
    return part, most / sum(arithmetic.values())


def own_segments(line):
    """`(start, end, kernel)` of one thread, each instant given to the innermost kernel that runs then."""
    events = []
    for event in line.events:
        op = dict(event.stats).get("hlo_op")
        if op is not None and event.duration_ns > 0:
            events.append((event.start_ns, -event.duration_ns, op))
    segments, inside, now = [], [], 0.0

    def run_until(stop):
        nonlocal now
        while inside and now < stop:
            end, op = inside[-1]
            until = min(end, stop)
            if until > now:
                segments.append((now, until, op))
                now = until
            if end <= until:
                inside.pop()
        now = max(now, stop)

    for start, negative, op in sorted(events):
        run_until(start)
        inside.append((start - negative, op))
    run_until(float("inf"))
    return segments


def own_times(profile):
    """
    `({kernel: nanoseconds}, share of the time with kernels on more than one thread)`. An instant with kernels on
    several threads is divided between them, so the times add up to the time with any kernel running.
    """
    edges = []
    for line in (line for plane in profile.planes for line in plane.lines):
        for start, end, op in own_segments(line):
            edges += [(start, 1, op), (end, -1, op)]
    own, running = collections.Counter(), collections.Counter()
    several, before = 0.0, 0.0
    for at, step, op in sorted(edges):
        threads = sum(running.values())
        for other, count in running.items():
            own[other] += (at - before) * count / threads
        several += at - before if threads > 1 else 0.0
        before = at
        running[op] += step
        if running[op] == 0:
            del running[op]
    return own, several / max(sum(own.values()), 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--models", type=int, default=1)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--seed", type=int, default=8700)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()

    import jax

    from likelihood_breakdown import xla_attribution as xla

    model, likelihood, _ = load_likelihood(args.cell)
    inputs = draw_vectors(model, args.draws, args.models, args.seed)
    call = jax.vmap(likelihood) if args.models > 1 else likelihood
    compiled = jax.jit(call).lower(inputs[0]).compile()
    for _ in range(3):
        jax.block_until_ready(compiled(inputs[0]))

    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    seconds, totals, several = [], [], []
    kernels = collections.defaultdict(list)
    for x in inputs:
        # Without and with the profiler in turn, so that both see the same load on the machine.
        begin = time.perf_counter()
        jax.block_until_ready(compiled(x))
        seconds.append(time.perf_counter() - begin)
        with tempfile.TemporaryDirectory() as folder:
            with jax.profiler.trace(folder, profiler_options=options):
                jax.block_until_ready(compiled(x))
            own, share = own_times(jax.profiler.ProfileData.from_file(xla.find_xplane(folder)))
        several.append(share)
        totals.append(sum(own.values()))
        for op, ns in own.items():
            kernels[op].append(ns)

    proto = compiled.runtime_executable().hlo_modules()[0].as_serialized_hlo_module_proto()
    index = xla.hlo_index(compiled.as_text(), xla.StackFrameIndex.from_module_proto(proto))
    parts, placed, mixed, unplaced = collections.Counter(), {}, 0.0, 0.0
    for op, ns in kernels.items():
        share = sum(ns) / sum(totals)
        instruction = index.get(op)
        if instruction is None:
            unplaced += share
            continue
        placed[op], purity = place(instruction, xla.constituents_of(instruction, index))
        parts[placed[op]] += share
        mixed += share if purity < 0.8 else 0.0

    traced_ms, call_ms = float(np.median(totals)) / 1e6, float(np.median(seconds)) * 1e3
    result = {
        "cell": args.cell,
        "models_per_call": args.models,
        "draws": args.draws,
        "seed": args.seed,
        "machine": "one core of a shared 4-core cloud container; not a reference machine",
        "jax": jax.__version__,
        "call_ms_median": call_ms,
        "call_ms_quartiles": [float(x) * 1e3 for x in np.percentile(seconds, [25, 75])],
        "traced_ms_median": traced_ms,
        "parts_over_call": traced_ms / call_ms,
        "parts_percent": {name: 100.0 * share for name, share in parts.most_common()},
        "on_several_threads_percent": 100.0 * float(np.median(several)),
        "unplaced_percent": 100.0 * unplaced,
        "mixed_percent": 100.0 * mixed,
        "largest_kernels": [
            {
                "kernel": op,
                "percent": 100.0 * sum(ns) / sum(totals),
                "shape": index[op].shape if op in index else None,
                "part": placed.get(op),
            }
            for op, ns in sorted(kernels.items(), key=lambda item: -sum(item[1]))[:15]
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
