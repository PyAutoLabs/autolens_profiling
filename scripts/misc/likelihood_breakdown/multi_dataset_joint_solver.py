"""
JAX Profiling: the positive-only solver of the joint multi-dataset likelihoods
==============================================================================

Times the whole jitted likelihood of a joint cell with each JAX positive-only solver: the interior-point solver
(``pdip``, the library's default) and the certified active-set solver (``certified``, PyAutoArray#813), for one model at a
time and for a batch. The log likelihoods of both are written, because the solver must not change them.

    python scripts/misc/likelihood_breakdown/multi_dataset_joint_solver.py --cell colour --solver certified \\
        --output-path row.json

One solver per process, so that neither runs in what the other compiled. Run one process at a time.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path.insert(0, str(_ROOT / "scripts" / "misc"))
sys.path.insert(0, str(_ROOT))

from _production_config import pin_thread_env  # noqa: E402

THREAD_ENV = pin_thread_env(1)


def _times(function, inputs) -> list[float]:
    times = []
    for value in inputs:
        start = time.perf_counter()
        function(value).block_until_ready()
        times.append(time.perf_counter() - start)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--cell", choices=("same_wavelength", "colour"), required=True)
    parser.add_argument("--solver", choices=("pdip", "certified"), required=True)
    parser.add_argument("--models", type=int, default=4, help="Models timed one at a time")
    parser.add_argument("--batch", type=int, default=3, help="Models in the batch")
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()

    import autolens as al
    import jax
    import jax.numpy as jnp
    import numpy as np

    import _production_config as pc
    from _profile_cli import device_info_dict, resources_dict
    from likelihood_breakdown import multi_dataset_joint_colour_standard as colour
    from likelihood_breakdown import multi_dataset_joint_standard as joint
    from likelihood_breakdown import timing

    cell = colour.CELL if args.cell == "colour" else joint.SAME_WAVELENGTH
    timer = timing.Timer()
    base = cell.load(_ROOT, timer, memo="off", use_mixed_precision=False)
    base["cell"]["settings"]._positive_only_solver = args.solver
    datasets, _ = joint.with_operator(base["datasets"], sparse="jax", batch_size=128, timer=timer)
    model = base["model"]
    analysis = joint.joint_analysis(base, datasets, joint.draw(base)[0], use_jax=True)
    assert analysis.settings.positive_only_solver == args.solver

    units = pc.iid_unit_vectors(
        max(args.models, args.batch), model.prior_count, base["cell"]["preset"]
    )
    vectors = [jnp.asarray(model.vector_from_unit_vector(unit)) for unit in units]

    def likelihood(vector):
        return analysis.log_likelihood_function(model.instance_from_vector(vector=vector, xp=jnp))

    single = jax.jit(likelihood)
    single(vectors[0]).block_until_ready()
    singles = _times(single, vectors[: args.models])
    values = [float(single(vector)) for vector in vectors[: args.models]]

    batched = jax.jit(jax.vmap(likelihood))
    stack = jnp.stack(vectors[: args.batch])
    batch_values = np.asarray(batched(stack)).tolist()
    batches = _times(batched, [stack] * 3)

    row = {
        "cell": args.cell,
        "instrument": cell.instrument,
        "solver": args.solver,
        "single_call_median_s": statistics.median(singles),
        "single_calls_s": singles,
        "batch_size": args.batch,
        "batch_per_call_median_s": statistics.median(batches) / args.batch,
        "batch_calls_s": batches,
        "log_likelihood_per_model": values,
        "log_likelihood_per_model_in_batch": batch_values,
        "autolens_version": al.__version__,
        "device": device_info_dict(),
        "resources": resources_dict("jax"),
        "thread_env": THREAD_ENV,
        "configuration": joint.configuration(base, inversion_path="sparse_jax", use_jax=True),
    }
    args.output_path.write_text(json.dumps(row, indent=2, default=float) + "\n")
    print(
        f"{args.cell} {args.solver}: {row['single_call_median_s']:.2f} s alone, "
        f"{row['batch_per_call_median_s']:.2f} s per model in a batch of {args.batch}"
    )


if __name__ == "__main__":
    main()
