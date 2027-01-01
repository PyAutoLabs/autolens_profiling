"""
numba Profiling: the colour-regularized joint likelihood against the number of wavebands
=======================================================================================

Times the whole NumPy / numba likelihood of the cell ``multi_dataset/delaunay_joint_colour`` with more bands than its two. The
first is the imaging standard cell of HST; the others alternate between the WFC3/IR F160W and the HST ACS instrument, with the
same lens and source, other intensities and small offsets. Each has its own free regularization, and the colour
regularization compares each band with the next.

    python scripts/misc/likelihood_breakdown/multi_dataset_joint_bands.py --bands 6 --output-path row.json

With ``--coefficients-from-prior`` the regularization coefficients are drawn from their whole prior, 12 decades wide,
instead. Most of these models fit the data badly, and a search meets them at its start.

``--dense`` solves the bands as one dense system, the route PyAutoArray uses for couplings which are not a chain. It needs a
library with both routes; to compare two libraries, run each without it.

Run one process at a time. Nine bands need about 8 GB with one dense system.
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
BANDS_MAX = 9


def exposures_from(bands: int) -> tuple[dict, ...]:
    """One exposure per band, whose fixed offsets and rotations are random numbers of a fixed seed."""
    import numpy as np

    rng = np.random.default_rng(3)
    offsets = rng.uniform(-0.05, 0.05, (BANDS_MAX, 2))
    angles = rng.uniform(0.0, 0.3, BANDS_MAX)
    offsets[0], angles[0] = 0.0, 0.0
    return tuple(
        {
            "band": "F814W" if b == 0 else f"B{b}",
            "grid_offset": tuple(float(value) for value in offsets[b]),
            "grid_rotation_angle": float(angles[b]),
            "psf_scale": 1.0,
        }
        for b in range(bands)
    )


def simulate(exposures, folder: Path, imaging_path: Path):
    """Simulate every band which is not on disk, except the reference."""
    import autolens as al
    import numpy as np
    from simulators import multi_dataset_joint_colour as sim
    from simulators.multi_dataset_joint import simulate_exposure

    from instruments.imaging import INSTRUMENTS

    for b, exposure in enumerate(exposures):
        path = folder / exposure["band"]
        if b == 0 or (path / "data.fits").exists():
            continue
        path.mkdir(parents=True, exist_ok=True)
        config = INSTRUMENTS[sim.BAND_INSTRUMENTS[exposure["band"]]]
        tracer = al.from_json(file_path=imaging_path / "tracer.json")
        lens, source = tracer.galaxies
        lens.bulge.intensity *= 1.0 + 0.25 * b
        source.bulge.intensity *= 2.0 if b % 2 else 1.0 + 0.1 * b
        source.bulge.effective_radius *= 1.0 - 0.02 * b
        side = int(np.ceil(2 * config["mask_radius"] / config["pixel_scale"]))
        side += 1 - side % 2
        simulate_exposure(
            tracer,
            (side, side),
            config,
            exposure,
            seed=100 + b,
            dataset_path=path,
            background_sky_level=0.15,
        )
        al.output_to_json(obj=tracer, file_path=path / "tracer.json")


def vectors_from(model, models: int, coefficients_from_prior: bool) -> list[list[float]]:
    """Models within 0.1% of the prior medians, whose coefficients are optionally drawn from the prior."""
    import numpy as np

    medians = np.array(model.physical_values_from_prior_medians)
    coefficients = ["coefficient" in name for name in model.model_component_and_parameter_names]
    rng = np.random.default_rng(11)
    vectors = []
    for _ in range(models):
        unit = list(rng.uniform(0.001, 0.999, size=medians.size))
        vector = medians * (1.0 + 1.0e-3 * rng.normal(size=medians.size))
        if coefficients_from_prior:
            vector[coefficients] = np.array(model.vector_from_unit_vector(unit))[coefficients]
        vectors.append(vector.tolist())
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--bands", type=int, choices=range(2, BANDS_MAX + 1), required=True)
    parser.add_argument("--models", type=int, default=5)
    parser.add_argument("--coefficients-from-prior", action="store_true")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()

    import autolens as al
    from autoarray.inversion.inversion.joint import coupled
    from simulators import multi_dataset_joint_colour as sim

    from _profile_cli import auto_simulate_if_missing, provenance_dict, resources_dict
    from likelihood_breakdown import multi_dataset_joint_colour_standard as colour
    from likelihood_breakdown import multi_dataset_joint_standard as joint
    from likelihood_breakdown import timing

    if args.dense:
        assert hasattr(coupled, "CHAIN_PARAMS_MIN"), "this PyAutoArray has one route only"
        coupled.CHAIN_PARAMS_MIN = sys.maxsize

    exposures = exposures_from(args.bands)
    sim.BAND_INSTRUMENTS.update(
        {f"B{b}": "wfc3_f160w" if b % 2 else "hst" for b in range(1, BANDS_MAX)}
    )
    imaging_path = Path("dataset") / "imaging" / "hst"
    auto_simulate_if_missing(
        imaging_path, dataset_type="imaging", instrument="hst", workspace_root=_ROOT
    )
    simulate(exposures, Path("dataset") / colour.DATASET / colour.INSTRUMENT, imaging_path)

    timer = timing.Timer()
    base = colour.load(_ROOT, timer, memo="off", exposures=exposures)
    datasets, _ = joint.with_operator(base["datasets"], sparse="cpu", batch_size=128, timer=timer)
    model = base["model"]
    medians = model.physical_values_from_prior_medians
    # One analysis, as a search has: it checks the masks in its first call only.
    analysis = joint.joint_analysis(
        base,
        datasets,
        model.instance_from_vector(vector=medians, ignore_assertions=True),
        use_jax=False,
    )

    def call(vector):
        instance = model.instance_from_vector(vector=vector, ignore_assertions=True)
        start = time.perf_counter()
        try:
            value = float(analysis.log_likelihood_function(instance=instance))
        except Exception as error:  # A search draws another model.
            value = type(error).__name__
        return value, time.perf_counter() - start

    vectors = vectors_from(model, args.models, args.coefficients_from_prior)
    call(medians)
    values, times = zip(*[call(vector) for vector in vectors], strict=True)

    row = {
        "bands": args.bands,
        "route": "dense" if args.dense else "default",
        "coefficients_from_prior": args.coefficients_from_prior,
        "median_s": statistics.median(times),
        "times_s": times,
        "log_likelihood_per_model": values,
        "autolens_version": al.__version__,
        "provenance": provenance_dict(),
        "resources": resources_dict("numba"),
        "thread_env": THREAD_ENV,
        "configuration": joint.configuration(base, inversion_path="sparse_numba", use_jax=False),
    }
    args.output_path.write_text(json.dumps(row, indent=2, default=float) + "\n")
    print(f"{args.bands} bands, {row['route']}: {row['median_s']:.2f} s, median of {args.models}")


if __name__ == "__main__":
    main()
