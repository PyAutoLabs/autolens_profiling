"""The joint multi-dataset cells' reference-host legs and their SLURM submits (joint-inversion 4b, 8b).

Two likelihoods, each one ``al.AnalysisImagingJoint`` whose exposures are solved as one system
(design D12; autolens_profiling#568, #572):

- ``multi_dataset/delaunay_joint/euclid`` (4b): four exposures of one lens share one source;
- ``multi_dataset/delaunay_joint_colour/hst_f160w`` (8b): HST F814W and F160W, a source per band.
  It is measured with and without the colour regularization which couples the bands:

  - ``default``: ``al.reg.ColourDifference`` couples the two bands;
  - ``independent_bands``: no colour regularization, so each band is solved on its own;
  - ``two_exposures``: coupled, with two exposures per band.

Each is measured with the setups ``multi_dataset/delaunay`` is designated for: numba and JAX sparse
on ``hpc_ral_cpu``, JAX dense and sparse on ``hpc_a100``. ``independent_bands`` has a runtime leg
only: the default breakdown times both solves from the same matrices, so its script refuses
``--independent-bands``.

    python scripts/misc/campaigns/multi_dataset_joint.py --write   # (re)render the submits
    python scripts/misc/campaigns/multi_dataset_joint.py --check   # exit 1 if a submit is stale
    python scripts/misc/campaigns/multi_dataset_joint.py --list    # print the manifest

Each leg writes its row (runtime legs also ``parity.json`` and ``fit.png``) into the mirrored cell
under the gitignored ``output/joint/``, never over ``results/``. The rows are copied into
``results/`` by the PR that commits them. Nothing here submits anything.

PIN. ``2026.12.25.1`` is the first release holding all three fixes the cells need (PyAutoArray#778,
PyAutoGalaxy#911, PyAutoLens#977). It requires jax >= 0.12.

WALLS and MEMORY. Nothing is measured on RAL, so every WALL-BASIS row is ``source: unmeasured`` with
a declared guess (:data:`WALL_GUESS_S`), taken from the CPU pilots in
``results/misc/likelihood_breakdown/multi_dataset_joint_cloud_cpu_2026_12_26/`` where one ran.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402

MODULE = "multi_dataset_joint"
PIN = "2026.12.25.1"
PRIVATE_BASE = f"/mnt/ral/jnightin/profiling/PyAuto_{PIN}"
HPC_BASE = "/mnt/ral/jnightin/PyAuto"
RESULTS_ROOT = "$AP_ROOT/output/joint"

DATASET_TYPE = "multi_dataset"
JOINT, COLOUR = "delaunay_joint", "delaunay_joint_colour"
#: likelihood variant -> (instrument, phase, issue).
CELLS = {
    JOINT: ("euclid", "4b", "autolens_profiling#568"),
    COLOUR: ("hst_f160w", "8b", "autolens_profiling#572"),
}
#: likelihood variant -> {model variant: (script flags, measurements)}.
MODEL_VARIANTS = {
    JOINT: {"default": ("--n-datasets 4", ("runtime", "breakdown"))},
    COLOUR: {
        "default": ("--exposures-per-band 1", ("runtime", "breakdown")),
        "independent_bands": ("--exposures-per-band 1 --independent-bands", ("runtime",)),
        "two_exposures": ("--exposures-per-band 2", ("runtime", "breakdown")),
    },
}
#: Host class -> setups, those ``multi_dataset/delaunay`` is designated for.
SETUPS = {
    "hpc_ral_cpu": ("numba_cpu_sparse_fp64", "jax_cpu_sparse_fp64"),
    "hpc_a100": ("jax_gpu_dense_fp64", "jax_gpu_sparse_fp64"),
}
CONFIG_NAMES = {"hpc_ral_cpu": "hpc_ral_cpu_fp64", "hpc_a100": "hpc_a100_fp64"}

#: Declared wall per leg (s), by (likelihood variant, backend_device).
WALL_GUESS_S = {
    (JOINT, "numba_cpu"): 300,
    (JOINT, "jax_cpu"): 600,
    (JOINT, "jax_gpu"): 600,
    (COLOUR, "numba_cpu"): 900,
    (COLOUR, "jax_cpu"): 1800,
    (COLOUR, "jax_gpu"): 1200,
}
WALL_HEADROOM = 3.0
WALL_SLACK_S = 900
WALL_ROUND_S = 1800
#: Declared ``--mem`` (GB), not measured on RAL.
MEM_GB = {"hpc_ral_cpu": 32, "hpc_a100": 32}


@dataclass(frozen=True, order=True)
class Task:
    """One leg: ``multi_dataset/<variant>/<instrument> <setup>@<host>[ <model variant>] [<measurement>]``."""

    variant: str
    model_variant: str
    setup_id: str
    host_class: str
    measurement: str

    @property
    def instrument(self) -> str:
        return CELLS[self.variant][0]

    @property
    def backend_device(self) -> str:
        return "_".join(self.setup_id.split("_")[:2])

    @property
    def cell(self) -> str:
        note = "" if self.model_variant == "default" else f" {self.model_variant}"
        return (
            f"{DATASET_TYPE}/{self.variant}/{self.instrument} "
            f"{self.setup_id}@{self.host_class}{note} [{self.measurement}]"
        )

    @property
    def script(self) -> str:
        suffix = "_numba" if self.setup_id.startswith("numba") else ""
        return f"{DATASET_TYPE}/{self.variant}/likelihood_{self.measurement}{suffix}"

    @property
    def gate_cell(self) -> str:
        """The WALL-BASIS cell id ``wall/check_submits.py`` reads off the script."""
        return f"{DATASET_TYPE}/{Path(self.script).name}"

    @property
    def flags(self) -> str:
        """Every flag but ``--instrument`` and ``--output-path`` (``run_leg`` adds those)."""
        flags = ["--standard-size", MODEL_VARIANTS[self.variant][self.model_variant][0]]
        if self.setup_id.startswith("jax") and "_sparse_" in self.setup_id:
            flags.append("--sparse")
        flags += ["--config-name", CONFIG_NAMES[self.host_class]]
        return " ".join(flags)

    @property
    def output(self) -> str:
        folder = "" if self.model_variant == "default" else f"{self.model_variant}/"
        return (
            f"results/{DATASET_TYPE}/{self.variant}/{self.instrument}/{self.setup_id}/"
            f"{self.host_class}/{folder}{self.measurement}.json"
        )

    @property
    def platform(self) -> str:
        return "cuda,cpu" if "_gpu_" in self.setup_id else "cpu"

    @property
    def wall_guess_s(self) -> int:
        return WALL_GUESS_S[(self.variant, self.backend_device)]


def planned_tasks() -> list[Task]:
    return sorted(
        Task(variant, model_variant, setup_id, host_class, measurement)
        for variant, model_variants in MODEL_VARIANTS.items()
        for model_variant, (_, measurements) in model_variants.items()
        for host_class, setups in SETUPS.items()
        for setup_id in setups
        for measurement in measurements
    )


def tasks_on(variant: str, host_class: str) -> list[Task]:
    return [t for t in planned_tasks() if (t.variant, t.host_class) == (variant, host_class)]


def slurm_time(seconds: float) -> str:
    return _common.slurm_time(
        seconds, headroom=WALL_HEADROOM, slack_s=WALL_SLACK_S, round_s=WALL_ROUND_S
    )


# --------------------------------------------------------------------------- dataset preflight


def prepare_dataset(instrument: str, root: Path = ROOT) -> None:
    """Simulate the leg's datasets if missing, under a lock, so array tasks never race.

    The reference exposure is phase 2a's imaging dataset (``imaging_p2a.prepare_dataset``, with a
    lock of its own); the others come from the cell's simulator.
    """
    import fcntl

    import imaging_p2a

    [variant] = [v for v, (i, _, _) in CELLS.items() if i == instrument]
    reference, dataset_type = {
        JOINT: ("euclid", "multi_dataset_joint"),
        COLOUR: ("hst", "multi_dataset_joint_colour"),
    }[variant]
    imaging_p2a.prepare_dataset(reference, root)
    with open(root / "output" / f"joint_dataset_{instrument}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sys.path.insert(0, str(root))
        from _profile_cli import auto_simulate_if_missing

        auto_simulate_if_missing(
            root / "dataset" / dataset_type / instrument,
            dataset_type=dataset_type,
            instrument=instrument,
            workspace_root=root,
        )


# --------------------------------------------------------------------------- submit rendering


def _campaign() -> _common.Campaign:
    return _common.Campaign(
        pin_var="JOINT_PIN",
        pin=PIN,
        hpc_base=HPC_BASE,
        private_base=PRIVATE_BASE,
        logs="joint_logs",
        prefix="joint",
        module=MODULE,
        allow_var="JOINT_ALLOW_PROVISIONAL_WALL",
    )


def _wall_rows(tasks: list[Task], device: str) -> list[str]:
    """One WALL-BASIS row per script: the slowest declared guess of the legs that run it."""
    rows = []
    for gate_cell in sorted({t.gate_cell for t in tasks}):
        legs = [t for t in tasks if t.gate_cell == gate_cell]
        guess = max(t.wall_guess_s for t in legs)
        rows += _common.wall_rows(legs, device, guess, measured=False, sequential=False, basis=None)
    return rows


def render(name: str, tasks: list[Task], *, kind: str) -> str:
    """One submit script. ``kind``: ``ral_cpu`` (array) or ``a100_job`` (legs in turn)."""
    [variant], [host_class] = {t.variant for t in tasks}, {t.host_class for t in tasks}
    instrument, phase, issue = CELLS[variant]
    sequential = kind == "a100_job"
    guesses = [t.wall_guess_s for t in tasks]
    bound = sum(guesses) if sequential else max(guesses)
    mem = MEM_GB[host_class]
    header = [
        "#!/bin/bash -l",
        "#",
        f"# {'A100 job' if sequential else 'RAL CPU array'}: the {host_class} "
        f"{DATASET_TYPE}/{variant}/{instrument} legs.",
        f"# Joint-inversion phase {phase} ({issue}): {len(tasks)} leg(s).",
        "# DRAFT: not submitted. It needs the human's go for this packet.",
        f"# GENERATED by scripts/misc/campaigns/{MODULE}.py --write; edit the generator, not this",
        "# file (the campaign test fails on a hand edit).",
        "#",
        f"# LIBRARY CODE. A private checkout of the five libraries at tag {PIN} ($PYAUTO_PRIVATE_BASE,",
        f"# default {PRIVATE_BASE}) is prepended to PYTHONPATH over the shared",
        f"# venv ($PYAUTO_HPC_BASE, default {HPC_BASE}, third-party packages only, jax >= 0.12).",
        "# The job refuses to run if a library imports from anywhere else or sits at another tag, and",
        "# after each leg it checks the row's library_revisions equal the checkout's HEADs.",
        "#",
    ]
    if variant == COLOUR:
        header += [
            "# CELLS. HST F814W and F160W, a source per band: default (coupled by the colour",
            "# regularization), independent_bands (no colour regularization, runtime only: the default",
            "# breakdown times both solves) and two_exposures (coupled, two exposures per band).",
        ]
    else:
        header += ["# CELLS. Four Euclid exposures of one lens, solved together for one source."]
    header += [
        "# Rows go to the gitignored output/joint/ scratch tree, never over results/.",
        "#",
        f"# MEMORY. --mem={mem}gb is a declared estimate; nothing is measured on RAL yet.",
        "# One leg per array task on `ral` (CPU work never goes on `gpu`)."
        if not sequential
        else "# One A100 job runs the legs in turn (JAX_PLATFORMS=cuda,cpu).",
        "#",
        "# WALL-BASIS: nothing measured on RAL yet; every leg declares a guess (3x floor).",
        f"# --time is {WALL_HEADROOM}x the submit's bound ({bound} s, "
        f"{'the legs in turn' if sequential else 'the slowest leg'}) plus {WALL_SLACK_S // 60} min, "
        f"rounded up to {WALL_ROUND_S // 60} min.",
        *_wall_rows(tasks, "a100" if sequential else "ral_cpu"),
    ]
    sbatch = _common.sbatch_block(
        name.removeprefix("submit_campaign_").removesuffix("_fp64"),
        kind,
        len(tasks),
        mem=mem,
        time=slurm_time(bound),
        throttle=None if sequential else f"%{len(tasks)}",
    )
    return _common.assemble(
        header,
        sbatch,
        None,
        _common.preamble(_campaign(), name),
        _common.manifest_arrays(tasks, RESULTS_ROOT, module=MODULE),
        _common.run_block(kind),
    )


def submits() -> dict[str, str]:
    """{repo-relative submit path: rendered text}: a RAL CPU array and an A100 job per likelihood."""
    out = {}
    for variant, (instrument, _, _) in CELLS.items():
        for host_class, folder, tag, kind in (
            ("hpc_ral_cpu", "batch_cpu", "ral_cpu", "ral_cpu"),
            ("hpc_a100", "batch_gpu", "a100", "a100_job"),
        ):
            name = f"submit_campaign_{variant}_{tag}_{instrument}_fp64"
            out[f"hpc/{folder}/{name}"] = render(name, tasks_on(variant, host_class), kind=kind)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="(re)render the submits")
    mode.add_argument("--check", action="store_true", help="exit 1 if a submit is stale")
    mode.add_argument("--list", action="store_true", help="print the manifest")
    args = parser.parse_args(argv)
    if args.list:
        for task in planned_tasks():
            print(f"{task.cell:<100} {task.script}.py {task.flags}")
        return 0
    return _common.write_or_check(submits(), ROOT, args=args, generator=f"{MODULE}.py")


if __name__ == "__main__":
    sys.exit(main())
