"""The multi_galaxy_hard (N = 40) cell's reference-host legs and their SLURM submits.

autolens_profiling#540, phase 2b. The ``multi_galaxy_hard/mge/hst`` cell (three MGE + PowerLaw
lenses, an external shear, two MGE sources; 40 free parameters; ``cell_builders/galaxy_group.py``)
is measured on the two reference hosts, with the setups the phase-2d MGE cells use
(``multi_galaxy_group_p2d.SETUPS["parametric"]``) and a gradient leg as phase 6 adds:

- ``hpc_ral_cpu``, ``jax_cpu_dense_fp64``: runtime, breakdown, gradient (a ``--partition=ral``
  array, one leg per task; CPU work never goes on ``gpu``);
- ``hpc_a100``, ``jax_gpu_dense_fp64``: runtime, breakdown, gradient (one ``--gres=gpu:1`` job on
  ``gpu`` running the three legs in turn, as the 2d batch-1 A100 jobs do).

The legs reuse the phase-2d machinery: :class:`Task` is ``multi_galaxy_group_p2d.Task`` with this
dataset type's instrument and the gradient script; the submits are assembled by ``_common.py``
(release-pinned private library checkout, import-origin + tag guard, per-leg revision check,
dataset preparation under a lock, fresh JAX compile cache per leg, ``walls.tsv`` START / WALL
lines, the XLA:CPU workaround flag on every ``JAX_PLATFORMS=cpu`` leg, 8 CPUs per task,
``NPROC=8``, BLAS threads pinned to 1, ``--config-name`` ``hpc_ral_cpu_fp64`` / ``hpc_a100_fp64``)::

    python scripts/misc/campaigns/multi_galaxy_hard_p2.py --write   # (re)render the submits
    python scripts/misc/campaigns/multi_galaxy_hard_p2.py --check   # exit 1 if a submit is stale
    python scripts/misc/campaigns/multi_galaxy_hard_p2.py --list    # print the manifest

Each leg writes its row (runtime legs also ``parity.json`` and ``fit.png``, the gradient leg
``gradient.json``) through ``--output-path`` into the mirrored cell
``results/multi_galaxy_hard/mge/hst/<setup>/<host>/`` under the gitignored scratch tree
``output/mgh_p2/`` (as phase 2d's ``output/p2d_batch1/``), never in place over ``results/``; the
rows are copied into ``results/`` by the PR that commits them. Nothing here submits anything.

PIN. ``2026.12.1.1``, the newest release (PyPI, 2026-12-01), not phase 2d's ``2026.10.25.1``:

- the RAL shared venv now carries jax / jaxlib 0.12.0.1 (upgraded 2026-11-12 with release
  2026.11.12.1), and the ``2026.10.25.1`` PyAutoNerves declares ``jax<0.12``; the multi_galaxy
  rows were measured on jax 0.11.2, so re-pinning to their tag would not reproduce their stack
  anyway, it would only run an unsupported one;
- this cell was built and validated locally (parity match, finite gradients) against the
  ``2026.12.1.1`` libraries (PyAutoGalaxy +4 commits, a test-only change and a default-argument
  fix whose only library caller passes the argument);
- ``catalogue/release_revisions.json`` publishes a record's release pin by an exact library-SHA
  match, so ``2026.12.1.1`` is added there with its five tag SHAs ("Add a tag when a campaign
  measures on it"). The private checkout ``PyAuto_2026.12.1.1`` must hold each library at that
  tag with no other tag fetched: Nerves, Array and Lens carry several release tags on the same
  commit, and the guard compares ``git describe --tags`` with the pin.

The N = 15 and N = 20 rows therefore differ from these in release and jax version as well as in
the model; the Pulse comparison should say so.

WALLS and MEMORY (no RAL measurement yet, so every WALL-BASIS row is ``source: unmeasured`` with
``probe-first: yes`` and a declared guess at the 3x floor). Local laptop, ``--fast``, 2026-12-02,
with a pytest run sharing the CPU: the runtime leg took ~2.5 min (lower 11 s, compile 26 s, vmap
first call 41 s, steady median 0.147 s per call), the gradient leg ~10 min (``value_and_grad``
compile 186 s, forward compile 36 s, FD check and step sweep, peak RSS 8.4 GB); the breakdown leg
was not run and is estimated at ~5 min (seven prefix compiles of ~40 s). The full (non-fast) legs
add the 10-repeat steady block, the headline median (<= 30 s plus the gate's 50 s), the CPU vmap
batch 3 / A100 batch 64 compile and the eager NumPy reference. RAL compiles are single-threaded
and slower per core than the laptop, so each guess is ~4-6x the laptop leg: runtime
:data:`WALL_GUESS_S` 900 s, breakdown 1200 s, gradient 1800 s. ``--time`` is
``_common.slurm_time`` of the bound at :data:`WALL_HEADROOM` 3.0 plus 15 min, rounded up to 30
min: the RAL array's slowest leg (the gradient) gives 2:00:00, the A100 job's three legs in turn
(3900 s) 3:30:00, i.e. ~12x and ~25x what the laptop needed. The reference multi_galaxy/mge rows
(N = 20) took 121-198 s for their gradient legs on these hosts (``gradient_p6.P6_WALLS``).
``--mem``: 32 GB on both, the first ``MEM_STEPS_GB`` step at or above 3x the laptop gradient
leg's 8.4 GB peak RSS (the multi_galaxy gradient legs peaked at 4.9 GB on RAL CPU and 2.9 GB on
the A100 host). After the first run, :data:`WALL_GUESS_S` gives way to the measured walls
(``walls.tsv``, ``sacct`` MaxRSS) as in phase 2d.

Stdlib only; nothing here imports the modelling stack except :func:`prepare_dataset`, which the
submits call to simulate a missing dataset under a lock.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _path in (ROOT, Path(__file__).resolve().parent, ROOT / "scripts" / "misc"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import _common  # noqa: E402
import multi_galaxy_group_p2d as p2d  # noqa: E402
from cell_builders import galaxy_group as gg  # noqa: E402  (stdlib at import)

MODULE = "multi_galaxy_hard_p2"
#: The newest release (module docstring, PIN) and the private RAL checkout at that tag.
PIN = "2026.12.1.1"
PRIVATE_BASE = f"/mnt/ral/jnightin/profiling/PyAuto_{PIN}"
HPC_BASE = p2d.HPC_BASE
ISSUE = "autolens_profiling#540"
RESULTS_ROOT = "$AP_ROOT/output/mgh_p2"

DATASET_TYPE = "multi_galaxy_hard"
VARIANT = "mge"
INSTRUMENT = gg.INSTRUMENTS[DATASET_TYPE]
#: The 2d MGE setups per reference host (one each) and the three measurements of each.
SETUPS = p2d.SETUPS["parametric"]
MEASUREMENTS = ("runtime", "breakdown", "gradient")

#: Declared per-leg wall guesses (``source: unmeasured``; module docstring, WALLS).
WALL_GUESS_S = {"runtime": 900, "breakdown": 1200, "gradient": 1800}
WALL_HEADROOM = 3.0
WALL_SLACK_S = 900
WALL_ROUND_S = 1800
#: The laptop gradient leg's peak RSS (GB, ``--fast``) and the --mem rule built on it.
LOCAL_PEAK_RSS_GB = 8.4
MEM_HEADROOM = 3.0
MEM_STEPS_GB = p2d.MEM_STEPS_GB


@dataclass(frozen=True, order=True)
class Task(p2d.Task):
    """A 2d task on ``multi_galaxy_hard``: its instrument is this module's, and the gradient
    leg runs the cell's ``gradient_breakdown.py`` (the runtime script with ``--gradient``, the
    same flags), as phase 6 does."""

    @property
    def instrument(self) -> str:
        return gg.INSTRUMENTS[self.dataset_type]

    @property
    def script(self) -> str:
        if self.measurement == "gradient":
            return f"{self.dataset_type}/{self.variant}/gradient_breakdown"
        return super().script


def planned_tasks() -> list[Task]:
    """The six legs: three measurements on each reference host, sorted."""
    return sorted(
        Task(DATASET_TYPE, VARIANT, setup_id, host_class, measurement)
        for host_class, setups in SETUPS.items()
        for setup_id in setups
        for measurement in MEASUREMENTS
    )


def tasks_on(host_class: str) -> list[Task]:
    return [t for t in planned_tasks() if t.host_class == host_class]


def wall_bound_s(tasks: list[Task], *, sequential: bool) -> int:
    """The guessed wall a submit must hold: its slowest leg (array) or their sum (one job)."""
    walls = [WALL_GUESS_S[t.measurement] for t in tasks]
    return sum(walls) if sequential else max(walls)


def slurm_time(seconds: float) -> str:
    return _common.slurm_time(
        seconds, headroom=WALL_HEADROOM, slack_s=WALL_SLACK_S, round_s=WALL_ROUND_S
    )


def mem_gb() -> int:
    return next(step for step in MEM_STEPS_GB if step >= MEM_HEADROOM * LOCAL_PEAK_RSS_GB)


# --------------------------------------------------------------------------- dataset preflight


def prepare_dataset(instrument: str, root: Path = ROOT) -> None:
    """Simulate ``dataset/multi_galaxy_hard/hst`` if missing, under a lock (the submits'
    ``prepare_dataset`` hook)."""
    if instrument != INSTRUMENT:
        raise SystemExit(f"{DATASET_TYPE} is measured at {INSTRUMENT} only, not {instrument!r}")
    gg.ensure_dataset(DATASET_TYPE, root)


# --------------------------------------------------------------------------- submit rendering


def _campaign() -> _common.Campaign:
    return _common.Campaign(
        pin_var="MGH_PIN",
        pin=PIN,
        hpc_base=HPC_BASE,
        private_base=PRIVATE_BASE,
        logs="mgh_logs",
        prefix="mgh",
        module=MODULE,
        allow_var="MGH_ALLOW_PROVISIONAL_WALL",
    )


def _guesses(tasks: list[Task]) -> list[str]:
    """The guessed WALL-BASIS rows, one per (gate cell, instrument): each leg its own guess."""
    rows = []
    for t in tasks:
        rows += _common.wall_rows(
            [t],
            "ral_cpu" if t.host_class == "hpc_ral_cpu" else "a100",
            WALL_GUESS_S[t.measurement],
            measured=False,
            sequential=False,
            basis=None,
        )
    return rows


def render(name: str, tasks: list[Task], *, kind: str, title: str) -> str:
    """One submit script. ``kind``: ``ral_cpu`` (array) or ``a100_job`` (legs in turn)."""
    sequential = kind == "a100_job"
    bound = wall_bound_s(tasks, sequential=sequential)
    time = slurm_time(bound)
    mem = mem_gb()
    header = [
        "#!/bin/bash -l",
        "#",
        f"# {title}",
        f"# The multi_galaxy_hard N = 40 cell ({ISSUE}, phase 2b): {len(tasks)} leg(s).",
        f"# GENERATED by scripts/misc/campaigns/{MODULE}.py --write; edit the generator, not this",
        "# file (the campaign test fails on a hand edit). Set up the RAL worktree first with",
        "# hpc/ral_setup_multi_galaxy_hard.sh (it prints SETUP_OK).",
        "#",
        f"# LIBRARY CODE. A private checkout of the five libraries at tag {PIN} ($PYAUTO_PRIVATE_BASE,",
        f"# default {PRIVATE_BASE}) is prepended to PYTHONPATH over the shared venv",
        f"# ($PYAUTO_HPC_BASE, default {HPC_BASE}, third-party packages only). The job refuses to",
        "# run if a library imports from anywhere else or sits at another tag, and after each leg it",
        "# checks the row's library_revisions equal the checkout's HEADs. AP_ROOT is the checkout",
        "# this was submitted from (hpc/<batch>/../..).",
        "#",
        "# CELLS. Every leg runs one script of the multi_galaxy_hard/mge cell (the shared",
        "# galaxy/group driver; the gradient leg is likelihood_runtime.py with --gradient) and",
        "# writes its row (runtime: also parity.json and fit.png) into the mirrored cell named by",
        "# --output-path under the gitignored output/mgh_p2/ scratch tree, never over results/.",
        "#",
        f"# MEMORY. --mem={mem}gb: the first {'/'.join(map(str, MEM_STEPS_GB))} GB step at or above",
        f"# {MEM_HEADROOM}x the laptop gradient leg's {LOCAL_PEAK_RSS_GB} GB peak RSS (no RAL measurement yet).",
    ]
    if kind == "ral_cpu":
        header += [
            "# One leg per array task on `ral` (CPU work never goes on `gpu`); JAX CPU legs get",
            "# NPROC=8 and the XLA:CPU workaround flag.",
        ]
    else:
        header += [
            "# One A100 job runs the hpc_a100 legs in turn (JAX_PLATFORMS=cuda,cpu).",
        ]
    header += [
        "#",
        "# WALL-BASIS: nothing measured on RAL yet; every leg declares a guess (3x floor) from the",
        f"# laptop --fast legs (module docstring). --time is {WALL_HEADROOM}x the submit's bound "
        f"({bound} s,",
        f"# {'the legs in turn' if sequential else 'the slowest leg'}) plus {WALL_SLACK_S // 60} min, "
        f"rounded up to {WALL_ROUND_S // 60} min.",
        *_guesses(tasks),
    ]
    job = f"mgh_{name.split('mgh_', 1)[1]}"
    sbatch = _common.sbatch_block(
        job,
        kind,
        len(tasks),
        mem=mem,
        time=time,
        throttle=f"%{len(tasks)}" if kind == "ral_cpu" else None,
    )
    campaign = _campaign()
    return _common.assemble(
        header,
        sbatch,
        None,
        _common.preamble(campaign, name),
        _common.manifest_arrays(tasks, RESULTS_ROOT, module=MODULE),
        _common.run_block(kind),
    )


RAL_CPU_SUBMIT = f"hpc/batch_cpu/submit_campaign_mgh_{DATASET_TYPE}_ral_cpu_{INSTRUMENT}_fp64"
A100_SUBMIT = f"hpc/batch_gpu/submit_campaign_mgh_{DATASET_TYPE}_a100_{INSTRUMENT}_fp64"


def submits() -> dict[str, str]:
    """{repo-relative submit path: rendered text}."""
    return {
        RAL_CPU_SUBMIT: render(
            Path(RAL_CPU_SUBMIT).name,
            tasks_on("hpc_ral_cpu"),
            kind="ral_cpu",
            title=f"RAL CPU array: the hpc_ral_cpu {DATASET_TYPE}/{VARIANT}/{INSTRUMENT} legs.",
        ),
        A100_SUBMIT: render(
            Path(A100_SUBMIT).name,
            tasks_on("hpc_a100"),
            kind="a100_job",
            title=f"A100 job: the hpc_a100 {DATASET_TYPE}/{VARIANT}/{INSTRUMENT} legs.",
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="(re)render the submits")
    mode.add_argument("--check", action="store_true", help="exit 1 if a submit is stale")
    mode.add_argument("--list", action="store_true", help="print the manifest")
    args = parser.parse_args(argv)
    if args.list:
        for task in planned_tasks():
            print(f"{task.cell:<72} {task.script}.py {task.flags}")
        return 0
    return _common.write_or_check(submits(), ROOT, args=args, generator=f"{MODULE}.py")


if __name__ == "__main__":
    sys.exit(main())
