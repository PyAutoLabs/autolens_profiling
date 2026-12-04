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
the A100 host).

MEASURED (phase 2c): the A100 job RAL 419756 (euclid-ral-gpu-2, 2026-12-02, exit 0, sacct Elapsed
518 s, .batch MaxRSS 4084032 KiB = 3.9 GiB) measured its three legs (``walls.tsv`` WALL: breakdown
119 s, gradient 319 s, runtime 72 s; :data:`MEASURED_WALLS`). The A100 submit now cites them as
phase 2d's batch 1 cites batch 0 (``source: measured-wall``, ``median: included``): ``--time`` is
:data:`p2d.WALL_HEADROOM` 1.25x the larger of the legs' sum and the job's Elapsed, plus 15 min,
rounded up to 30 min (0:30:00); ``--mem`` the next 16/32/64 GB step at or above
:data:`p2d.MEM_HEADROOM` 1.5x the measured MaxRSS, at least 16 GB (16 GB). The rows' own in-process
peaks were 1.7 GB (runtime), 1.4 GB (breakdown) and 4.2 GB (gradient). A sequential job has one
sacct record, so each leg's measured wall is its WALL line (the job's 8 s of dataset preflight is
in its Elapsed, which bounds ``--time``).

MEASURED (phase 2c-CPU): the RAL CPU array 419755 (``ral``, 8 CPUs per task, 2026-12-02, every
task exit 0, parity match) measured its three legs, one per array task (SLURM job ids 419757,
419758, 419755; ``walls.tsv`` WALL: breakdown 119 s, gradient 246 s, runtime 90 s;
:data:`MEASURED_WALLS`, cited by array index ``419755_<task>``). sacct Elapsed was 174 s, 302 s
and 145 s, and .batch MaxRSS 0.86 GB, 7.07 GB (the gradient task) and 0.83 GB. The array submit
cites them as the A100 job does: ``--time`` is :data:`p2d.WALL_HEADROOM` 1.25x the slowest leg's
wall, or the slowest task's Elapsed (302 s) if larger, plus 15 min, rounded up to 30 min
(0:30:00); ``--mem`` the next 16/32/64 GB step at or above :data:`p2d.MEM_HEADROOM` 1.5x the
gradient task's MaxRSS (7.07 GiB, stored as 7.07 x 2**20 KiB), at least 16 GB (16 GB). The three
tasks shared one node (load average ~37 at their ends), so the walls carry that contention; the
rows' in-process peaks were 8.3 GB (gradient), 1.2 GB (runtime) and 1.0 GB (breakdown).

PIXELIZED VARIANTS (autolens_profiling#544, phase 1). The ``multi_galaxy_hard/delaunay/hst``
(N = 35) and ``multi_galaxy_hard/rectangular/hst`` (N = 37) cells: the same dataset (no
re-simulation), lenses and shear, with one standard-size production pixelization source
reconstructing both z = 1.0 sources (``galaxy_group.build_model``). They are GPU-only (human
scope ruling 2026-12-04): the three ``jax_gpu_dense_fp64@hpc_a100`` legs (runtime, breakdown,
gradient) in one A100 job per variant (:data:`VARIANT_SUBMITS`), no ``hpc_ral_cpu`` leg
(:data:`HOSTS_BY_VARIANT`). The mge submits and their measured walls above are unchanged. Nothing is measured on RAL yet, so their WALL-BASIS
rows are ``source: unmeasured`` with ``probe-first: yes`` and :data:`WALL_GUESS_S` per variant.
Those guesses are PROVISIONAL (:data:`PROVISIONAL_VARIANTS`); the human sizes them before
anything is submitted. Laptop pilot (2026-12-04, JAX CPU dense ``--fast``, a correctness check
sharing the CPU with another job): runtime legs 159 s (delaunay) / 121 s (rectangular), gradient
legs 861 s / 641 s at 17.2 / 16.6 GB peak RSS; parity matched, log evidence and gradients finite.
The A100 guesses scale the measured mge A100 walls (72 / 119 / 319 s) by ~8x for runtime and
breakdown and ~6x for the gradient (the multi_galaxy pixelized A100 rows' per-call cost is ~5-7x
their MGE row's): 600 / 900 / 1800 s, the job's three legs in turn 3300 s, ``--time`` 3:00:00.
``--mem`` is 3x the laptop gradient leg's peak RSS (:data:`LOCAL_PEAK_RSS_GB`), 64 GB, also
provisional (the mge A100 job's MaxRSS was 3.9 GiB against an 8.4 GB laptop peak).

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
#: The cell variants: mge (#540, measured) and the pixelized pair (#544, phase 1).
VARIANTS = ("mge", "delaunay", "rectangular")
#: Free parameters per variant (``galaxy_group.build_model``) and the issue that added it.
PRIOR_COUNTS = {"mge": 40, "delaunay": 35, "rectangular": 37}
VARIANT_ISSUES = {
    "mge": ISSUE,
    "delaunay": "autolens_profiling#544",
    "rectangular": "autolens_profiling#544",
}
INSTRUMENT = gg.INSTRUMENTS[DATASET_TYPE]
#: The 2d MGE setups per reference host (one each) and the three measurements of each.
SETUPS = p2d.SETUPS["parametric"]
MEASUREMENTS = ("runtime", "breakdown", "gradient")

#: Declared per-leg wall guesses (``source: unmeasured``; module docstring, WALLS and
#: PIXELIZED VARIANTS), per variant. The pixelized ones are PROVISIONAL placeholders.
WALL_GUESS_S = {
    "mge": {"runtime": 900, "breakdown": 1200, "gradient": 1800},
    "delaunay": {"runtime": 600, "breakdown": 900, "gradient": 1800},
    "rectangular": {"runtime": 600, "breakdown": 900, "gradient": 1800},
}
#: Variants whose walls / memory are provisional (not yet sized from a pilot or RAL run).
PROVISIONAL_VARIANTS = ("delaunay", "rectangular")
WALL_HEADROOM = 3.0
WALL_SLACK_S = 900
WALL_ROUND_S = 1800
#: The laptop gradient leg's peak RSS (GB, ``--fast``) per variant and the --mem rule built on it.
LOCAL_PEAK_RSS_GB = {"mge": 8.4, "delaunay": 17.2, "rectangular": 16.6}
MEM_HEADROOM = 3.0
MEM_STEPS_GB = p2d.MEM_STEPS_GB

#: Measured legs (module docstring, MEASURED): cell -> (walls.tsv WALL seconds, job_leg ref).
MEASURED_WALLS = {
    "multi_galaxy_hard/mge/hst jax_gpu_dense_fp64@hpc_a100 [breakdown]": (119, "419756_0"),
    "multi_galaxy_hard/mge/hst jax_gpu_dense_fp64@hpc_a100 [gradient]": (319, "419756_1"),
    "multi_galaxy_hard/mge/hst jax_gpu_dense_fp64@hpc_a100 [runtime]": (72, "419756_2"),
    "multi_galaxy_hard/mge/hst jax_cpu_dense_fp64@hpc_ral_cpu [breakdown]": (119, "419755_0"),
    "multi_galaxy_hard/mge/hst jax_cpu_dense_fp64@hpc_ral_cpu [gradient]": (246, "419755_1"),
    "multi_galaxy_hard/mge/hst jax_cpu_dense_fp64@hpc_ral_cpu [runtime]": (90, "419755_2"),
}
#: Per measured host class: (sacct Elapsed seconds, sacct .batch MaxRSS KiB, job). A sequential
#: job's Elapsed is the job's; an array's is its slowest task's (the gradient task, 419755_1).
MEASURED_JOBS = {
    "hpc_a100": (518, 4084032, "419756"),
    "hpc_ral_cpu": (302, round(7.07 * 2**20), "419755"),
}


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


#: The reference hosts each variant is measured on: mge both, the pixelized pair the A100 only
#: (GPU-only, human scope ruling 2026-12-04).
HOSTS_BY_VARIANT = {
    "mge": ("hpc_ral_cpu", "hpc_a100"),
    "delaunay": ("hpc_a100",),
    "rectangular": ("hpc_a100",),
}


def planned_tasks(variants=VARIANTS) -> list[Task]:
    """The legs, sorted: three measurements on each of the variant's reference hosts (mge: six;
    delaunay, rectangular: the three A100 legs)."""
    return sorted(
        Task(DATASET_TYPE, variant, setup_id, host_class, measurement)
        for variant in variants
        for host_class, setups in SETUPS.items()
        if host_class in HOSTS_BY_VARIANT[variant]
        for setup_id in setups
        for measurement in MEASUREMENTS
    )


def tasks_on(host_class: str, variant: str = VARIANT) -> list[Task]:
    return [t for t in planned_tasks((variant,)) if t.host_class == host_class]


def is_measured(tasks: list[Task]) -> bool:
    """True when every leg of a submit has a measured wall (then it cites them)."""
    return all(t.cell in MEASURED_WALLS for t in tasks)


def measured_wall(task: Task) -> tuple[int, str]:
    return MEASURED_WALLS[task.cell]


WALL_BASIS = _common.WallBasis(
    measured_wall=measured_wall,
    basis_leg=lambda task: task,
    limitations={},
    walls={cell: (wall, wall, ref) for cell, (wall, ref) in MEASURED_WALLS.items()},
    headroom=p2d.WALL_HEADROOM,
)


def wall_bound_s(tasks: list[Task], *, sequential: bool) -> int:
    """The wall a submit must hold: its slowest leg (array) or their sum (one job), measured
    (bounded below by the job's sacct Elapsed) or guessed."""
    if is_measured(tasks):
        walls = [measured_wall(t)[0] for t in tasks]
        bound = sum(walls) if sequential else max(walls)
        hosts = {t.host_class for t in tasks}
        return max([bound, *(MEASURED_JOBS[h][0] for h in hosts if h in MEASURED_JOBS)])
    walls = [WALL_GUESS_S[t.variant][t.measurement] for t in tasks]
    return sum(walls) if sequential else max(walls)


def slurm_time(seconds: float, *, measured: bool = False) -> str:
    if measured:
        return p2d.slurm_time(seconds)
    return _common.slurm_time(
        seconds, headroom=WALL_HEADROOM, slack_s=WALL_SLACK_S, round_s=WALL_ROUND_S
    )


def mem_gb(host_class: str | None = None, variant: str = VARIANT) -> int:
    """--mem: from the measured sacct MaxRSS (phase 2d's rule) when there is one (mge only),
    else from the variant's laptop gradient leg's peak."""
    if host_class in MEASURED_JOBS and variant == VARIANT:
        peak_gib = MEASURED_JOBS[host_class][1] / 2**20
        need = max(p2d.BATCH1_MEM_FLOOR_GB, p2d.MEM_HEADROOM * peak_gib)
    else:
        need = MEM_HEADROOM * LOCAL_PEAK_RSS_GB[variant]
    return next(step for step in MEM_STEPS_GB if step >= need)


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


def _basis_rows(tasks: list[Task], measured: bool) -> list[str]:
    """The WALL-BASIS rows, one per (gate cell, instrument): each leg its own measured wall or
    guess."""
    rows = []
    for t in tasks:
        rows += _common.wall_rows(
            [t],
            "ral_cpu" if t.host_class == "hpc_ral_cpu" else "a100",
            None if measured else WALL_GUESS_S[t.variant][t.measurement],
            measured=measured,
            sequential=False,
            basis=WALL_BASIS if measured else None,
        )
    return rows


def render(name: str, tasks: list[Task], *, kind: str, title: str) -> str:
    """One submit script. ``kind``: ``ral_cpu`` (array) or ``a100_job`` (legs in turn)."""
    sequential = kind == "a100_job"
    measured = is_measured(tasks)
    [host_class] = {t.host_class for t in tasks}
    [variant] = {t.variant for t in tasks}
    bound = wall_bound_s(tasks, sequential=sequential)
    time = slurm_time(bound, measured=measured)
    mem = mem_gb(host_class if measured else None, variant)
    phase = "phase 2b" if variant == VARIANT else "phase 1"
    header = [
        "#!/bin/bash -l",
        "#",
        f"# {title}",
        f"# The multi_galaxy_hard N = {PRIOR_COUNTS[variant]} cell ({VARIANT_ISSUES[variant]}, "
        f"{phase}): {len(tasks)} leg(s).",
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
        f"# CELLS. Every leg runs one script of the multi_galaxy_hard/{variant} cell (the shared",
        "# galaxy/group driver; the gradient leg is likelihood_runtime.py with --gradient) and",
        "# writes its row (runtime: also parity.json and fit.png) into the mirrored cell named by",
        "# --output-path under the gitignored output/mgh_p2/ scratch tree, never over results/.",
        "#",
    ]
    if measured:
        _, kib, job = MEASURED_JOBS[host_class]
        header += [
            f"# MEMORY. --mem={mem}gb: the next {'/'.join(map(str, MEM_STEPS_GB))} GB step at or above",
            f"# {p2d.MEM_HEADROOM}x the measured sacct MaxRSS ({kib / 2**20:.1f} GiB, job {job}), "
            f"at least {p2d.BATCH1_MEM_FLOOR_GB} GB.",
        ]
    else:
        header += [
            f"# MEMORY. --mem={mem}gb: the first {'/'.join(map(str, MEM_STEPS_GB))} GB step at or above",
            f"# {MEM_HEADROOM}x the laptop gradient leg's {LOCAL_PEAK_RSS_GB[variant]} GB peak RSS (no RAL measurement yet).",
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
    if sequential:
        span = "the legs in turn, or the job's sacct Elapsed if larger"
    elif measured:
        span = "the slowest leg, or the slowest task's sacct Elapsed if larger"
    else:
        span = "the slowest leg"
    if measured:
        header += [
            "#",
            f"# WALL-BASIS: measured by job {MEASURED_JOBS[host_class][2]} (walls.tsv); --time is "
            f"{p2d.WALL_HEADROOM}x the submit's",
            f"# bound ({bound} s, {span}) plus {p2d.WALL_MIN_SLACK_S // 60} min, rounded up to "
            f"{p2d.WALL_ROUND_S // 60} min.",
        ]
    else:
        header += [
            "#",
            "# WALL-BASIS: nothing measured on RAL yet; every leg declares a guess (3x floor) from the",
            f"# laptop --fast legs (module docstring). --time is {WALL_HEADROOM}x the submit's bound "
            f"({bound} s,",
            f"# {span}) plus {WALL_SLACK_S // 60} min, rounded up to {WALL_ROUND_S // 60} min.",
        ]
        if variant in PROVISIONAL_VARIANTS:
            header += [
                "# PROVISIONAL: these guesses and --mem come from the laptop pilot and the mge A100",
                "# walls only; size them (module docstring, PIXELIZED VARIANTS) before submitting.",
            ]
    header += _basis_rows(tasks, measured)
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


#: Each variant's (RAL CPU array or None, A100 job) submits; mge keeps its #540 names, the
#: GPU-only pixelized variants have no RAL CPU array.
VARIANT_SUBMITS = {
    VARIANT: (RAL_CPU_SUBMIT, A100_SUBMIT),
    **{
        v: (None, f"hpc/batch_gpu/submit_campaign_mgh_{DATASET_TYPE}_{v}_a100_{INSTRUMENT}_fp64")
        for v in VARIANTS
        if v != VARIANT
    },
}


def submits() -> dict[str, str]:
    """{repo-relative submit path: rendered text}: mge's two, one A100 job per pixelized variant."""
    out = {}
    for variant, (cpu, a100) in VARIANT_SUBMITS.items():
        if cpu is not None:
            out[cpu] = render(
                Path(cpu).name,
                tasks_on("hpc_ral_cpu", variant),
                kind="ral_cpu",
                title=f"RAL CPU array: the hpc_ral_cpu {DATASET_TYPE}/{variant}/{INSTRUMENT} legs.",
            )
        out[a100] = render(
            Path(a100).name,
            tasks_on("hpc_a100", variant),
            kind="a100_job",
            title=f"A100 job: the hpc_a100 {DATASET_TYPE}/{variant}/{INSTRUMENT} legs.",
        )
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
            print(f"{task.cell:<72} {task.script}.py {task.flags}")
        return 0
    return _common.write_or_check(submits(), ROOT, args=args, generator=f"{MODULE}.py")


if __name__ == "__main__":
    sys.exit(main())
