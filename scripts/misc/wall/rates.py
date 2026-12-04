"""Per-cell measured step rates for HPC submit `--time` estimates.

Populated **only** from rates measured on the cell the row names. Nothing in
this table is interpolated, extrapolated, or carried over from a neighbouring
cell — that carry-over is the defect this module exists to prevent.

Why it exists
-------------

`submit_phase8b_bijector_a100` set ``--time=0:30:00`` and justified it in its
own comment with an **MGE** step rate, for an array whose arms were mostly
``knn`` and ``delaunay_adapt_split``. (That submit was removed with the retired
inference programme; it survives in PyAutoGut ref `refs/heads/archive/condemned/autolens-profiling/inference-programme` @ `c8b605801068ec3de04314b47da8f7272a038ba1`.)
Rates measured on RAL 2026-08-25 (from the truncated arms of job 340576):

===================== ========== ==================
cell                  s/step     3000 steps
===================== ========== ==================
mge                   0.117      ~350 s
knn                   2.20       ~1.8 h  (19x)
delaunay_adapt_split  4.85       ~4.0 h  (41x)
===================== ========== ==================

The knn / delaunay_adapt_split rows were re-measured 2026-08-27 from the
COMPLETED arms of jobs 341874/341875 and moved by 1.4% and 0.4% respectively —
the truncated-arm recovery above was sound. The delaunay row quotes its
SLOWEST arm: its full walls span 2.18-4.85 s/step with the spread tracking
``log_det_method`` / ``bijector``, neither of which is in the key.

So the "6x headroom" the comment claimed was ~8x short for knn and ~16x short
for delaunay. **35 of 39 arms were killed at ~12% of budget**, losing an
overnight A100 block; the only 4 that finished were the mge controls — the
cells the citation actually described.

Pixelized cells are per-eval-inversion bound and parametric cells are not.
Nothing about a step rate is portable across that boundary.

The rule
--------

Never carry a ``--time`` justification across cells. Derive it from a measured
rate for *that* cell, and when no measurement exists, run one short arm first —
a 30-minute truncated arm still measures s/step, which is exactly how the
numbers above were recovered from the failed block.

`wall/check_submits.py` enforces this on every submit that declares a
``# WALL-BASIS:`` block; `hpc/README.md` states the authoring contract.

Table shape
-----------

Keys are ``(dataset, cell, instrument, device, precision, n_lanes,
batch_size)``. ``batch_size`` is part of the key — not a detail — because the
unbatched MGE lane rows and the ``batch_size=4`` pixelized rows are genuinely
different configurations of the same cell, and their rates differ by more than
2x at the same lane count. ``None`` means the arm ran unbatched.

Adding a row
------------

1. Measure it on the cell itself — a full arm, or a truncated one (steps
   completed / wall elapsed, from the arm's own log).
2. Add the row below with an inline comment naming the job and date.
3. Add or extend the matching ``PROVENANCE`` entry.
4. Point the submit's ``# WALL-BASIS:`` block at it with ``source: rates``.
"""

from __future__ import annotations

# Key: (dataset, cell, instrument, device, precision, n_lanes, batch_size)
# Value: seconds per step, measured on that exact configuration.
STEP_RATE: dict[tuple[str, str, str, str, str, int, int | None], float] = {
    # =========================================================================
    # Pixelized imaging cells, 16 lanes, batch_size=4 (the mandatory chunking
    # on pixelized cells). Measured 2026-08-25 from the truncated arms of RAL
    # job 340576 — the block that phase8b's MGE citation killed.
    # =========================================================================
    # Both rows were re-measured 2026-08-27 from the COMPLETED 3000-step arms of
    # RAL jobs 341874 / 341875 — full walls, not the truncated arms of 340576 —
    # and the truncated estimates survived: knn 2.23 -> 2.20 (1.4%),
    # delaunay_adapt_split 4.83 -> 4.85 (0.4%). See PROVENANCE
    # `pixelized_hst_a100_fp64_n16_b4_full_arms` for the per-arm walls.
    #
    # delaunay_adapt_split is quoted at its SLOWEST measured arm on purpose.
    # Its full arms span 6531-14540 s (2.18-4.85 s/step) and the spread is not
    # noise: it tracks `log_det_method` and `bijector`, neither of which is in
    # this table's key. An array submit is sized by its slowest cell, and a
    # single-valued row for a cell whose rate varies 2.2x must quote the slow
    # end or it is a budget that kills arms. Do NOT read this row as "what a
    # delaunay arm costs" — read it as "what the slowest one cost".
    ("imaging", "delaunay_adapt_split", "hst", "a100", "fp64", 16, 4): 4.85,  # 3000 steps ~ 4.0 h
    ("imaging", "knn", "hst", "a100", "fp64", 16, 4): 2.20,  # 3000 steps ~ 1.8 h
    #
    # The MGE control arms from the same job — the 4 of 39 that completed.
    # 41x faster than delaunay_adapt_split at the SAME lanes/batch_size.
    ("imaging", "mge", "hst", "a100", "fp64", 16, 4): 0.117,  # 3000 steps ~ 350 s
    #
    # =========================================================================
    # Parametric imaging cell, unbatched, per lane tier. Measured on A100 fp64
    # with a warm compile cache (the rows the since-removed n16/n64/n256
    # multi_start_prodigy submits cited in their own ESTIMATED WALL blocks).
    # They are MGE-only and must never be quoted for a pixelized cell.
    # =========================================================================
    ("imaging", "mge", "hst", "a100", "fp64", 16, None): 0.05,  # ~150 s at the 3000-step ceiling
    ("imaging", "mge", "hst", "a100", "fp64", 64, None): 0.19,  # ~570 s
    ("imaging", "mge", "hst", "a100", "fp64", 256, None): 0.77,  # ~2300 s
    #
    # =========================================================================
    # Gradient MCMC (`nuts`) on the parametric imaging cell, 4 vmapped chains.
    # THE STEP UNIT IS DIFFERENT HERE AND MUST NOT BE MIXED WITH THE ROWS ABOVE.
    # Every row above is seconds per OPTIMIZER step, which is one likelihood
    # evaluation. A NUTS "step" is one draw of the sampler — a whole leapfrog
    # trajectory, up to 2**max_num_doublings evaluations — so this row is
    # seconds per DRAW across all 4 chains advancing in lockstep, and `lanes`
    # names the chain count. Measured 2026-08-29 on RAL job 341981 task 1
    # (the WARM arm; see PROVENANCE `nuts_mge_hst_a100_fp64_c4_warm`):
    # 1368.78 s total wall / 400 draws (200 warmup + 200 samples) = 3.42 s per
    # draw, 35,523 likelihood+gradient evaluations = 88.8 evals per draw
    # (22.2 per chain per draw) = 38.53 ms per eval.
    #
    # WARM ONLY. The COLD arm of the same job (task 0, identical model, seed and
    # chain count, InitializerBall instead of warm start points) TIMED OUT at
    # 45:26 still inside window adaptation and produced no result — so a cold
    # start costs MORE than 2726 s and this row cannot size one. Sizing a cold
    # NUTS job from it is the cross-configuration substitution this module
    # exists to refuse.
    ("imaging", "mge", "hst", "a100", "fp64", 4, None): 3.42,  # 400 draws ~ 1369 s, WARM
    #
    # NOTE — the n128 tier is deliberately ABSENT. The submit that ran it cited
    # ~0.38 s/step interpolated between the n64 and n256 rows, not measured. An
    # interpolated rate is exactly the kind of unearned citation this table
    # refuses to carry; that submit declared `source: measured-wall` against its
    # observed runs instead.
}

PROVENANCE: dict[str, str] = {
    "pixelized_hst_a100_fp64_n16_b4": (
        "measured 2026-08-25 on RAL A100 (job 340576) from the truncated arms of the "
        "Phase 8B bijector A/B; steps completed / wall elapsed per arm. 35 of 39 arms "
        "were killed at ~12% of a 0:30:00 budget set from an MGE citation — these are "
        "the rates recovered from that failure. Write-up: archived in "
        "PyAutoGut ref `refs/heads/archive/condemned/autolens-profiling/inference-programme` @ `c8b605801068ec3de04314b47da8f7272a038ba1`."
    ),
    "pixelized_hst_a100_fp64_n16_b4_full_arms": (
        "re-measured 2026-08-27 on RAL A100 from the COMPLETED 3000-step arms of jobs "
        "341874 / 341875 (Phase 8B bijector A/B, 16 lanes / batch_size=4). knn: "
        "6530-6600 s total wall across arms -> 2.18-2.20 s/step. delaunay_adapt_split: "
        "6531-14540 s -> 2.18-4.85 s/step, and the spread is structured, not noise — "
        "cholesky arms 3.6-4.0 h, slogdet+log_reg 3.1-3.7 h, slogdet+none 1.8 h. "
        "log_det_method and bijector are NOT in this table's key, so the row quotes the "
        "slowest arm; anything else would under-size an array sized by its slowest cell. "
        "These full walls confirm the 2026-08-25 truncated-arm rates (340576) to within "
        "1.4% (knn) and 0.4% (delaunay_adapt_split) — the recovery method was sound."
    ),
    "nuts_mge_hst_a100_fp64_c4_warm": (
        "measured 2026-08-29 on RAL A100 (job 341981, task 1 — the WARM arm of the Phase 6 "
        "af.BlackJAXNUTS probe, autolens_profiling#187). num_chains=4, num_warmup=200, "
        "num_samples=200, target_accept=0.8, max_num_doublings=10, "
        "inverse_mass_matrix=diagonal, seed 0, visualization disabled, start points drawn "
        "from a completed MultiStartProdigy MGE MAP fit and jittered 0.05 sigma. Total wall "
        "1368.78 s over 400 draws -> 3.42 s per draw; 35,523 logl/gradient evals -> 38.53 ms "
        "per eval and 88.8 evals per draw. The per-eval number is the one comparable with "
        "the optimizer rows above (MGE unbatched n16 is 0.05 s/step); the per-DRAW number is "
        "the one a submit multiplies by a knowable step count, because the eval count depends "
        "on the tree depth NUTS chooses and is not knowable in advance. "
        "DO NOT use this row for a cold start: the cold arm of the same job (task 0) timed "
        "out at 45:26 inside warmup with no result, so cold is >2726 s and unmeasured. "
        "The posterior this arm produced is INVALID (rhat_max 3.89, 400/800 divergences, "
        "ess_min 2.0) — this row is a wall-clock rate, not a certificate that the "
        "configuration samples correctly. Write-up: archived in "
        "PyAutoGut ref `refs/heads/archive/condemned/autolens-profiling/inference-programme` @ `c8b605801068ec3de04314b47da8f7272a038ba1`."
    ),
    "mge_hst_a100_fp64_unbatched": (
        "A100 fp64 with a warm compile cache, as cited by the since-removed "
        "n16/n64/n256 multi_start_prodigy submits' own ESTIMATED WALL blocks. "
        "MGE only."
    ),
}


# ---------------------------------------------------------------------------
# The headline steady median's extra calls (timing-noise audit P8, phase 10)
# ---------------------------------------------------------------------------
#
# Since fix phase 5 every runtime cell (and since phase 10 the interferometer breakdown cells, the
# datacube cell and the two mge_mass cells) times a steady median of its compiled pipeline after
# the legacy block: ``likelihood_breakdown/timing.py::headline_steady_median``, MIN_STEADY_WARM
# warm calls plus n_timed = HEADLINE_MEDIAN_BUDGET_S / block mean, clamped to
# [HEADLINE_MEDIAN_MIN_TIMED, HEADLINE_MEDIAN_MAX_TIMED], and none at all above
# HEADLINE_MEDIAN_MAX_BLOCK_MEAN_S per call. Those calls are wall clock a measured wall taken
# before the median existed does not contain. The constants are mirrored here (this module is
# pure stdlib; ``timing.py`` imports jax) and pinned equal by
# ``scripts/misc/likelihood_breakdown/test/test_headline_completion.py::test_the_wall_constants_mirror_the_producer``.
HEADLINE_MEDIAN_MIN_STEADY_WARM = 5
HEADLINE_MEDIAN_BUDGET_S = 30.0
HEADLINE_MEDIAN_MIN_TIMED = 20
HEADLINE_MEDIAN_MAX_TIMED = 200
HEADLINE_MEDIAN_MAX_BLOCK_MEAN_S = 2.0

#: Scripts that take the headline median (repo-layout paths; legacy paths resolve through
#: ``_script_routes``). Each invocation adds at most :func:`headline_median_extra_wall_s`.
HEADLINE_MEDIAN_SCRIPTS = frozenset(
    {
        "scripts/imaging/delaunay/likelihood_runtime.py",
        "scripts/imaging/delaunay_nn/likelihood_runtime.py",
        "scripts/imaging/mge/likelihood_runtime.py",
        "scripts/imaging/rectangular/likelihood_runtime.py",
        "scripts/interferometer/delaunay/likelihood_runtime.py",
        "scripts/interferometer/mge/likelihood_runtime.py",
        "scripts/interferometer/rectangular/likelihood_runtime.py",
        "scripts/point_source_image/image_plane/likelihood_runtime.py",
        "scripts/point_source_image/image_plane/likelihood_runtime_solved.py",
        "scripts/point_source_source/source_plane/likelihood_runtime.py",
        "scripts/point_source_source/source_plane/likelihood_runtime_solved.py",
        # phase 10
        "scripts/interferometer/mge/likelihood_breakdown.py",
        "scripts/interferometer/delaunay/likelihood_breakdown.py",
        "scripts/interferometer/rectangular/likelihood_breakdown.py",
        "scripts/datacube/delaunay/likelihood_runtime.py",
        "scripts/imaging/mge_mass/likelihood_runtime_jax.py",
        "scripts/imaging/rectangular/likelihood_runtime_numba_mge_mass.py",
        # likelihood-lifecycle 2f (#475): the datacube breakdown runs the pixelized breakdown
        # harness on its lead channel; the multi_dataset runtime takes the cell median.
        "scripts/datacube/delaunay/likelihood_breakdown.py",
        "scripts/multi_dataset/delaunay/likelihood_runtime.py",
        # likelihood-lifecycle 2g (#476)
        "scripts/weak/isothermal/likelihood_runtime.py",
        # likelihood-lifecycle 2d (#473): the JAX runtime cells of the shared galaxy/group driver
        "scripts/group/delaunay/likelihood_runtime.py",
        "scripts/group/mge/likelihood_runtime.py",
        "scripts/group/rectangular/likelihood_runtime.py",
        "scripts/multi_galaxy/delaunay/likelihood_runtime.py",
        "scripts/multi_galaxy/mge/likelihood_runtime.py",
        "scripts/multi_galaxy/rectangular/likelihood_runtime.py",
        # autolens_profiling#540 / #544: the multi_galaxy_hard cells (same driver): mge N = 40,
        # delaunay N = 35, rectangular N = 37
        "scripts/multi_galaxy_hard/delaunay/likelihood_runtime.py",
        "scripts/multi_galaxy_hard/mge/likelihood_runtime.py",
        "scripts/multi_galaxy_hard/rectangular/likelihood_runtime.py",
        # likelihood-lifecycle 2e (#474): the cluster runtime cells (shared driver
        # likelihood_breakdown/cluster_standard.py)
        "scripts/cluster/image_plane/likelihood_runtime.py",
        "scripts/cluster/source_plane/likelihood_runtime.py",
    }
)


def headline_median_extra_wall_s(block_mean_s: float | None = None) -> float:
    """Upper bound on the wall seconds one headline median adds to one cell run.

    With a known block mean: (warm + timed) calls at that mean, 0 above the 2 s cut-off. Without
    one (a submit does not know its per-call time): the worst case over all block means, which
    is a call just under the cut-off taking the minimum 20 timed calls, (5 + 20) x 2 s = 50 s.
    Over the budget-limited range the timed calls cost at most ~30 s plus the 5 warm calls, so
    50 s bounds every case. Every caller passes an already compiled callable, so no compile lands
    in the warm calls.
    """
    if block_mean_s is not None:
        if not block_mean_s > 0 or block_mean_s > HEADLINE_MEDIAN_MAX_BLOCK_MEAN_S:
            return 0.0
        n = int(HEADLINE_MEDIAN_BUDGET_S // block_mean_s)
        n_timed = max(HEADLINE_MEDIAN_MIN_TIMED, min(HEADLINE_MEDIAN_MAX_TIMED, n))
        return (HEADLINE_MEDIAN_MIN_STEADY_WARM + n_timed) * block_mean_s
    return (
        HEADLINE_MEDIAN_MIN_STEADY_WARM + HEADLINE_MEDIAN_MIN_TIMED
    ) * HEADLINE_MEDIAN_MAX_BLOCK_MEAN_S


class UnmeasuredCellError(KeyError):
    """No measured step rate exists for the requested configuration.

    Raised instead of returning a nearby cell's rate. Falling back across cells
    is the bug — see this module's docstring.
    """


def step_rate_for(
    dataset: str,
    cell: str,
    instrument: str,
    device: str,
    precision: str,
    n_lanes: int,
    batch_size: int | None = None,
) -> float:
    """Seconds per step for exactly this configuration.

    There is **no** nearest-neighbour fallback: an unmeasured configuration
    raises `UnmeasuredCellError` rather than silently answering with a rate
    measured on a different cell, lane count or batching.
    """
    key = (dataset, cell, instrument, device, precision, n_lanes, batch_size)
    try:
        return STEP_RATE[key]
    except KeyError:
        raise UnmeasuredCellError(
            f"no measured step rate for {key!r}. Do not substitute another cell's rate — "
            f"run one short arm on this cell and add the row to wall/rates.py, or declare "
            f"`source: unmeasured` with `probe-first: yes` in the submit's WALL-BASIS block."
        ) from None


def wall_estimate(rate_s_per_step: float, n_steps: int, compile_s: float = 0.0) -> float:
    """Estimated wall seconds for `n_steps` at `rate_s_per_step`, plus compile."""
    return rate_s_per_step * n_steps + compile_s
