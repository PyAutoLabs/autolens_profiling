# Certified point solver (point_solver_robust) ledger

**Status:** complete (research); the library port is `al.CertifiedPointSolver`, PyAutoLens#909 (open at the move).
**Verdict:** the certified solver returned every image inside the field or raised a flag on every set, in every phase
from 5 on, against an independent oracle, a NumPy reference and planted images; two adversarial reviews; the final
run `ral1` (PyAutoGalaxy 67fcc7fc) changed nothing. Recommended cluster default below.
**Next:** phase 2 of the evidence task, the PyAutoPulse Knowledge block (`tasks/cluster_pointsolver_speed.md`) citing
this evidence at a pinned commit; then the library port (#909). Open scope: multi-plane lensing, `PowerLaw`.

Campaign page: [cluster_pointsolver.md](cluster_pointsolver.md) (epic `cluster-pointsolver-speed`). Evidence:
[`results/cluster/image_plane/point_solver/`](../../../../results/cluster/image_plane/point_solver/README.md) (truth, summaries, tables,
reviews; library revisions in [REVISIONS.md](../../../../results/cluster/image_plane/point_solver/REVISIONS.md)). Harness and
prototypes: [`scripts/cluster/image_plane/point_solver/`](../../../../scripts/cluster/image_plane/point_solver/README.md).
Mind task `point-solver-evidence` (`active/point_solver_evidence_move_the_point_solver.md`); autolens_profiling#542.

## Why

The phase 1 sweep of this campaign and #439 found that no fixed starting scale of the triangle `PointSolver` finds
every image on cluster lenses. The research project `point_solver_robust` (the maintainer's workstation, 2026-11-28 to
2026-12-03) asked why, and built a solver that cannot lose an image silently: branch and bound over triangles with a
proven discard rule (deflection bounds per profile family), then a ball test that proves each final cell holds exactly
one image; anything unproven raises a flag.

## Phases

| Phase | Dates | What | Result | Write-up |
|---|---|---|---|---|
| Baseline | 2026-11-28 | library triangle solver against the lattice oracle, 18 sets | production scale loses 72 / 697 images (tuning sets) and 562 / 4,129 (unseen); fine scale 252 / 4,129 | `validation_summary.md`, `baseline_table.txt` |
| Seed heuristics | 2026-11-28 | lattice seeds + Newton (Fast v1), rings round centres (Adaptive v1) | both failed validation | `seed_family_summary.md` |
| Certified NumPy | 2026-11-28 | branch and bound with a proven discard rule | 0 lost on all sets | `certified_summary.md` |
| JAX phases 1-4 | 2026-11-28 to 11-30 | static-shape JAX solver; member-centre test; certified finish; proven-faint cells; frozen validation | 0 lost, 0 silent on 18 sets and wild draws; a phase 1 silent loss found and fixed in phase 2 | `certified_jax_summary.md` |
| Review 1 | 2026-11-30 | independent adversarial review of the phase 4 solver | two silent-loss defects (lattice does not cover the field box; no parameter-domain check under jit) | `review/review_jax_phase4.md` |
| Phase 5 | 2026-11-30 | review fixes; elliptical dPIE | both defects fixed; 0 lost, 0 silent | `elliptical_summary.md` |
| Phase 6 | 2026-11-30 | Lenstool-scale models | 0 silent; a flagged solve can lose a faint image | `phase6_summary.md` |
| Phase 7 | to 2026-12-02 | realistic members, polar repair, slot rule by scale | 34 sets, 4,380 problems: 0 lost, 0 silent | `phase7_summary.md` |
| Phase 8 | 2026-12-02 | elliptical NFW (stable kernel, bounds, custom Jacobian) | 0 lost, 0 silent; the NFW centre is the family's weak point (flags) | `elliptical_nfw_summary.md`, `phase8_summary.md` |
| Review 2 | 2026-12-02 | independent review of phases 7-8 | no silent loss; one allowance 1.2 x too small, fixed, re-validated unchanged | `review2_summary.md` |
| ral1 | 2026-12-03 | final run on RAL against PyAutoGalaxy 67fcc7fc (jobs 419804, 419932, 419806) | 40 sets, 6,514 problems: identical to phases 7-8; A100 3-6 ms per source on clusters | `ral1/SUMMARY.md` |
| External codes | 2026-12-03 | Lenstool, glafic2, lenstronomy against the same truth | each loses images on cluster sets at every setting tried (except glafic on dPIE-only sets) | `external/SUMMARY.md` |

Write-ups are under `results/cluster/image_plane/point_solver/`.

## Recommended cluster default (project record, 2026-12-02)

JAX certified solver, one lens plane, fp64, `K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20`: 2" starting
lattice, cells refined to 0.01", member-centre test, proven-faint cells below |mu| 0.1 dropped, slot rule R7 (128
slots; 512 above 45 elliptical dPIEs), polar repair on for clusters. A flagged solve is re-solved once with the
fallback (slots doubled, stop scale / 4) outside the vmapped likelihood. Refused models (q < 0.2, unsupported
profile, two planes) are failed likelihood evaluations. At galaxy scale the library triangle solver stays the
default (16 to 21 x cheaper on CPU).

## Caveats

- The bounds are sampled maxima with 1-2 % safety margins, not interval-arithmetic proofs; two independent attacks
  failed to break them.
- One lens plane only; multi-plane and line-of-sight mass are refused, not solved.
- The solvers here are research prototypes; numbers for the library implementation come from #909.

## Journal

### 2026-12-03 — evidence moved into this repo (#542)

Harness, prototypes, truth, frozen sources, datasets and the summaries copied from the research folder (which stays
as it was); per-problem outputs (about 170 MB) and the bound tables (37 MB, they ship with #909) not committed, with
how to regenerate them in the results README. The harness imports the repo's `_oracle.py` (byte-identical to the
72939f36 copy the project used) and a frozen copy of `_datasets.py` at 72939f36 (the live one has since replaced the
`simple` model).

Witness, from this checkout, PyAutoGalaxy 67fcc7fc, laptop CPU: `check_witness.py` loads all 40 sets (6,514 problems, 2,381 models, the ral1 count; largest rebuilt-vs-committed source difference 1.9e-7", tolerance 1e-6")
with every source position frozen to the committed files and `truth/` unchanged; the frozen setting on the five
tuning sets (`ral1_run.py val`) gives, against the oracle, 697 images in field (galaxy 118, galaxy_subhalo 172, simple 240, viz_cluster 77,
pandora 90): lost 0, silent 0, spurious 0, duplicates 0; flagged 0 / 14 / 0 / 0 / 3, as in ral1.
