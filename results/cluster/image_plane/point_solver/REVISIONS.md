# Library revisions behind each result

Which PyAutoGalaxy commit (the library whose deflections the solver and the oracle evaluate) each result in this
folder ran at, taken from the project's checked record (`wiki/project/state.md` in the research folder) and from the
provenance lines of each summary. PyAutoLens 8e0c7049d and PyAutoArray 8d0e5bf1 throughout the phase 6 to ral1 runs
(phase 7 summary, "Current libraries"); autolens_profiling (`_oracle.py`, `_datasets.py`) at 72939f36 from phase 6 on
(a `git archive` snapshot; the harness here imports the frozen copy `_datasets_72939f36.py` and the repo's
`_oracle.py`, which is byte-identical to the 72939f36 one).

| Result | Files | PyAutoGalaxy | Notes |
|---|---|---|---|
| Oracle truth of the 18 phase 1-4 sets, baseline (library triangle solver), seed heuristics, certified NumPy, JAX phases 1-2 | `truth/<set>.json`, `baseline_table.txt`, `baseline_summary.json`, `seed_family_summary.md`, `certified_summary.md`, `certified_tables.md`, `validation_summary.md`, `certified_jax/phase2_tables.*` | 5a2968f7 | every result computed before 2026-11-29 10:19 (the shared checkout then moved: 36a3760a at 10:19, 458c332c at 11:21, bf4d9552 at 14:46). Truth images move by at most 3e-11" under bf4d9552, so the truth files stand (`certified_jax_summary.md`, phase 3) |
| Wild-set frozen sources (phase 2 draws) | `truth/sources/wild/wild_{galaxy,cluster,pandora}__sources.json` | 5a2968f7 | the `_p4` (fresh) files: bf4d9552 (each file records its commit) |
| JAX phases 3 and 4 | `certified_jax_summary.md` (phases 3-4), `certified_jax/phase3_tables.*`, `phase4_tables.*`, `timing_phase4*.json` | bf4d9552 | phase 3 froze source positions to the truth files after the library moved during 2026-11-29 |
| Phase 5: review fixes, elliptical dPIE | `elliptical_summary.md`, `phase5/`, `elliptical/`, `truth/sources/elliptical/`, `review_fixes_*.json`, `elliptical_*.json` | bf4d9552 | checked and logged per run block |
| Phase 6: Lenstool-scale models | `phase6_summary.md`, `phase6/`, `truth/sources/phase6/` | bf4d9552 | snapshot from 16:53 on 2026-11-30, when the shared checkout moved to c56da9ae; a few runs between 16:53 and 17:00 ran on c56da9ae (listed in the summary); the three `truth/sources/phase6/` files record c56da9ae. `phase6/timing_phase6.json` records the shared checkout e4f70a84 with the bf4d9552 snapshot first on the path |
| Phase 7: realistic members, repair, slot rule, timings | `phase7_summary.md`, `phase7/`, `truth/sources/phase7/` | bf4d9552 (snapshot) | the current-library check ran on 5e532c7a and c7238891 (0 differences; `phase7/env_identity_2026-12-02.json`, `phase7/libcheck*`) |
| Elliptical NFW kernel, bounds, coverage inventory | `elliptical_nfw_summary.md`, `elliptical_nfw/`, `coverage_inventory.md` | 5e532c7a | the project's own kernels; the library at 5e532c7a only as a comparison |
| Phase 8: elliptical NFW in the JAX solver | `phase8_summary.md`, `phase8/`, `truth/sources/phase8/` | bf4d9552 (snapshot, `env7.sh`) | shared checkout 5e532c7a untouched. The library defect report of 2026-12-02 reproduced on 14c0f8ea; no phase 8 result ran at 14c0f8ea |
| Review 2 | `review2_summary.md`, `review2/` | bf4d9552 (snapshot, `env7.sh`) | |
| ral1, the final run (lattice oracle on the library tracer, frozen setting on 40 sets, planted, compile cache, A100 timing) | `ral1/`, `truth/libtruth_67fcc7fc/` | 67fcc7fc | RAL jobs 419804, 419932 (CPU arrays), 419806 (A100); a `git archive` snapshot of 67fcc7fc first on the path |
| Library vs project kernels | `ral1/kernel_vs_library.json` | 67fcc7fc | laptop |
| External-code comparison (local half) | `external/` | 67fcc7fc | `run_scores.sh` sources `env_ral1_local.sh` (the ral1 snapshot); the one-node RAL timing, job 419805, was pending at the move |

The brief for this move listed 14c0f8ea for phases 5 to 8; the record does not support that: those phases ran on
bf4d9552 (phases 5 to 8 and review 2) and 5e532c7a (the elliptical NFW kernel work), as above.

The Witness of the move (autolens_profiling#542) re-ran the frozen setting on the five tuning sets at PyAutoGalaxy
67fcc7fc from this folder: see the ledger.
