# Phase 7: realistic members, images lost in flagged solves, slots by scale, timings (FINAL, 2026-12-02)

Worker: Opus 5.5. Started 2026-11-30 20:19, stopped for the night at 21:46 (CHECKPOINT), resumed 2026-12-02 08:33 after a
reboot. Milestones: `results/cluster/image_plane/point_solver/_progress_phase7.md`. Raw results: `results/cluster/image_plane/point_solver/phase7/`. Brief: `results/cluster/image_plane/point_solver/_brief_phase7.md`.

## 0. Headline

- **Silent losses: none.** 0 in the validation of the frozen rule on 34 sets (4,380 problems; oracle or uncapped NumPy),
  0 in the Part A runs (4 configurations x 3 realistic sets), 0 in every planted-image run (26 runs over the two days, up to
  1,170 bright plants each).
- **Uncertified returned images:** every one returned on the validation sets (167) and on the planted problems of the
  rule + repair runs and the phase-5 realistic run (1,455) was checked by dense local Newton search with the exact NumPy
  model: **1 was not confirmed**,
  a repair image 8.0e-6" from a zero-core member centre (wild_pandora_p4/d003/point_3). It is a real image (residual
  3.7e-14", det A = -4.56); the check's finite-difference Jacobian gets the sign of det A wrong that close to the singular
  centre (section 3.4). Reported, not tuned.
- **Repair `rp4-4-6-20`** (frozen 2026-11-30): images lost in flagged solves on the faint plants beside zero-core members
  37 -> 3 (wild_pandora, used to choose it), 48 -> 4 (wild_pandora_p4), 2 -> 0 (realistic zero-core set); it changes no
  certified output and no flag on any set (0 changed problems of 4,380), adds 0 spurious images and 0 duplicates; on the
  natural (non-planted) sources of every validation set it returns no image at all.
- **Slot rule R7** (128 slots for galaxies and clusters with at most 45 elliptical dPIEs, 512 above; frozen on tuning sets,
  the one provisional step confirmed on the zero-core tuning half): flags identical to the 512-slot second freeze on 31 of
  32 comparable sets. **It fails on one validation set:** ell_members_p6b, 3 extra flags (search overflow of heavy
  few-member models sent to 128 slots), 0 lost. And on planted wild_galaxy one image is lost in a flagged solve that
  overflowed 128 slots (the 512-slot first freeze lost none there).
- **Timings** (load 1.6-12, machine 1.6-2x slower than on 2026-11-30; ratios only): the rule is 2.1-4.4x cheaper than the
  512-slot second freeze on 128-class models and 1.1-1.6x dearer than phase 5; the repair adds 0-45 %; against the library
  at production scale 8.7x slower on a galaxy, 1.6x on Pandora, at parity on the SMACS-like model; the library does not
  compile the realistic A2744 model in 600 s. "Re-solve if flagged" is free as a real branch when nothing is flagged and
  costs 3.2x the primary under `vmap` (both solves run).
- **Environment:** the reboot wiped the snapshots; recreated (`archive/2026/12/point_solver_robust/make_snapshots.sh`) and proven identical before any
  new result (291 problems re-run: 0 image, flag or count differences).
- **Current libraries** (PyAutoGalaxy 5e532c7a, autolens_profiling 16dde88a, no snapshot): the frozen rule gives 0 image, flag
  and count differences on galaxy, galaxy_subhalo, pandora; library deflections agree to 1.3e-12" at most (section 7).

Code (all in `scripts/cluster/image_plane/point_solver/`): new on 2026-12-02 `make_snapshots.sh`, `check_env7.py`, `env_current.sh`,
`deflection_versions.py`, `run_phase7_A2.sh`, `run_phase7_C2.sh`, `run_phase7_C3.sh`, `run_phase7_B4.sh`, `run_phase7_AB5.sh`,
`run_phase7_B6.sh`, `run_phase7_B7.sh`, `run_phase7_D.sh`, `run_phase7_D2.sh`, `_diagnostics_2026-12-02/`; changed
`env7.sh` (uses `$PSR_SNAP`), `run_phase7.py` (val7 checks every uncertified image and takes `--sub`; planted checks every
uncertified image, counts duplicates, takes `--no-check`), `time_phase7.py` (flagged-model branch, fewer re-solve calls,
library-worker fix, `--skip-certified`), `phase7_tables.py` (base spurious / duplicates, `flagcmp`). Solver, bounds and
harness files untouched on 2026-12-02. Earlier phase-7 code: `cases_phase7.py`, `exp_repairB.py`, `phase7_rule.py`, the
`slot_rule` and `repair_polar` options of `solver_certified_jax.py`.

## 1. Environment after the reboot (2026-12-02)

Phases 6 and 7 ran against read-only `git archive` snapshots of PyAutoGalaxy bf4d9552 and autolens_profiling 72939f36 in a
session scratchpad the reboot wiped. `archive/2026/12/point_solver_robust/make_snapshots.sh` recreates them with `git -C <repo> archive <commit> | tar -x`
into `$PSR_SNAP` (default: the old scratchpad path); `archive/2026/12/point_solver_robust/env7.sh` now uses `$PSR_SNAP` and refuses to run without them.
Shared checkouts were not touched (PyAutoGalaxy is at 5e532c7a; PyAutoArray 8d0e5bf1, PyAutoLens 8e0c7049d, both unchanged
since phase 6; PyAutoFit moved to edc49e8ca on 2026-12-01).

Identity proof before any new result (`archive/2026/12/point_solver_robust/check_env7.py`, `results/cluster/image_plane/point_solver/phase7/env_identity_2026-12-02.json`): four stored
phase-7 runs re-run per problem, images compared bit for bit:

| set | configuration | problems | image / flag / count differences |
|---|---|---|---|
| galaxy | rule + repair | 60 | 0 / 0 / 0 |
| pandora | rule + repair | 21 | 0 / 0 / 0 |
| simple (needs the profiling snapshot's `simple_model`) | rule + repair | 82 | 0 / 0 / 0 |
| real_a2744_ell | phase 5 | 128 | 0 / 0 / 0 |

## 2. Realistic sets (Part A)

`real_a2744_ell` (64 models x 2 sources, member core 0.15 kpc = 0.033"), `real_a2744_ell_zc` (zero-core members) and
`real_members_sweep` (16 draws x N = 20 / 50 / 100 / 188 brightest members, same halo, BCG and scaling draws for every N,
core 0.15 kpc): the 188 real A2744 members (Bergamini et al. 2023) at their real positions and luminosities relative to the
BCG; fixed random shapes q U(0.5, 1); the workspace potfile scaling sigma_i = sigma* L^0.25, r_cut,i = r_cut* L^0.5 with
sigma* U(100, 300) km/s, r_cut* U(5, 100) kpc; two elliptical haloes and two BCGs on the workspace Lenstool priors
(`scripts/cluster/image_plane/point_solver/cases_phase7.py`). Tuning / validation split fixed before any result: even model = tuning, odd = validation.

### 2.1 How the members differ from the phase-6 sets (b0 at z_s 3, arcsec)

| set | members per model | member b0 median | p90 | max | summed b0 per model, median / max | core median |
|---|---|---|---|---|---|---|
| real_a2744_ell | 188 | 0.18 | 0.74 | 2.7 | 52 / 127 | 0.032" |
| real_a2744_ell_zc | 188 | 0.17 | 0.70 | 2.6 | 48 / 119 | 0 |
| real_members_sweep | 20-188 | 0.26 | 0.90 | 2.3 | 27 / 107 | 0.032" |
| ell_wild_smacs (phase 6) | 42 | 0.68 | 3.6 | 7.8 | 33 / 144 | 0.028" |
| ell_members_p6 (phase 6) | 20-100 | 0.62 | 3.1 | 7.9 | 45 / 330 | 0.016" |
| ell_members_p6b (phase 6) | 20-99 | 0.48 | 2.5 | 7.1 | 43 / 212 | 0.012" |

One by one the real members are 3-4 times lighter than the phase-6 synthetic members (whose sigma* was drawn up to 500
km/s for every member) and the heaviest is 3 times lighter, but there are 2-9 times as many, so the summed strength is the
same. What decides the slot need is the heaviest few members (through sigma*), not the count.

### 2.2 Four configurations (NumPy on every flagged, every acted-on and 60 random problems; 128 problems per set)

Wall times are under load 5-20 from other sessions and are not quotable; see Part D.

| set | config | flagged (rate) | search / Newton / cut overflow / unresolved | peak kept (median / p90 / max) | lost vs NumPy (silent) | fallback |
|---|---|---|---|---|---|---|
| real_a2744_ell | phase 5 (128) | 14 (10.9 %) | 11 / 0 / 0 / 3 | 20 / 103 / 221 | 0 (0) of 229 | 14 -> 2 |
| real_a2744_ell | 128 + rules | 9 (7.0 %) | 6 / 0 / 0 / 3 | 17 / 80 / 168 | 0 (0) of 290 | 9 -> 2 |
| real_a2744_ell | 256 + rules | 3 (2.3 %) | 0 / 0 / 0 / 3 | 17 / 80 / 168 | 0 (0) of 285 | 3 -> 2 |
| real_a2744_ell | second freeze (512) | 3 (2.3 %) | 0 / 0 / 0 / 3 | 17 / 80 / 168 | 0 (0) of 285 | 3 -> 2 |
| real_a2744_ell_zc | phase 5 (128) | 15 (11.7 %) | 2 / 0 / 13 / 5 | 16 / 62 / 184 | 0 (0) of 224 | 15 -> 13 |
| real_a2744_ell_zc | 128 + rules | 6 (4.7 %) | 2 / 0 / 0 / 5 | 16 / 62 / 184 | 0 (0) of 225 | 6 -> 2 |
| real_a2744_ell_zc | 256 + rules | 5 (3.9 %) | 0 / 0 / 0 / 5 | 16 / 62 / 184 | 0 (0) of 225 | 5 -> 2 |
| real_a2744_ell_zc | second freeze (512) | 5 (3.9 %) | 0 / 0 / 0 / 5 | 16 / 62 / 184 | 0 (0) of 225 | 5 -> 2 |
| real_members_sweep | phase 5 (128) | 1 (0.8 %) | 1 / 0 / 0 / 0 | - / - / 145 | 0 (0) of 167 | 1 -> 0 |
| real_members_sweep | 128 + rules | 0 | 0 / 0 / 0 / 0 | - / - / 109 | 0 (0) of 248 | - |
| real_members_sweep | 256 + rules | 0 | 0 / 0 / 0 / 0 | - / - / 109 | 0 (0) of 248 | - |
| real_members_sweep | second freeze (512) | 0 | 0 / 0 / 0 / 0 | - / - / 109 | 0 (0) of 248 | - |

The zero-core catalogue overflows the phase-5 member-test slots (cut 64), not the search; the phase-6 rules (cut slots 512)
remove that. Both realistic catalogues need 256 search slots, never 512.

Member-count sweep (peak kept median / p90 / max; 32 problems per N):

| N members | phase 5 (128) | 128 + rules (= 256, 512 + rules) | flagged phase 5 / with rules |
|---|---|---|---|
| 20 | 10 / 30 / 52 | 6 / 27 / 46 | 0 / 0 |
| 50 | 12 / 49 / 88 | 10 / 38 / 60 | 0 / 0 |
| 100 | 12 / 56 / 113 | 11 / 40 / 81 | 0 / 0 |
| 188 | 16 / 64 / 145 | 14 / 46 / 109 | 1 / 0 |

Peak kept grows slowly with N (max 46 -> 109 with the rules); these 16 draws happen to be lighter than the real_a2744_ell
draws (none overflows 128 slots with the rules).

### 2.3 Planted images on the realistic sets (up to 8 plants per problem: uniform, near a centre, near the critical curve, inside and beside a cored member, beside a zero-core member; faint where possible)

| set | config | bright plants in field (|mu| 0.1-0.3) | lost | SILENT | bright plants in flagged solves | uncertified returned (dense-search check) |
|---|---|---|---|---|---|---|
| real_a2744_ell | phase 5 | 442 (45) | 0 | **0** | 62 | 77 (77 real) |
| real_a2744_ell | 128 + rules | 442 (45) | 0 | **0** | 59 | 77 (not checked) |
| real_a2744_ell | 256 + rules | 442 (45) | 0 | **0** | 48 | 77 (not checked) |
| real_a2744_ell | second freeze = rule (512 class) | 442 (45) | 0 | **0** | 48 | 77 (not checked) |
| real_a2744_ell | rule + repair | 442 (45) | 0 | **0** | 48 | 77 (77 real), 0 duplicates |
| real_a2744_ell_zc | phase 5 | 618 (143) | 2 | **0** | 170 | 128 (not checked) |
| real_a2744_ell_zc | 128 + rules | 618 (143) | 2 | **0** | 120 | 128 (not checked) |
| real_a2744_ell_zc | 256 + rules | 618 (143) | 2 | **0** | 113 | 128 (not checked) |
| real_a2744_ell_zc | second freeze = rule (512 class) | 618 (143) | 2 | **0** | 113 | 128 (not checked) |
| real_a2744_ell_zc | rule + repair | 618 (143) | **0** | **0** | 113 | 130 (130 real; 2 repair), 0 duplicates |

Plants on real_a2744_ell: 120 near critical, 72 near a centre, 122 inside or beside a cored member core. On the zc set: 68
faint plants beside zero-core members; the 2 lost (1 Newton not converged, 1 converged elsewhere and left the cell) are both
of that kind, both in flagged solves, and both recovered by the repair. On the realistic sets the rule's 512 class is
exactly the second freeze (K 512, Newton 64, cut 512 / 1024, faint 512), so that run is the rule's base run.

## 3. Images lost in flagged solves (Part B)

### 3.1 Causes (from 2026-11-30, reproduced exactly)

The brief's hypothesis was wrong: converged uncertified Newton points ARE already returned (the finish returns `valid & conv
& near`, with no ball test). The 85 phase-6 losses (37 wild_pandora + 48 wild_pandora_p4, all faint plants with |mu| 0.13-0.24
beside zero-core members, all in flagged solves): Newton from the cell centroid converged to another root 19 + 11, converged
elsewhere and left the cell 8 + 13, did not converge in 12 steps 10 + 24. Zero cases of: cell not kept, not a Newton slot,
cut-excluded, de-duplicated, magnitude cut, uncertified-not-returned. Each lost image shares its final 0.008" cell with a
brighter image 2e-5 to 0.1" away beside a zero-core centre: one Newton start per cell finds one root. More Cartesian starts
recovered at most 22 of 37; Newton in (log rho, phi) about the zero-core centre 31-36.

### 3.2 The repair

`repair_polar` (token `rpU-R-P-N`, frozen `rp4-4-6-20`, `solver_certified_jax._repair_polar`): in up to 4 uncertified,
non-faint final cells within 2 sides of a zero-core centre, Newton in (log rho, phi) about that centre from 4 x 6 starts, 20
steps; converged points that are new are appended as UNCERTIFIED images. Flags and every original output are untouched by
construction: checked on every validation set (0 changed problems of 4,380) and every planted run (identical flagged-solve
counts with and without).

### 3.3 Its effect, per set

Planted (faint plants beside zero-core members are where it acts):

| planted set | solver | lost: base -> repair | SILENT | flagged solves (base = repair) | returned: base -> repair (repair images) | duplicates base / repair | uncertified checked (not confirmed) |
|---|---|---|---|---|---|---|---|
| wild_pandora (used to choose) | first freeze (512) | 37 -> 3 | **0** | 292 | 3007 -> 3046 (39) | - | - |
| wild_pandora (used to choose) | rule (128) | 37 -> 3 | **0** | 292 | 3007 -> 3046 (39) | 0 / 0 | 333 (0) |
| wild_pandora_p4 | first freeze (512) | 48 -> 4 | **0** | 327 | 2890 -> 2937 (47) | - | - |
| wild_pandora_p4 | rule (128) | 48 -> 4 | **0** | 327 | 2890 -> 2937 (47) | 0 / 0 | 374 (**1**, section 3.4) |
| real_a2744_ell_zc | rule (512 class) | 2 -> 0 | **0** | 113 | 2033 -> 2035 (2) | 0 / 0 | 130 (0) |
| real_a2744_ell | rule (512 class) | 0 -> 0 | **0** | 48 | 1398 -> 1398 (0) | - / 0 | 77 (0) |
| wild_galaxy | rule (128) | 1 -> 1 | **0** | 301 | 2740 -> 2740 (0) | 0 / 0 | 464 (0) |

The rule at 128 slots gives exactly the first freeze's (512 slots) results on both Pandora-like wild sets. Remaining losses
after the repair: wild_pandora 2 Newton not converged + 1 converged elsewhere; wild_pandora_p4 3 + 1; all in flagged
solves. wild_galaxy: the 1 loss is new (the first freeze lost none): a near-critical plant (|mu| 9,000) in
`wild_galaxy/ring573/src1`, whose solve overflowed 128 search slots and returned no image at all, flagged (search overflow);
the repair does not act on it. Repair images that do not match a plant (5 on wild_pandora, 3 on wild_pandora_p4) are other
real images of the faint plant's source (all checked real).

Validation sets (natural sources): the repair returned **no image** on any of the 34 sets (repair images 0 everywhere), so
images lost in flagged solves, spurious images and duplicates are the same with and without it (all 0; table in section 5).
The cases it repairs need a faint image within ~0.1" of a brighter one beside a zero-core centre, which random sources rarely
produce.

### 3.4 The one uncertified image the dense search did not confirm

Planted wild_pandora_p4 with rule + repair, problem `wild_pandora_p4/d003/point_3` (zero_beside plant), repair image x =
(-46.029592493, -15.503997162), 8.0e-6" from a zero-core `dPIEMassSph` centre. With the exact NumPy map |beta(x) - beta| =
3.7e-14", det A = -4.56 (|mu| 0.22) with an FD step of 1e-8. The check (`run_phase7.is_real_image`: 26 starts, 40 FD-Newton
steps, FD step 1e-7) fails because at 8e-6" from the singular centre its FD Jacobian has det +4.60 (wrong sign): Newton walks
away from x (step size doubling from 1e-12). With beta = beta(x) exactly, or FD step 1e-9, x is confirmed at every box size
(`archive/2026/12/point_solver_robust/_diagnostics_2026-12-02/not_real_check.py`, `not_real_iter.py`). Reading: a real image; the checker is unreliable
within ~1e-5" of a zero-core centre. Not counted as spurious; listed here because the brief says to report every one.

## 4. Slots by scale (Part C)

### 4.1 The rule and its reasons

Slot counts are constructor settings chosen from the model's static structure (`solver_certified_jax.slot_rule_p7`, token
`slR7`; fallback `slR7B` = every slot count doubled with s_stop / 4, 512 -> 1024 search slots):

| class | search slots | Newton | cut / radial cut | faint |
|---|---|---|---|---|
| galaxy scale (start scale < 1") | 128 | 32 | 128 / 256 | 128 |
| cluster, at most 45 elliptical dPIEs (haloes + members) | 128 | 32 | 128 / 256 | 128 |
| cluster, more than 45 elliptical dPIEs | 512 | 64 | 512 / 1024 | 512 |

Other settings as the second freeze (s_stop 0.01", ck sr4 mf0.1 p5 pc kc fc co). Criterion, fixed before choosing: per class
the smallest of 128 / 256 / 512 with no search overflow on any tuning problem (five original tuning sets, ell_cluster_tune,
ell_wild_smacs, ell_members_p6, the tuning halves of real_a2744_ell and real_a2744_ell_zc). Tuning peaks: galaxy max 26;
clusters with E <= 45: max 85 (ell_members_p6 E 41-45; Pandora 64); E > 45: ell_wild_smacs 321, ell_members_p6 451,
real_a2744_ell 168 (`results/cluster/image_plane/point_solver/phase7/rule_tuning_needs.json`).

Why by elliptical-dPIE count and not member count: the member count cannot separate the realistic catalogue (188 members,
needs 256) from the heavy synthetic priors (47-105 members, need 512); spherical members (Pandora's 191) are cleared cheaply
by the member-centre test and need 128. The quantity that decides is the members' strength (sigma*), a parameter, not a
static shape.

**The one provisional step** (512 class Newton and cut slots, open on 2026-11-30 until the zero-core tuning half was seen) was
confirmed on 2026-12-02 on that half ONLY, before any validation run of the class: Newton cells needed max 24 (slots 64),
cut candidates max 185 (slots 512), peak kept max 184 (search 512). Unchanged. The zc validation half was not looked at.

### 4.2 What the rule costs and where it fails

- On the realistic sets the 512 class is twice what they need (256 suffice on both catalogues; their peak is 168-184).
- **ell_members_p6b (validation): 18 flagged (14.1 %) against 15 for the second freeze.** The 3 extra are search overflows of
  models with at most 45 elliptical dPIEs, put in the 128 class: m00 (25 heavy members, member b0 median 1.85") peak 187,
  m50 163, m53 345 (second freeze 184 / 158 / 335, unflagged at 512 slots). 0 lost, 0 silent; fallback 18 -> 3. The E <= 45
  threshold was set on ell_members_p6 whose E <= 45 models peaked at 85; the p6b draws show it is not a safe proxy for heavy
  few-member models. Not tuned.
- wild_galaxy planted: 1 image lost in a flagged solve that overflowed the 128 galaxy-scale slots (section 3.3).

## 5. Validation of the frozen rule with the repair (Part C), every set

Rule + repair, with the rule without the repair run alongside (base). Truth: the independent oracle where it exists, else
the uncapped NumPy solver on every flagged problem, every problem a rule acted on and 60 random (phase-5 / 6 NumPy runs
reused; numbers of compared problems in brackets). "lost in flagged solves" = images lost (vs truth) in flagged problems.
Every returned uncertified image was checked by dense local Newton search with the exact model ("checked").

**Subsampled** (other sessions held the laptop at load 10-46; whole models, seed 7070; stated in the set name):
wild_galaxy 300 of 1,200, wild_galaxy_p4 300 of 600, wild_cluster 200 of 400, wild_pandora 350 of 700. Every other set whole.
Wall s is wall time for the repaired run under the stated load: not a timing.

| set | problems | slots | in-field images (truth) | lost in field | SILENT | spurious: base -> repair | dup: base -> repair | overflow search / Newton / cut | unresolved | flagged (rate) | lost in flagged solves: base -> repair | peak kept (median / p90) | fallback: flagged -> still flagged, lost | uncertified returned; checked, not real | wall s (load) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| galaxy (tuning) | 60 | 128 | 118 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 18 (6 / 11) | - | 0 | 7 (4.8) |
| galaxy_subhalo (tuning) | 60 | 128 | 172 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 14 | 14 (23.3 %) | 0 -> 0 | 26 (12 / 19) | 14 -> 8, 0 | 11; 11, 0 | 90 (4.7) |
| simple (tuning) | 82 | 128 | 240 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 35 (12 / 15) | - | 0 | 63 (7.5) |
| viz_cluster (tuning) | 22 | 128 | 77 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 25 (17 / 25) | - | 0 | 19 (8.3) |
| pandora (tuning) | 21 | 128 | 90 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 3 | 3 (14.3 %) | 0 -> 0 | 64 (29 / 58) | 3 -> 2, 0 | 2; 2, 0 | 17 (8.2) |
| field_edge | 40 | 128 | 132 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 20 (8 / 15) | - | 0 | 15 (8.7) |
| galaxy_fresh | 150 | 128 | 310 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 17 (6 / 13) | - | 0 | 37 (11.3) |
| galaxy_subhalo_fresh | 150 | 128 | 451 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 24 | 24 (16.0 %) | 0 -> 0 | 27 (12 / 19) | 24 -> 8, 0 | 15; 15, 0 | 1187 (21.1) |
| high_mag_pandora | 8 | 128 | 54 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 1 | 1 (12.5 %) | 0 -> 0 | 80 (42 / 71) | 1 -> 0, 0 | 1; 1, 0 | 66 (60.1) |
| high_mag_viz | 30 | 128 | 81 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 47 (16 / 27) | - | 0 | 22 (19.6) |
| member_size | 120 | 128 | 651 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 23 | 23 (19.2 %) | 0 -> 0 | 38 (19 / 27) | 23 -> 9, 0 | 20; 20, 0 | 73 (73.9) |
| member_sweep | 147 | 128 | 833 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 16 | 16 (10.9 %) | 0 -> 0 | 30 (18 / 21) | 16 -> 2, 0 | 0 | 136 (40.4) |
| open_fold_cluster | 216 | 128 | 672 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 8 | 8 (3.7 %) | 0 -> 0 | 79 (9 / 18) | 8 -> 8, 0 | 16; 16, 0 | 34 (45.8) |
| open_fold_galaxy | 216 | 128 | 520 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 18 | 18 (8.3 %) | 0 -> 0 | 41 (11 / 27) | 18 -> 8, 0 | 28; 28, 0 | 27 (17.3) |
| simple_fresh | 40 | 128 | 122 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 40 (12 / 19) | - | 0 | 47 (13.3) |
| smooth_control | 60 | 128 | 130 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 16 (2 / 11) | - | 0 | 14 (9.8) |
| two_plane | 30 | - | 0 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 30 (100 %, refused: multi-plane) | 0 -> 0 | - | - | 0 | 0 (8.7) |
| viz_cluster_fresh | 20 | 128 | 70 (oracle) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 27 (16 / 26) | - | 0 | 25 (11.1) |
| ell_cluster_tune (tuning) | 40 | 128 | 68 (oracle; NumPy 40) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 1 | 1 (2.5 %) | 0 -> 0 | 25 (3 / 18) | 1 -> 0, 0 | 2; 2, 0 | 298 (15.9) |
| ell_cluster_unseen | 64 | 128 | 112 (oracle; NumPy 64) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 33 (6 / 17) | - | 0 | 267 (11.3) |
| ell_open_fold | 216 | 128 | 552 (oracle; NumPy 216) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 2 / 0 | 14 | 14 (6.5 %) | 0 -> 0 | 86 (10 / 18) | 14 -> 8, 0 | 20; 20, 0 | 25 (18.1) |
| wild_galaxy_sub300 | 300 | 128 | 260 (NumPy 121) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 5 | 5 (1.7 %) | 0 -> 0 | 63 (7 / 19) | 5 -> 0, 0 | 1; 1, 0 | 164 (9.5) |
| wild_cluster_sub200 | 200 | 128 | 480 (NumPy 156) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 34 (12 / 19) | - | 0 | 187 (9.7) |
| wild_pandora_sub350 | 350 | 128 | 434 (NumPy 160) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 18 | 18 (5.1 %) | 0 -> 0 | 92 (11 / 34) | 18 -> 6, 0 | 7; 7, 0 | 192 (16.6) |
| wild_galaxy_p4_sub300 | 300 | 128 | 357 (NumPy 161) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 7 | 7 (2.3 %) | 0 -> 0 | 64 (6 / 16) | 7 -> 1, 0 | 4; 4, 0 | 184 (10.8) |
| wild_cluster_p4 | 200 | 128 | 535 (NumPy 173) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 32 (12 / 21) | - | 0 | 219 (15.9) |
| wild_pandora_p4 | 350 | 128 | 457 (NumPy 202) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 15 | 15 (4.3 %) | 0 -> 0 | 72 (11 / 27) | 15 -> 7, 0 | 4; 4, 0 | 153 (14.6) |
| ell_wild_smacs (tuning) | 120 | 512 | 127 (oracle; NumPy 120) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 3 | 3 (2.5 %) | 0 -> 0 | 321 (33 / 141) | 3 -> 0, 0 | 4; 4, 0 | 90 (15.4) |
| ell_wild_smacs_p6 | 128 | 512 | 327 (NumPy 96) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 3 | 3 (2.3 %) | 0 -> 0 | 294 (26 / 109) | 3 -> 0, 0 | 4; 4, 0 | 109 (21.2) |
| ell_members_p6 (tuning) | 128 | 128 / 512 | 514 (NumPy 96) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 6 | 6 (4.7 %) | 0 -> 0 | 451 (28 / 235) | 6 -> 3, 0 | 6; 6, 0 | 775 (10.4) |
| **ell_members_p6b** | 128 | 128 / 512 | 391 (NumPy 92) | 0 | **0** | 0 -> 0 | 0 -> 0 | **6** / 0 / 0 | 13 | **18 (14.1 %)** | 0 -> 0 | 1168 (24 / 181) | 18 -> 3, 0 | 9; 9, 0 | 921 (9.1) |
| real_a2744_ell (all) | 128 | 512 | 285 (NumPy 95) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 3 | 3 (2.3 %) | 0 -> 0 | 168 (17 / 80) | 3 -> 2, 0 | 6; 6, 0 | 141 (13.0) |
| real_a2744_ell, tuning half | 64 | 512 | (NumPy, above) | 0 | **0** | | | 0 / 0 / 0 | 2 | 2 (3.1 %) | 0 -> 0 | 168 (17 / 95) | | | |
| real_a2744_ell, validation half | 64 | 512 | (NumPy, above) | 0 | **0** | | | 0 / 0 / 0 | 1 | 1 (1.6 %) | 0 -> 0 | 161 (16 / 70) | | | |
| real_a2744_ell_zc (all) | 128 | 512 | 225 (NumPy 70) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 5 | 5 (3.9 %) | 0 -> 0 | 184 (16 / 62) | 5 -> 2, 0 | 7; 7, 0 | 249 (12.2) |
| real_a2744_ell_zc, tuning half | 64 | 512 | (NumPy, above) | 0 | **0** | | | 0 / 0 / 0 | 1 | 1 (1.6 %) | 0 -> 0 | 184 (16 / 58) | | | |
| real_a2744_ell_zc, validation half | 64 | 512 | (NumPy, above) | 0 | **0** | | | 0 / 0 / 0 | 4 | 4 (6.2 %) | 0 -> 0 | 118 (16 / 66) | | | |
| real_members_sweep | 128 | 128 / 512 | 248 (NumPy 92) | 0 | **0** | 0 -> 0 | 0 -> 0 | 0 / 0 / 0 | 0 | 0 (0.0 %) | 0 -> 0 | 109 (10 / 39) | - | 0 | 246 (11.1) |
| **total** | **4,380** | | 10,095 | **0** | **0** | 0 | 0 | 6 / 2 / 0 | 200 | 235 (incl. 30 refused) | 0 -> 0 | | 205 -> 77, 0 lost | 167 checked, 0 not real | |

Outputs changed by the repair: 0 problems on every set. Overflow by kind over all sets: search 6 (all ell_members_p6b), Newton
2 (ell_open_fold), cut 0.

Flags against the 512-slot second freeze on the same problems (`phase7_tables.py flagcmp`): identical on 31 sets (galaxy,
galaxy_subhalo, pandora, every phase-6 validation set incl. the four subsamples, ell_members_p6, ell_wild_smacs_p6 and the
three realistic sets); ell_members_p6b 18 vs 15 (3 rule only, 0 freeze only); ell_cluster_tune and ell_wild_smacs have no
stored second-freeze run.

## 6. Timings (Part D)

`scripts/cluster/image_plane/point_solver/time_phase7.py` (the untested 2026-11-30 script; smoke-tested first, then two fixes: a real branch on a model the
primary FLAGS was added, and the library worker recursed into itself (every library row failed) and was fixed and re-run
alone, `run_phase7_D2.sh`). Laptop CPU, fp64, warm; median of 20 calls after 5 warm-ups (re-solve items: median of 7 after
2). Before each item the 1-minute load was polled until < 2, with a shared 30-minute budget; **other sessions kept the load
up, the budget ran out part way, and items ran at load 1.6-11.9** (recorded per item in
`results/cluster/image_plane/point_solver/phase7/timing_phase7.json` and `timing_phase7_lib.log`). Even the low-load items are 1.6-2 times slower than the
same configurations on 2026-11-30 (galaxy second freeze 58.6 / 28.1 ms against 30.5 / 17.7; library production 1.7 / 0.9
against 1.07 / 0.34), so read **ratios within a row, not absolute values**. Block 12:59-14:36 (certified, re-solve), library
rows 14:40-14:58.

Per source, ms, one source / all of the model's sources:

| case (sources) | rule + repair | rule | phase 5 (128) | second freeze (512) | library, production | library, fine | rule slots | load |
|---|---|---|---|---|---|---|---|---|
| galaxy (60) | 18.6 / 7.8 | 18.6 / 6.6 | 11.1 / 4.7 | 58.6 / 28.1 | 1.7 / 0.9 | 4.5 / 1.8 | 128 | 1.7-4.5 |
| viz_cluster, 13 profiles (2) | 22.7 / 19.3 | 18.4 / 13.3 | 14.5 / 10.6 | 51.2 / 34.5 | 9.0 / 7.1 | 72.5 / 49.2 | 128 | 1.7-3.8 |
| Pandora, 191 dPIEs (7) | 168 / 71.3 | 138 / 54.6 | 117 / 49.2 | 465 / 241 | 52.6 / 45.3 | 606 / 121 | 128 | 1.6-11.9 |
| elliptical cluster, ell_cluster_unseen m00 (2) | 61.1 / 45.3 | 74.0 / 45.3 | 40.1 / 28.8 | 170 / 95.2 | 13.3 / 9.3 | 92.4 / 52.9 | 128 | 1.8-9.9 |
| SMACS-like, 47 elliptical dPIEs (2) | 119 / 101 | 120 / 104 | 62.1 / 34.0 | 207 / 169 | 174 / 87.8 | 459 / 247 | 512 | 1.9-8.8 |
| realistic A2744, 192 elliptical dPIEs, real_a2744_ell m00 (2) | 745 / 515 | 675 / 582 | 230 / 154 | 679 / 651 | compile abandoned after 904 s | compile abandoned after 903 s | 512 | 3.7-9.4 |

Compile (first call, one source), s: rule + repair / rule / phase 5 / second freeze / library production / fine: galaxy
6.6 / 5.1 / 5.4 / 9.9 / 4.6 / 5.5; viz_cluster 14.9 / 10.2 / 7.6 / 13.9 / 10.7 / 13.2; Pandora 17.7 / 13.9 / 10.2 / 18.3 /
87.6 / 78.7; elliptical cluster 37.6 / 35.7 / 22.5 / 25.4 / 12.2 / 14.5; SMACS-like 7.4 / 7.1 / 5.3 / 14.5 / 56.4 / 54.5;
A2744 12.9 / 13.2 / 7.2 / 13.1 / library > 600 (abandoned).

Reading:
- The rule against the second freeze: 2.1-4.4 times cheaper on every 128-class case, all sources (galaxy 4.3x, viz_cluster
  2.6x, Pandora 4.4x, elliptical cluster 2.1x); on the 512 class it IS the second freeze's search (SMACS-like 1.6x cheaper only because Newton / cut slots
  differ in the token; A2744 the same within the load noise).
- The rule against phase 5 (128 slots, no rules): 1.1-1.6 times dearer at 128 slots (the cheap phase-6 rules), 3-3.8 times
  dearer on the 512-class cases. On the realistic A2744 model 256 slots would do (section 2), so the rule costs about twice
  what that model needs.
- The repair's cost on its own (rule + repair against rule, all sources): galaxy +18 %, viz_cluster +45 %, Pandora +31 %,
  elliptical cluster 0 %, SMACS-like and A2744 within noise (-3 %, -11 %). It is paid on every solve, also where it never
  fires (static shapes).
- Against the library triangle solver at production scale: 8.7x slower on the galaxy, 2.7x on viz_cluster, 1.6x on Pandora,
  4.9x on the elliptical cluster; at parity on the SMACS-like model (101 vs 88 ms all sources, 119 vs 174 one source)
  and the library does not compile the 192-member A2744 model within 600 s at either scale. At the fine scale the library is
  slower than the rule on every cluster case.

Automatic "re-solve if flagged" on A2744 (primary = rule + repair, fallback = R7B: 1,024 search slots, s_stop / 4), ms per
call (2 sources), load 1.8-7.2:

| item | median ms | per source | compile s | flagged |
|---|---|---|---|---|
| primary alone, one model (m00, not flagged) | 1,180 | 590 | 12 | no |
| fallback alone, same model | 2,641 | 1,320 | 13 | no |
| primary + `lax.cond` re-solve (real branch), same model | 1,129 | 565 | 24 | no |
| primary alone, a FLAGGED model (m12) | 1,185 | 592 | 10 | yes |
| primary + `lax.cond` re-solve (real branch), m12 (branch taken) | 4,008 | 2,004 | 19 | yes |
| primary, `jax.vmap` over 8 models (none flagged) | 9,306 | 582 | 22 | no |
| primary + `lax.cond` re-solve under `jax.vmap` over 8 models | 29,885 | 1,868 | 49 | no |

As a real branch the re-solve costs nothing when no source is flagged (1,129 vs 1,180 ms, noise) and primary + fallback
when it is (4,008 ms = 1,185 + about 2,640 + overhead). Under `vmap` the conditional becomes a select and both solves run
for every model: 3.2 times the primary alone, though none of the 8 models was flagged. So a vmapped fit should not carry the
re-solve inside the vmapped function; re-solve the flagged ones outside it.

## 7. The libraries the port will use have moved (current-library check)

Against the CURRENT shared checkouts (no snapshot on the path; `archive/2026/12/point_solver_robust/env_current.sh`): PyAutoGalaxy 5e532c7a (snapshot
bf4d9552; 28 commits between, mostly "profiles declare once" and test refactors), autolens_profiling 16dde88a (snapshot
72939f36), PyAutoLens 8e0c7049d and PyAutoArray 8d0e5bf1 (same as the snapshot runs).

Frozen rule + repair on the tuning sets that can still be built (`results/cluster/image_plane/point_solver/phase7/libcheck_current_rule.json`):

| set | problems | image / flag / count differences from the snapshot runs |
|---|---|---|
| galaxy | 60 | 0 / 0 / 0 |
| galaxy_subhalo | 60 | 0 / 0 / 0 |
| pandora | 21 | 0 / 0 / 0 |

`simple` and `viz_cluster` cannot be built from current autolens_profiling (`_datasets.simple_model` and `simple_cluster`
removed). Expected: the JAX solver uses its own deflection kernels, and the library enters only through model construction.

Library deflections, bf4d9552 vs 5e532c7a (`scripts/cluster/image_plane/point_solver/deflection_versions.py`, `results/cluster/image_plane/point_solver/phase7/libcheck/deflection_diff.json`):
up to 3 instances per family from galaxy, galaxy_subhalo, pandora, ell_cluster_tune, ell_wild_smacs, real_a2744_ell; 10,000
points per instance (5,000 uniform over the field, 5,000 at log-uniform radii 1e-4 .. 30" round the profile centre):

| family | instances | points | largest |delta alpha| (") | largest relative | non-finite (old / new) |
|---|---|---|---|---|---|
| dPIEMass (elliptical) | 3 | 30,000 | 1.3e-12 | 2.1e-10 | 0 / 0 |
| dPIEMassB0 (elliptical) | 3 | 30,000 | 6.3e-13 | 4.9e-11 | 0 / 0 |
| dPIEMassSph | 3 | 30,000 | 0 | 0 | 0 / 0 |
| dPIEMassB0Sph | 3 | 30,000 | 0 | 0 | 0 / 0 |
| Isothermal | 3 | 30,000 | 0 | 0 | 0 / 0 |
| IsothermalSph | 3 | 30,000 | 0 | 0 | 0 / 0 |
| NFWMCRLudlowSph | 1 (Pandora's; simple's two not buildable now) | 10,000 | 0 | 0 | 0 / 0 |
| ExternalShear | 3 | 30,000 | 0 | 0 | 0 / 0 |

Only the elliptical dPIE moved, by rounding (1e-12"). The sample did not hit the elliptical dPIE's known NaN points.

The shared PyAutoGalaxy checkout moved again during the day (5e532c7a -> c7238891 at 11:18; 4 commits: a test-signature
repr and a linear light-profile regularization default). Both checks were repeated against c7238891: the same result (0 / 0 / 0
on the three sets; deflections identical to the 5e532c7a figures; `libcheck_current_rule_c7238891.json`,
`libcheck/deflection_diff_c7238891.json`).

## 8. Surprises and what I think the brief got wrong

- The brief's Part B hypothesis (converged uncertified points withheld) was wrong; and "member count" in Part C cannot be
  the rule's key (the realistic catalogue has the most members and needs fewer slots than the 47-105-member synthetic sets).
- Part A asks for "time per source" from the validation runs; on a shared laptop those wall times are not timings. Only
  the Part D block is quoted.
- The brief asks for the repair's effect "on all sets": on natural sources it never fires, so that comparison is empty;
  its effect lives only in the planted checks.

- The losses in flagged solves are a one-start-per-cell problem, not a certification problem.
- The repair never fires on natural sources of any validation set: its whole effect is on deliberately faint plants.
- The 128-slot rule matches the 512-slot first freeze plant for plant on both Pandora-like wild sets.
- The realistic catalogue is not light in sum (summed b0 like the heavy synthetic sets) but needs only 256 slots, because
  no single member is heavy.
- The dense-search checker itself breaks within ~1e-5" of a zero-core centre (FD Jacobian sign).
- Laptop contention: other sessions held the load at 10-46 for most of the day; validation wall times are 3-7 times phase 6's.

## 9. Not done / caveats

- Timings were not taken on a quiet machine (other sessions; load up to 12 during the block); the library could not be
  timed on the realistic A2744 model (compile abandoned at both scales).

- Four wild sets validated on subsamples (stated above); every other set whole.
- Duplicates in planted runs were counted only from 2026-12-02 12:00 (first-freeze planted runs have none recorded).
- The Part A planted runs other than phase 5 and rule + repair did not run the dense-search check (their images are a
  subset of the checked runs' images where configurations agree; not proven for 128 / 256 + rules).
- Elliptical NFW (the human's added requirement): not part of this worker's scope (another worker is on it).
- `wiki/project/state.md` not edited (by instruction).
