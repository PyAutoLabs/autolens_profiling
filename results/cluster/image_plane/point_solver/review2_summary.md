# Review 2 (2026-12-02): adversarial review of the elliptical NFW wiring, `_repair_polar`, `slot_rule_p7`, NFW adapters

Reviewer: Claude Opus 5.5 (independent; did not write this code). Scripts: `scripts/cluster/image_plane/point_solver/review2/`; outputs:
`results/cluster/image_plane/point_solver/review2/`; progress: `results/cluster/image_plane/point_solver/_progress_review2.md`. All runs: `source scripts/env7.sh`, `JAX_ENABLE_X64=1`,
`nice -n 10`, at most 2 processes.

My references, written from the formulas and not from the project's mpmath code (`scripts/cluster/image_plane/point_solver/review2/r2_ref.py`): Keeton
(2001) 1-D integrals for alpha (`keeton_alpha`); the HK24 closed form in complex mpmath at 45-90 digits
(`closed_alpha`); D alpha and D^2 alpha by high-order central differences at 60-90 digits (`jac_fd`, `hess_fd`). The
closed form agrees with my Keeton integrals to 1e-32 or better at 9 points, including 1e-7 from a focus, q = 0.2 and
r = 1e3 (`r2_check_ref.py`). The library `al.mp.NFW` agrees with my Keeton integrals to 1e-15 at 6 generic points.

## 1. Silent losses

**None produced.**

I ran 6 adversarial galaxy-scale models (7" field, scale 0.4", frozen setting
`K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20`) with 38 sources. Each was checked against my own dense root
search (`r2_e2e.py`), which runs Newton from a grid with 0.05" or 0.08" spacing plus log-polar rings of starts
(1e-9 to 2") round every profile centre and every NFW focus. Most sources were planted, beta = theta - alpha(theta), at
chosen theta: on a focus, 1e-6 to 1e-3" from an NFW centre, and in the band where finding F1 lives.

| model (`r2_e2e_cases.py`) | sources | unflagged | missing in unflagged | missing in flagged | extra / dup |
|---|---|---|---|---|---|
| `q02_vertex`: q = 0.2 exactly, NFW centre exactly on a lattice vertex, shear | 7 | 4 | 0 | 0 | 0 / 0 |
| `sis_on_nfw`: SIS exactly on the NFW centre (on a vertex), zero-core dPIE member, shear | 7 | 4 | 0 | 0 | 0 / 0 |
| `two_nfw`: two elliptical NFWs (q 0.2 and 0.999999) and a cored elliptical dPIE on one centre | 6 | 4 | 0 | 0 | 0 / 0 |
| `q_near1`: q = 0.99998814 (the F1 band), image planted at xi = 0.994 | 5 | 4 | 0 | 0 | 0 / 0 |
| `tiny_rs`: r_s 0.05", kappa_s 6, q 0.25; second NFW centred outside the field box; SIS | 7 | 3 | 0 | 0 | 0 / 0 |
| `low_ks`: kappa_s 0.06, r_s 40", q 0.3, plus SIS | 6 | 2 | 0 | 1 (s1, below) | 0 / 0 |

`low_ks` s1 is **not** a silent loss: the solve is flagged (7 unresolved cells). The lost image is the planted one at
1e-5" from the NFW centre, with |mu| = 2.37 by the exact Jacobian. This matches the authors' own note of bright images
within 1e-4" of an NFW centre that are lost in flagged solves. The caveat on all of these runs is the oracle's spacing:
two images closer together than the start spacing, and away from every centre and focus, could be missed by both the
oracle and the solver.

## 2. Bound or certificate violations

### F1. The kernel-noise allowance is exceeded, by up to 1.20 times, in the compiled solver

- **What the code assumes.** `NfweBounds.noise` (`nfw_elliptical_bounds.py:250-252`) uses this allowance:
  |alpha_kernel - alpha_exact| <= NOISE_FACTOR eps CA(q) kappa_s r_s, with NOISE_FACTOR = 64 and CA = a_up(q, 0).
  It enters every triangle's eps in `eps_parts` (`solver_certified_jax.py:893`), and so the cut test's rest and
  `core_cut_exclude`. The authors' basis is in `elliptical_nfw_summary.md` lines 120-121 and 142: "largest kernel error
  is 0.44 of the allowance", measured on 1,054 points.
- **The measurement was eager, not compiled.** It evaluated `NE.nfw_frame` op by op with xp=np and xp=jnp
  (`test_nfw_elliptical.py:79-80`). The solver runs the kernel inside `jax.jit`, where XLA fuses and rewrites the
  arithmetic. At the same input the compiled error is up to 3 times the eager error.
- **Counterexamples** (`scripts/cluster/image_plane/point_solver/review2/r2_repro_kernel_noise2.py`, output in
  `results/cluster/image_plane/point_solver/review2/repro_kernel_noise2.log`; kappa_s = r_s = 1, c = 0, phi = 0):

  | q | (x', y') | xi | eager error / allowance | `jit(vmap(nfw_defl_j))` error / allowance |
  |---|---|---|---|---|
  | 0.9994727110227634 | (0.9927492324498864, 0.06643024089507708) | 0.994972 | 0.409 | **1.201** (2.159e-14 vs 1.797e-14) |
  | 0.9999881393087033 | (-0.35204419549545285, -0.929538245554703) | 0.993980 | 0.529 | **1.108** (1.992e-14 vs 1.797e-14) |

  The exact values are the closed form at 60 digits, which agrees with my Keeton integrals at 40 digits to 1e-41. The
  second point gives 0.649 under `jit(nfw_defl_j)` with a batch of 1 or 64 points, and 1.108 under `jit(nfw_frame)` or
  `jit(vmap(...))` (`results/cluster/image_plane/point_solver/review2/repro_kernel_noise.log`). So the error depends on how the call is compiled, and
  nothing in the code bounds it.
- **Where it happens.** The stable branch just inside the switch, 0.97 < xi < 0.995, with 1 - q <~ 1e-3. Random
  sampling there puts about 1 point in 4,000 above the allowance (`results/cluster/image_plane/point_solver/review2/switch_err.log`,
  `switch_err_defl.log`). Everywhere else I sampled stays below 1: foci, xi near 1, the series edges, tiny and huge t,
  near the axes. The largest elsewhere is 0.96 (`kernel_err_defl.log`, 2,500 points per region, compiled path).
- **Also unmeasured.** The output rotation `sn*ax + cs*ay` adds a few eps |alpha| when phi != 0. The authors'
  measurement and mine both used phi = 0.
- **How far out.** 20 % of the allowance, which is about 4e-15 kappa_s r_s in absolute terms.
- **Silent loss?** Not plausible, and I did not produce one. A wrong discard needs the C2/C1/C0 interpolation bound to
  be tight to about 1e-15 relative, at the same time as an unlucky rounding. The `delta_fp` term, at least
  4 eps (n + 4)(2 half + ...), is in practice far larger than the excess. But that slack is not part of the proof, so
  as written the noise term is not a bound.
- **The ball test is not affected.** Its point noise is NOISE_CAP per profile. `structure_of` refuses when
  128 eps kappa_s r_s > NOISE_CAP, and the worst compiled error I saw (about 97 eps kappa_s r_s) is below that.

No other bound or certificate violation found. The details are in section 4 and in the list of attacks below.

## 3. Returned-but-wrong paths

None produced. In all 38 sources: 0 extra images, 0 duplicates, and every returned uncertified image matched an oracle
root. One lower-ranked risk, not reproduced:

- **R1. A Newton point at an NFW centre is not screened.** The `at_c` screen in `_finish`
  (`solver_certified_jax.py:2139-2151`) lists only SIS, SIE and zero-core dPIE centres. If beta is exactly the centre's
  source position, Newton can land within about 1e-17 r_s of an NFW centre. There, and within R_TINY, the custom JVP
  returns the Jacobian at a finite tiny radius (`nfw_elliptical_jac.py:138-146`, docstring lines 23-26), so the
  reported mu is finite. For kappa_s <~ 3e-3 it could exceed 0.1, while the exact |mu| at the centre is 0. The solve
  would be flagged, since the ball test is infinite there, and the image would be marked uncertified. The authors'
  statement "every returned uncertified image is a real image" does not cover the |mu| classification of such a point.
- **`_repair_polar`** (lines 2218-2292) cannot change a flag or a certified output:
  - Flags and counts are computed before it runs, and its outputs are appended with `image_certified` = False.
  - Its candidates must satisfy `~ball_ok & ~faint`, so in an unflagged solve the only candidates are cells outside the
    field box (`unres` counts only box-meeting cells, line 2157). Anything those find is screened by `imgE`'s box test
    (line 2286) and by de-duplication at 1e-6 against all finish roots.
  - I found no path to a duplicate or to a point that is not a root of the implemented map with |F| < 1e-8.

## 4. Unproven assumptions (could neither break nor prove)

1. **The kernel error bound.** It is measured, not proved, and as F1 shows it depends on the compiler. A different
   JAX/XLA version or flag set changes it, and nothing re-checks it at run time.
2. **The tables are sampled maxima times safety factors.** My attempts to break them:
   - 80 random q values (uniform, intervals, edges, 1 - q down to 1e-12) with about 600,000 points
     (`r2_table_sweep.py`; `results/cluster/image_plane/point_solver/review2/sweep1.log`).
   - An adversarial local search with the table cell held fixed: 4,000 starts per quantity, 40 steps
     (`r2_table_opt.py`; `table_opt.log`).
   - mpmath derivatives at t = 1e-14 to 1e-3 (`r2_small_t.py`; `small_t.log`) and next to the foci at 1e-7 to 1e-2 r_s
     (`r2_focus_M.py`; `focus_M.log`).

   No violation. The largest true/table ratios are:

   | quantity | largest true/table | where |
   |---|---|---|
   | M | 0.937 | q 0.98, t 3e-8 |
   | L | **0.985** | q = 0.2, t 5e-14 |
   | a_up | 0.982 | q near 1, t about 1.3 |
   | a_dn | 0.982 | q near 1, t about 1.3 |

   The margin for L at the inner edge with q = 0.2 is 1.5 %, almost all of it TABLE_SAFETY = 1.01. The FD M values the
   tables use within 1e-3 of a focus agree with my mpmath M to 1e-5.
3. **Below T_LO.** The claim that |alpha_u| increases along rays below T_LO (`nfw_elliptical_bounds.py:23-24`) was not
   checked by me below 1e-14 r_s. The kernel error there is 1e-14 of the allowance.
4. **Beyond T_HI = 1e6.** The last node is used on the assumption that the tables decrease there. Not checked by me.
5. **The ball test treats A = J(x)^-1 as the exact inverse.** The Krawczyk/Kantorovich condition in `_finish`
   (lines 2105-2117) has no ||I - A J_exact(x)|| term. My check (`r2_jac_err.py`; `jac_err0.log`) compared the solver's
   Jacobian (jacfwd through `nfw_frame_j`, jit + vmap) with 60-digit references at 1,200 points: foci down to 1e-10,
   xi = 1, 2 and 0.995, the g-series edges, 1e-12 to 0.1 r_s, the axes, and the far field. The largest relative error
   is 1.8e-15, so the missing term is negligible, but it is not in the proof. The faint tests' "B0 exact to 1e-8"
   (lines 1365, 1513) holds by the same measurement.
6. **The NOISE_CAP refusal is not traced.** It lives only in Python-side `structure_of` (line 326), unlike q, kappa_s,
   r_s and finiteness, which are traced in `domain_ok`. Parameters fed straight into a compiled solve, bypassing
   `model_from_lensmap`, are not checked against the cap. `run_solver` always goes through `model_from_lensmap`, so
   this does not apply to the current drivers.

## 5. Gaps in the authors' tests that matter

- **Kernel noise** was measured eagerly on 1,054 points, not on the compiled path, and not densely in the
  0.97 < xi < 0.995, 1 - q < 1e-3 band (F1).
- **The NumPy "truth" is not independent of the bounds.** It is the NumPy certified solver on the same
  `nfw_tables.npz`, the same kernel and the same noise model. A table or kernel defect would be common to truth and
  solver. Only the lattice oracle is independent of the tables, and it ran on nfwe_galaxy, nfwe_pure and 16 cluster or
  open-fold problems. Its magnifications were replaced by the project's own Jacobian.
- **Planted-image tests plant with the project's kernel.** That is fine for testing the search, but it does not test
  the kernel.
- None of these gaps produced a loss in my runs. The tables passed my independent checks (section 4, item 2).

## 6. What I did not review

- **`nfw_elliptical_centre.py`** and the centre experiments in `results/cluster/image_plane/point_solver/elliptical_nfw/centre*.json`: not reviewed.
- **The NumPy reference path** (`make_piece_bound`, `NfwePieceBound`, `lens_bounds_x`): not reviewed beyond reading it.
  Its noise assumes fields within ±62" (`+ 200.0`, line 352). I did not test that.
- **`stable_tracer_x` / `nfw_stable_from`**: not tested.
- **The multi-plane path**: not applicable (it is refused).
- **Backend A**: checked only that a model with an elliptical NFW is refused.
- **The "pair_c0" and pie-pair logic, SIE cut-test internals, `faint_core_cells`, `core_cut_exclude`**: reviewed only
  for how they include the nfwe terms. Everything else in them is pre-phase-8 code and was not re-reviewed.
- **`slot_rule_p7`**: read only. Every overflow path I traced (search `select_top`, Newton `novf`, cut slots with
  `cut_overflow_flags` False, faint slots, repair slots U) either flags or keeps untested cells, so I found no unflagged
  loss from too few slots. I did not run a model that forces overflow under the rule.
- **Adapters** (`NFW_SPH_ADAPTERS`): checked by reading the library classes in the snapshot. NFWMCRDuffySph,
  NFWVirialMassConcSph and NFWMCRScatterLudlowSph all compute kappa_s and scale_radius in `__init__` (redshifts,
  cosmology Planck15 or the mcr_util default, scatter) and pass them to `NFWSph.__init__`. None overrides the
  deflection, so reading `kappa_s` and `scale_radius` (`params_from_profiles`, line 377) is exact whatever the
  arguments. I did not run `test_nfw_adapters.py` or my own numeric check.
- **Refusal** (`r2_refusal.py`; `results/cluster/image_plane/point_solver/review2/refusal.log`). Refused as intended:
  - q = 0.199, q = 0.2 (1 - 1e-11), and NFWMCRLudlow with q 0.18 (traced);
  - one bad NFW among two (q 0.15);
  - kappa_s < 0 (traced);
  - kappa_s = 0 and a NaN centre (Python side);
  - kappa_s r_s = 1e5 (point-noise cap).

  Not tested: NaN or inf r_s, NaN angle (the authors list these), vmap over several models in one compiled call.
  |ell_comps| >= 1 cannot be built: the library raises.
- **Timings, the phase-7 parts other than `_repair_polar` and `slot_rule_p7`, and the earlier review's findings**: not
  reviewed.
- **Validation sets**: not re-run (brief).
