# Certified solver (branch and bound with provable exclusion): results

2026-11-28. Code: `scripts/cluster/image_plane/point_solver/prototype/bounds.py`, `test_bounds.py`, `solver_certified.py`, `run_certified.py`,
`report_certified.py`. Full tables: `certified_tables.md`. Per-problem detail: `certified/*.json`,
`scores/*__CERT_*.json`. Property tests: `bounds_property_tests.json` / `.log`.

## Headline

- **No oracle root lost.** That holds for all 5 cases, every start scale (clusters 2.0, 1.0 and 0.5";
  galaxy 0.4 and 0.2"), the lattice offset (0.37, 0.61) x scale and every ablation. The counts are
  697 oracle roots with |mu| > 0.1 over 245 problems, all of them inside the kept set at every level,
  and all certified at the end.
- **No unresolved cells** remain in the final runs. Every final cell is certified-unique or
  certified-empty.
- **No certified root contradicts the oracle.** There is one root that the oracle did not accept:
  pandora/point_6 at (-25.2354, 3.1544), mu = -0.1019. The oracle found it only in its h/2 pass, so it
  marked the root `accepted = False` and the problem `stable = False`. The Certified solver proves this
  root exists (Krawczyk ball). The oracle's acceptance rule is at fault here, not the root.
- **Cost.** Evaluations are dominated by the step-0 lattice. That lattice is the same as the library
  solver's at the same scale. The extra cost of the certificate is the kept triangles, a few hundred
  evaluations per level. The Certified solver runs at a coarse start (2" for clusters, 0.4" for the
  galaxy cases) and is still lossless. It then costs 0.26 to 0.63 x the A0 triangle baseline at the
  coarse comparison scale (1" for clusters, 0.2" for galaxies; A0 loses 0.4 to 25 % of roots there),
  0.002 to 0.035 x A0 at the fine scale (0.1" or 0.05"), and 0.0007 to 0.005 x the oracle's lattice points.

## Where the guarantee holds and where it does not

It holds, as a proof, under all of these conditions:
1. **One massive lens plane.** Checked at run time: the solver refuses with `multi_plane` otherwise.
   Massless source planes are fine. The distance ratio is measured per source plane
   (`ratio_inconsistent` refuses).
2. **fp64.** Round-off and the library deflections' own implementation noise are bounded and added
   (`ProfileBound.noise`). Points where a dPIE or NFW library value is too noisy (next to a centre,
   and NFW's zero guard below 1e-6 rs) are re-traced with the stable closed form. The root set
   certified is that of the exact analytic model.
3. **Inside the step-0 lattice.** The guarantee is relative to the field box. Oracle roots outside the
   lattice would be reported as `outside_lattice`; there were none in these sets.
4. **Profile families with a bound.** The ANALYTIC families are SIS and external shear. Pointwise
   analytic, with a numerically ENVELOPED radial sup (a 1-D table per profile, safety factor
   about 1.012): dPIE, cored or zero-core (dPIEMassB0Sph, dPIEMassSph), and NFW (NFWSph,
   NFWMCRLudlowSph). Analytic in radius, with a numerically ENVELOPED angular sup (safety 1.02): the
   isothermal ellipsoid (Isothermal). Any other class is refused (`no_bound`). Elliptical dPIE,
   power law, Gaussian and MGE have no bound yet.
5. **Not a uniform static cap.** Peak kept triangles per level were 124 on Pandora, 45 on
   galaxy + subhalo, 37 on viz and 34 on simple. A cap of 20 would have truncated 11 to 52 of the 60
   galaxy-scale problems, 11 of 22 viz problems and all 21 Pandora problems. A cap of 100 would have
   truncated 2 Pandora problems. A cap of 500 truncated none. No uniform bound exists (review section
   6: near-ring and cusp sources). The output carries `overflow_at_cap` for 20, 100 and 500.

It does not hold: for multi-plane mass, in fp32 or the JAX `mp` path (round-off exceeds the final
tolerance), for profiles without a derived bound, or outside the field. The tabulated envelopes
(dPIE, NFW radial; SIE angular) are a sup over a dense 1-D table with a safety factor. They are not a
closed-form proof, but they are per-profile, with no interpolation across parameters. This is the
remaining gap between "proof" and "prototype". Closing it needs closed-form monotonicity of M(r) per
family.

## Property tests (`test_bounds.py`, 600 triangles per random profile, about 200 per case profile)

| family | profiles | triangles | violations (full / C2 only / C2+C0) | tightness bound/true: median (min) | violations without the monotone envelope |
|---|---|---|---|---|---|
| IsothermalSph | 6 | 3600 | 0 / 0 / 0 | 1.77 (1.01) | 0 |
| dPIEMassB0Sph zero-core | 6 | 3600 | 0 / 0 / 0 | 1.77 (1.02) | 0 |
| dPIEMassB0Sph cored | 6 | 3600 | 0 / 0 / 0 | 5.9 (1.02) | **180** |
| dPIEMassSph (Lenstool) | 6 | 3600 | 0 / 0 / 0 | 1.79 (1.02) | **43** (cored draws) |
| NFWSph | 6 | 3600 | 0 / 0 / 0 | 9.5 (1.02) | 0 |
| Isothermal (SIE, q 0.2 to 0.999) | 7 | 4200 | 0 / 0 / 0 | 1.93 (1.07) | 0 |
| ExternalShear | 2 | 1200 | 0 | (error 0) | 0 |
| the 5 cases' own profiles | 37 | 7400 | 0 / 0 / 0 | 1.7 to 5.6 (1.01) | **105** (simple's cored dPIEs) |

Point checks of M, L and A against finite differences: 0 violations once the library's measured
noise is allowed for. The closed-form a', a'' match mpmath to 2.5e-12 (dPIE) and 5e-16 (NFW). The
NFW noise model is not exceeded at 15 radii. The minimum tightness of about 1.01 means the bounds are
nearly sharp in the worst case.

## Per case (main runs, mode full; detail in certified_tables.md)

| case | start | problems | roots found / oracle | lost | peak kept max / median | median kept per level (from L3) | evals/problem: step0 + later + finish | wall s/problem |
|---|---|---|---|---|---|---|---|---|
| galaxy | 0.4 | 60 | 118/118 | 0 | 34 / 19 | 10 | 663 + 641 + 43 = 1348 | 0.07 |
| galaxy | 0.2 | 60 | 118/118 | 0 | 33 / 15 | 10 | 2475 + 556 + 43 = 3074 | 0.06 |
| galaxy_subhalo | 0.4 | 60 | 172/172 | 0 | 45 / 26 | 19 to 20 | 663 + 1043 + 218 = 1924 | 0.13 |
| galaxy_subhalo | 0.2 | 60 | 172/172 | 0 | 45 / 24 | 19 to 20 | 2475 + 933 + 218 = 3626 | 0.14 |
| simple | 2.0 | 82 | 240/240 | 0 | 34 / 12 | 3 | 4646 + 431 + 44 = 5120 | 0.30 |
| simple | 1.0 | 82 | 240/240 | 0 | 21 / 10 | 3 | 19095 + 365 + 44 = 19504 | 0.27 |
| simple | 0.5 | 82 | 240/240 | 0 | 18 / 8 | 3 | 75791 + 299 + 44 = 76134 | 0.46 |
| viz_cluster | 2.0 | 22 | 77/77 | 0 | 36 / 22 | 16 | 4646 + 1357 + 53 = 6056 | 0.41 |
| viz_cluster | 1.0 | 22 | 77/77 | 0 | 37 / 20 | 16 | 19095 + 1245 + 53 = 20393 | 0.45 |
| viz_cluster | 0.5 | 22 | 77/77 | 0 | 36 / 19 | 16 | 75792 + 1150 + 53 = 76994 | 0.75 |
| pandora | 2.0 | 21 | 90/90 | 0 | 119 / 61 | 33 to 40 | 6776 + 2772 + 147 = 9694 | 2.6 |
| pandora | 1.0 | 21 | 90/90 | 0 | 124 / 45 | 35 to 43 | 27235 + 2581 + 147 = 29962 | 3.9 |
| pandora | 0.5 | 21 | 90/90 | 0 | 124 / 45 | 37 to 44 | 109672 + 2349 + 147 = 112168 | 7.5 |

Kept counts settle at a plateau after about 3 levels: about 3 per image on simple, and 30 to 45 on
Pandora. On Pandora most kept cells are later proved empty: they are cells near member centres, and
near-miss cells beside critical curves. Per-level evaluations after level 0 are 25 to 280.

## Cost against the triangle baseline (A0 = library rule, nd1, D0) and the oracle

| case | Certified (coarsest lossless start) evals | A0 at coarse scale: evals, lost | A0 at fine scale: evals, lost | oracle lattice points (h, box) | oracle wall s |
|---|---|---|---|---|---|
| galaxy | 1348 (0.4") | 2968 (0.2"), 8/118 lost | 54218 (0.05"), 0 lost | 802402 (0.02, +-4") | 0.4 |
| galaxy_subhalo | 1924 (0.4") | 3051 (0.2"), 43/172 lost | 54347 (0.05"), 18/172 lost | 802402 (0.02, +-4") | 1.1 |
| simple | 5120 (2") | 19667 (1"), 1/240 lost | 2831868 (0.1"), 0 lost | 7207202 (0.1, +-60") | 10.0 |
| viz_cluster | 6056 (2") | 19937 (1"), 11/77 lost | 2832252 (0.1"), 1/77 lost | 7207202 (0.1, +-60") | 10.5 |
| pandora | 9694 (2") | 28455 (1"), 9/90 lost | 4349078 (0.1"), 1/90 lost | 1925722 (0.2, +-62") | 40.7 |

The oracle cost counts its coarse plus h/2 lattice points only, not its Newton or refinement
evaluations, so the ratio is a lower bound. Certified divided by oracle evaluations is 0.0017
(galaxy), 0.0007 (simple), 0.0008 (viz) and 0.005 (Pandora). In wall time the oracle takes 6 to 33
times as long. At equal start scale Certified costs about as much as A0, because both evaluate the
same step-0 lattice, and it does not lose roots. The A0 peak kept count is 5 to 13; Certified's is
18 to 124.

## Ablations (start 1" for clusters, 0.2" for galaxy cases; exclusion only)

| case | full: sum of kept over levels, peak | no osc term (C2 only) | no C1 (min(C2, C0)) | no monotone envelope (M at r = d) | oracle roots excluded in any mode |
|---|---|---|---|---|---|
| galaxy | 106, 33 | 106, 33 | 106, 33 | 106, 33 | 0 |
| galaxy_subhalo | 180, 45 | 190, 45 | 180, 45 | 179, 45 | 0 |
| simple | 52, 21 | **412, 52** | 52, 21 | 52, 21 | 0 |
| viz_cluster | 193, 37 | **607, 74** | 193, 37 | 193, 37 | 0 |
| pandora | 520, 124 | **6309, 639** | 520, 124 | 516, 124 | 0 |

- **The osc (C0) term is what makes clusters affordable.** Without it every triangle holding a member
  centre is kept for ever. On Pandora that means 12 times the kept triangles and a peak of 639. The C1
  term adds nothing measurable and could be dropped.
- **The monotone envelope barely changes the counts on these sets.** Dropping it excluded no oracle
  root here. It is nevertheless required: without it the bound fails on 1 to 5 % of random
  triangles next to cored dPIEs (property tests, and the review's 0.211" against 0.040" example).
  These test sets simply contain no image in such a triangle.
- **Lattice offset** (0.37, 0.61) x scale, with the field padded by one scale: every root is found
  in every case (118, 172, 240, 77, 90). Kept counts are within +-10 %. Evaluations rise by 10 to
  30 %, because of the padding.

## What the build changed relative to the brief's claim

1. **Bounds on the implemented deflection need a noise term.** The library's NFW zeroes alpha for
   r < 1e-6 rs, a 7e-4" jump for the cluster haloes. Its h(x) = ln(x/2) + f(x) cancels, with a
   relative error of 2e-6 at x = 1e-5. The library's dPIE gives 0/0 at its own centre and cancels next
   to it. The SIE's +1e-16 under the square root shifts alpha by up to 1e-16/r^2. Without these terms
   the bound is not valid for the implemented code.
2. **The B&B alone leaves cells round zero-core centres unresolved.** The C0 bound 2b never shrinks
   below 2b, and the library lattice puts the galaxy's SIE centre exactly on a vertex. The classifier
   needed a "cut test". It interpolates f_rest = beta + r_j alpha_p over the cell and requires
   beta_s + r_j alpha_p(phi) to be reachable; it is directional for SIS and SIE, and radial for
   zero-core dPIE. It also needed exact re-tracing of vertices on regular centres.
3. **Ball tests near singular centres need a finite-difference step below rho/10.** With the default
   1e-5" step the Jacobian error bound M h/2 exceeds 1 next to a centre. They also need up to 10
   extra local levels: demagnified central images 2e-3" from an SIE centre certify only at
   rho of about 1e-6".
4. Three bounds are combined: min(M R^2/2, L l, 2A), where the brief had min(M R^2/2, osc). L l is
   the C1 term, and the C0 term uses A over [d, D] rather than the global sup, so the NFW centre
   cell can also be discarded. C1 turned out to be redundant.

Nothing in the brief proved impossible on these sets. The impossible part is a guarantee with a
uniform static cap, already established by the review.
