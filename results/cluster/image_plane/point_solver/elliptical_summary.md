# Elliptical families for the certified solver, and the review fixes (phase 5)

2026-11-30. Worker: Opus 5.5. PyAutoGalaxy bf4d9552 in every run block (checked and logged per block in
`results/cluster/image_plane/point_solver/_progress_elliptical.md`). Laptop CPU, fp64, backend B. Code: `scripts/cluster/image_plane/point_solver/prototype/pie_elliptical.py`,
`scripts/cluster/image_plane/point_solver/prototype/bounds_elliptical.py`, `scripts/cluster/image_plane/point_solver/cases_elliptical.py`, `scripts/cluster/image_plane/point_solver/truth_elliptical.py`, `scripts/cluster/image_plane/point_solver/run_elliptical.py`,
`scripts/cluster/image_plane/point_solver/run_elliptical_sets.py`, `scripts/cluster/image_plane/point_solver/test_elliptical.py`, `scripts/cluster/image_plane/point_solver/test_review_fixes.py`, `scripts/cluster/image_plane/point_solver/run_phase5.py`,
`scripts/cluster/image_plane/point_solver/time_elliptical.py`; hooks in `scripts/cluster/image_plane/point_solver/prototype/solver_certified_jax.py`, `scripts/cluster/image_plane/point_solver/prototype/solver_certified.py`,
`scripts/cluster/image_plane/point_solver/run_certified_jax.py`. Results: `results/cluster/image_plane/point_solver/phase5/`, `results/cluster/image_plane/point_solver/elliptical/`, `results/cluster/image_plane/point_solver/elliptical_*.json`,
`results/cluster/image_plane/point_solver/review_fixes_*.json`, `results/cluster/image_plane/point_solver/elliptical_tables.npz`.

**Silent losses: none in any final run** (18 grid sets, 6 wild sets against NumPy and with planted images, 12,000 edge-band
plants, 4 elliptical sets against oracle and NumPy). Three defects of my own were found and fixed during the work (a
finding-9 guard that dropped converged roots in flagged problems, a harness cache that mixed tracers across sets, and a
missing input-rounding noise term); every number below is from runs after the last fix (see "Surprises").

## Review fixes (2026-11-30)

Configuration: `K128_s0.01_ck_kn32_cc64_sr4_cr256_mf0.1_p5` (= phase 4 with the fixes; `_p5` is a label). The old
behaviour is one constructor option, `CertifiedJax(phase5=False)` (config token `ol`), and NumPy `CertConfig(field_box=False)`.

### FIX 1: step-0 lattice covers the field box (finding 1)

- Both solvers build the library's step-0 container over the field grown by one start scale on every side
  (`solver_certified_jax.padded_field`; >= one triangle height). `assert_covers` checks at construction (JAX: every
  solver; NumPy: once per field) that the 4 corners, 4,001 points on each edge, the same edges moved in by 1e-9 x size and
  4,000 random interior points are each in a closed triangle; it raises otherwise. Step-0 triangles: 7" galaxy field
  735 -> 897 (x1.22), 12" 2,065 -> 2,331 (x1.13), 100" cluster 5,841 -> 6,283 (x1.08), 120" Pandora 8,449 -> 8,979 (x1.06).
- **Contract: the field box.** Images returned are those inside the box (`max |x - origin| <= size/2`): Newton roots
  outside it, which the padded lattice can now find, are dropped (they are outside the contract and not complete there).
  Unresolved cells that lie entirely outside the box no longer raise the flag; overflow is unchanged (global). NumPy:
  images filtered the same way. Scoring already treats truth roots outside the box as outside the contract.
- `phase5=False` reproduces phase 4 bit for bit on the five tuning sets (245 problems: images at tolerance 0, overflow,
  n_unresolved, n_faint, kept and cut counts per level; `results/cluster/image_plane/point_solver/elliptical/identity_phase4_oldlattice.json`).

### FIX 2: domain predicate and |K| (finding 2)

- |K| (and |b|, |b0|, |kappa_s|) wherever a bound uses an amplitude: `eps_parts`, `M_ball`, `_dpie_A_max`, the dPIE
  noise, the SIE C-constants, NFW, and the new PIE pieces (signed amplitude, bounds on |amp|). A dPIE with ra > rs is a
  positive-mass profile and is now bounded correctly, not refused.
- Traced predicate `domain_ok(params)` inside the jitted solve, OR-ed into a new per-source output `refused`
  (`run_certified_jax.run_solver` reads it; a refused solve counts as flagged): b > 0 (SIS, SIE), 0 < q <= 1, b0 > 0,
  ra >= 0, rs > 0, ra != rs, kappa_s > 0, NFW rs > 0, PIE core > 0, amp != 0, every value finite.
- Note: some library constructors already reject negative amplitudes (e.g. NFW `scale_radius`), but traced parameters
  bypass constructors, so the tests flip signs in the stacked parameters.

### a. Reviewer scripts and planted tests against the fixed solver (0 silent required)

| test | images (|mu| > 0.1, in box) | lost | SILENT | notes |
|---|---|---|---|---|
| old-lattice gap points (as `field_edge_gap.py`; gaps found with the old lattice), galaxy + cluster lens | 96 | 0 | **0** | same points with `phase5=False`: 96 lost, 96 silent |
| 1,000 planted per edge in the outer 1" band, 4 edges, galaxy / cluster / Pandora | 12,000 | 0 | **0** | 15 Pandora solves flagged |
| `planted_uniform.py` as written (wild_galaxy prior 300 x 32, wild_cluster_p4 10 models, wild_pandora_p4 4) | 9,597 + 320 + 128 | 0 | **0** | phase 4: 163 silent, all in the gap |
| `param_domain.py` extended (`test_review_fixes.py domain`) | see below | | **0** | |

Domain variants (host + shear + one member; brute-force Newton truth within 4" of the member, 24 sources each):
ra 0.6 > rs 0.3: 61 images, 0 lost, not refused (phase 4: 61 lost, 61 silent); control ra < rs: 62, 0 lost; ra == rs:
deflection NaN everywhere, every solve flagged and refused; negative b0 (cored and zero-core), negative SIS / SIE b,
negative NFW kappa_s or rs: refused in every solve (lost 0-35 images each, all flagged); elliptical dPIE with both pieces
sign-flipped (the ra > rs case): 46 images, 0 lost, not refused.

Bound property test across the real line (`test_review_fixes.py property`, 180 random single profiles, 54,000
triangles, amplitudes, ra, rs and NFW rs with random signs, ra and rs in random order): **0 violations in unrefused
models**; violations occur only in refused models (5,700 triangles of zero-core dPIEs with negative rs or b0).

### b. Re-validation of the existing families (nothing tuned)

**18 sets** (`results/cluster/image_plane/point_solver/phase5/grid_summary.json`): 1,472 problems (30 two-plane refused, 0 domain-refused), **4,723 in-field
images; lost in field 0, silent 0, spurious 0, duplicates 0; overflow 0 (search 0, Newton 0, cut 0)**; unresolved 107,
proven-faint 24, flagged 137 = 107 + 30 refused, the same problems as phase 4 (no flag changed in either direction in any
problem). Peak kept 80 (Pandora high-mag), unchanged; per set unchanged except field_edge 16 -> 20 (its field is
off-centre, the padding adds cells near its moved edge). **128 slots still never overflow** on the 18 sets.

Per set (in-field images / lost / silent / unresolved / faint / peak, phase-4 peak): galaxy 118/0/0/0/4/18 (18);
galaxy_subhalo 172/0/0/14/4/26 (26); simple 240/0/0/0/0/38 (38); viz_cluster 77/0/0/0/0/25 (25); Pandora 90/0/0/3/0/64 (64);
field_edge 132/0/0/0/0/20 (16); galaxy_fresh 310/0/0/0/6/17; galaxy_subhalo_fresh 451/0/0/24/9/27; high_mag_pandora
54/0/0/1/0/80; high_mag_viz 81/0/0/0/0/47; member_size 651/0/0/23/1/38; member_sweep 833/0/0/16/0/30; open_fold_cluster
672/0/0/8/0/79; open_fold_galaxy 520/0/0/18/0/41; simple_fresh 122/0/0/0/0/44; smooth_control 130/0/0/0/0/16; two_plane
refused 30; viz_cluster_fresh 70/0/0/0/0/27 (phase-4 peaks equal for all sets but field_edge).

Fallback (two more levels, K 256, stop 0.0025", Newton 64) on the 107 flagged grid problems: 62 clear, 0 lost, 0 silent,
0 spurious (as phase 4).

**Six wild sets** (P5 vs phase 4): flags and peaks identical in every set: wild_galaxy 29 flagged of 1,200 (2.4 %; 1 cut
overflow, a near-ring lens), peak 75; wild_cluster 0 / 400, peak 34; wild_pandora 35 / 700 (5.0 %), peak 99;
wild_galaxy_p4 16 / 600 (2.7 %), peak 64; wild_cluster_p4 0 / 200, peak 34; wild_pandora_p4 15 / 350 (4.3 %), peak 72. No
search or Newton overflow; 0 newly flagged, 0 cleared.

Independent planted check (shares only the deflection code; `run_phase5.py planted`): per wild set 300 unflagged
problems' models (all 200 of wild_cluster_p4), 3 plants each (uniform in the box, within ~2 scales of a random profile
centre, beside the critical curve on a random ray), beta = beta(theta): 4,930 images with |mu| > 0.1 in the box,
**0 lost, 0 silent** (wild_galaxy 879, wild_cluster 900, wild_pandora 849, wild_galaxy_p4 859, wild_cluster_p4 600,
wild_pandora_p4 843).

Wild sets against the uncapped NumPy solver (field-box lattice, one-to-one Hungarian matching at 1e-3"; sample = the
phase-4 compared problems + every P5-flagged problem + every problem un-flagged by the faint class): 

| set | compared (unflagged; un-flagged by faint) | NumPy images | lost | SILENT | extra | NumPy unresolved | fallback on flagged: cleared / lost |
|---|---|---|---|---|---|---|---|
| wild_galaxy | 240 (211; 44) | 484 | 0 | **0** | 0 | 0 | 24 of 29 / 0 |
| wild_cluster | 150 (150; 0) | 472 | 0 | **0** | 0 | 0 | none flagged |
| wild_pandora | 205 (170; 11) | 588 | 0 | **0** | 0 | 2 | 21 of 35 / 0 |
| wild_galaxy_p4 | 178 (162; 17) | 375 | 0 | **0** | 0 | 0 | 14 of 16 / 0 |
| wild_cluster_p4 | 150 (150; 0) | 462 | 0 | **0** | 0 | 0 | none flagged |
| wild_pandora_p4 | 169 (154; 8) | 393 | 0 | **0** | 0 | 0 | 8 of 15 / 0 |

1,092 problems, 997 of them unflagged, 2,774 NumPy images: nothing lost, nothing extra. All fresh-set problems un-flagged only by the faint class (17 wild_galaxy_p4, 8 wild_pandora_p4; the review found 5 + 4
of them compared) are now compared.
The NumPy reference shares the lattice construction, the radial tables and the cut-test derivation with the JAX solver
(review finding 5); the planted-image check above shares none of those.

### c. Scoring correction (finding 6)

`run_certified_jax.score` now reports `roots_in_field_accepted_problems` (truth roots |mu| > 0.1 inside the box) and the
JAX solver no longer returns outside-box images. Totals from now on: **4,723 in-field images over the 18 sets, 4,026 over
the 13 unseen sets** (4,723 - 697 tuning), confirmed by the phase-5 run.

### d. Finding 9 (zero-core centre as a root of the implemented map)

Constructed tests (beta = c - r alpha_rest(c), so x = c solves the implemented equation): 4 hand cases (SIE, SIS, SIE off
a lattice vertex, zero-core elliptical dPIE, each + shear) and 300 random SIE + shear + SIS(b 0.01-0.5") lenses with the
SIS centre as c. **Neither the phase-4 nor the fixed solver returned c in any case**: the member-centre test proves the
cell holding c empty in the exact model before Newton is reached. Guard added anyway (cheap, provable): an uncertified
Newton point within 1e-12 (1 + |c|)" of a zero-core centre is never returned and its cell always counts as unresolved,
faint or not. The exact map has no root there, so this can only add a flag, never lose an image.

### e. Timings, fixed vs phase-4 configuration

One block, 2026-11-30 15:02-15:26 (`results/cluster/image_plane/point_solver/phase5/timing_phase5.json`; `time_phase4.py --cfg ..._p5 --nocut ..._p4_ol`, so the
column the script labels "no member-centre test" is the phase-4 configuration here), fp64 CPU, warm, 5 warm-ups + median of
20 calls, 1-minute load 0.8-2.6 recorded per item (45 s waited for load < 2). Per source, ms, one source / all sources:

| case | fixed (p5) | phase 4 (old-lattice option) | library production (0.2" / 1.0") | library fine (0.05" / 0.25") |
|---|---|---|---|---|
| galaxy (S 60) | 30.4 / 9.9 | 33.1 / 9.9 | 1.80 / 1.11 | 3.92 / 2.17 |
| viz_cluster (S 2) | 17.9 / 24.5 | 31.8 / 23.3 | 17.7 / 6.7 | 70.3 / abandoned (no result in 1,977 s) |
| Pandora (S 7) | 82.1 / 27.1 | 64.9 / 22.1 | 24.0 / 16.1 | 217 / 60.4 |

Compile: fixed 5.6-8.2 s, phase 4 4.3-7.7 s, library 3.4-48 s. **This block ran about 3x slower than the quiet phase-4 block
of the same morning for every solver alike** (library galaxy 1.11 against 0.32 ms; certified phase-4 configuration 9.9
against 2.94 ms), so only ratios within the block mean anything. Within it, the fixes cost nothing measurable on the galaxy
and viz_cluster (differences inside the noise, which is large: viz S 1 differs by 1.8x between two configurations that do
the same work) and about 1.2x on Pandora with all 7 sources (27.1 against 22.1 ms; 6 % more step-0 triangles, plus the
input-noise term in the finish). I would not quote absolute times from this block.

### Also fixed on the way (my own findings while doing the above)

- **Input-rounding noise.** No family's noise model included the rounding of x - c (and of the rotation) before the
  deflection is evaluated: alpha is evaluated at a point displaced by up to ~8 eps (|x| + |c|), an error of L x that, L
  the deflection's Lipschitz constant. It is negligible except near a tiny core or a zero-core centre (L ~ K / ra). It was
  found by the larger elliptical property test (14 of 40,000 tiny-core triangles exceeded the bound alone, at cells of
  5e-11" around an ra = 3e-7" core). Now added: in the keep rule for the elliptical pieces (`PieBounds.noise_input`), and
  for every family in the finish's ball-test point noise (`Bounds.input_noise_ball`, phase 5). For the existing families'
  keep rule it is not added: its ratio to the C1 term is 8 eps (|x| + |c|) / s, below 1e-10 for every cell the solver
  makes (s >= 0.0025"), so it cannot change a decision in fp64; the NumPy reference does not have it for the existing
  families (its ball test could in principle certify with an underestimated noise within ~1e-4" of a tiny cored
  centre; not seen).
- **Harness: `run_certified_jax._RATIO` is keyed by id(tracer).** Running several sets in one process reused the ids of
  freed tracers, and simple_fresh/prior01/point_0 was solved with another model's distance ratio (3 "silent losses" and 3
  "spurious" images with source residual 7"). Re-run alone: 0 lost. The phase-5 grid runner clears the cache per set.
  Earlier phases ran one set per process and are not affected as far as I can tell, but anyone looping over sets in one
  process with `run_certified_jax` must clear `_RATIO`.

## Elliptical families

### What is provided

| family | deflection (backend B) | C2 / C1 envelopes | C0 | ball (Jacobian-Lipschitz) envelope | member-centre test | proven-faint | parameter range | evidence |
|---|---|---|---|---|---|---|---|---|
| elliptical dPIE, cored (`dPIEMass`, `dPIEMassB0`, ra > 0) | K [PIE(ra) - PIE(rs)], closed-form arctan / arctanh (no cancellation, no 0/0) | TABLE in (q, r/core) per piece, x|K| per piece, triangle inequality | closed form: |K| min(C_A(q), l0 D / c) per piece | same table as C2 (sum over pieces) | not needed (regular) | not applicable | q in [0.2, 1] (library clip eps >= 1e-5 respected), any ra != rs (ra > rs allowed), b0 > 0, tested for ra/rs from 1e-6 to 0.95 (tables cover r/core up to 1e8) | deflection vs mpmath, table check, property test, 4 validation sets |
| elliptical dPIE, zero core (ra = 0) | library `Isothermal`(b0) [bit-identical] - b0 PIE(rs) | SIE q-table (existing) + PIE table | existing SIE + closed form | existing SIE C_M + PIE table | **yes**: the existing SIE test on the Isothermal piece, the PIE piece in the "rest" | **yes**: the existing SIE class on the Isothermal piece | q >= 0.2 (SIE table down to 0.02) | cut/faint property test, sets |
| `NFWMCRLudlowSph` | already supported before this work: it maps to the spherical NFW family with kappa_s and scale_radius read from the library object | existing NFW table | existing | existing | n/a | n/a | inner slope 1 | 15 (mass, z) combinations: parameters bit-identical, B vs library 3.3e-15 relative (1e-3..1e3 r_s), 1.9e-18" at r = 0 and 1e-12..1e-3" |
| elliptical NFW (`al.mp.NFW`) | **not provided** (refused, as before) | | | | | | | see "Elliptical NFW" |

### The decomposition (hypothesis confirmed, exactly)

The library's elliptical dPIE (Kassiola & Kovner `ci05f`: log of a complex ratio, epsilon = |ell_comps| clipped to
[1e-5, 0.99999], q = (1 - eps)/(1 + eps), frame from the library's angle) is alpha = K [PIE(ra) - PIE(rs)] with
K = b0 rs / (rs - ra), PIE(c) the unit cored isothermal ellipsoid. I write PIE(c) in Keeton's softened-isothermal form,
core s = c (1 + eps) = 2c/(1 + q):
psi = sqrt(q^2 (s^2 + x'^2) + y'^2), e = sqrt(1 - q^2),
alpha_x' = (2q/((1+q)e)) arctan(e x'/(psi + s)), alpha_y' = (2q/((1+q)e)) arctanh(e y'/(psi + q^2 s)),
with the same 4-term series as the SIE kernel for 1 - q^2 < 1e-4. PIE(0) is the library `Isothermal` with
einstein_radius 1 and the same ell_comps: **bit-identical** (difference 0.0). So a zero-core elliptical dPIE IS the library
SIE (b = b0) minus the smooth piece b0 PIE(rs). The JAX solver stacks each elliptical dPIE as two entries (zero core:
`sie` + `pie`; cored: `pie` + `pie`, signed amplitudes); every bound, the member-centre test and the faint class then
apply through the triangle inequality and the existing "rest" mechanics (the PIE pieces enter eps_rest, M_rest, the faint
test's autodiff Jacobian and delta_fp). Models without these classes get no `pie` entry: phase-4 results unchanged
(checked, section above).

Deflection tests (`test_elliptical.py deflection`, `results/cluster/image_plane/point_solver/elliptical_deflection.json`; reference = the library's own
log formula in mpmath at 60 digits, an independent closed form from the one backend B uses; 28 random profiles: zero core,
cored, ra up to 0.95 rs, ra down to 1e-6 rs, q 0.2 to 0.99999, exactly round, random centres and angles, plus the
Lenstool-parameterised `dPIEMass`):

| where | backend B vs exact | library vs exact |
|---|---|---|
| random points, 1e-3 .. 1e2 scales | <= 9.7e-14" | <= 8.1e-13" (relative up to 2e-11 at q -> 1, the 1/sqrt(eps) of the log form) |
| centre: r = 0 and 1e-12 .. 1e-3" | <= 2.2e-14"; exactly 0 at a zero-core centre | NaN at every zero-core centre (21 points) |
| within 1e-14 .. 1e-2" of the library's removable 0/0 point p* (below) | <= 3.9e-14" | 13" at 1e-14", 0.90" at 1e-12", 6.4e-3" at 1e-10", 1.1e-4" at 1e-8", 1.1e-6" at 1e-6", 1e-10" at 1e-2"; NaN at p* |
| 10 .. 1e4 cut radii | <= 7.2e-14" | |
| `dPIEMass` (sigma 900, r_core 3", r_cut 280", q 0.5) | 5.6e-15" | 8.9e-15" vs B |

B's error never exceeded 8.7 % of its noise allowance (64 eps |amp| C_A(q) per piece).

### Bounds for one PIE piece and how they are proved

alpha_c(x) = alpha_1(x/c) (degree 0 in (x, c)), so D alpha_c = D alpha_1 / c and D^2 alpha_c = D^2 alpha_1 / c^2; with
t = r/c (r = distance from the centre) every bound is |amp| x (universal function of (q, t)) x c^-k.

- **C2** M_up(d) = |amp| m(q, d/c)/c^2 and **C1** L_up(d) = |amp| l(q, d/c)/c: TABULATED maxima with safety factors
  (`results/cluster/image_plane/point_solver/elliptical_tables.npz`, built in 455 s). Nodes: 161 q (log-uniform 0.2 .. 1), t = 0 plus 2,778 log nodes
  1e-4 .. 1e8 (ratio 1.01), 721 position angles per quadrant (the profile is symmetric under x' -> -x', y' -> -y').
  Derivatives are exact (jax.hessian / jacfwd of the closed form). The sup over directions u of |D^2 alpha[u,u]| is
  proved: v(phi) = a + b cos phi + c sin phi (phi = 2 theta) sampled at 36 phi plus the Lipschitz margin ||[b c]|| pi/36.
  ||D alpha|| = |kappa| + |gamma| exactly. Safety: per (q, t) node exp(max adjacent log ratio over position angle) (max
  0.030 for M, 0.0054 for L); per q row exp(2 max adjacent log ratio over t) (0.0199, i.e. x1.041); per q interval max of
  the two rows x exp(|log ratio|), elementwise; x1.01 overall. Monotone envelope: reverse cumulative max over t. Node 0
  covers 0 <= t < 1e-4 (centre and 1e-6..3e-5 included). Beyond t = 1e8 the last node is used: M and L decrease there
  for every q (checked on the last 50 nodes), the same assumption bounds.py makes beyond its X_HI.
  Table check (`test_elliptical.py tables`): 400,000 random (q, t, angle) off the nodes, q 0.2 .. 1 (5 % within 1e-6..1e-2
  of 1), t 0 and 1e-6 .. 1e7, exact derivatives, 720 directions: **0 violations**; smallest table/true 1.094 (M), 1.053 (L).
- **C0** A over the cell <= |amp| min(C_A(q), l(q, 0) D/c): CLOSED FORM given the SIE constant C_A(q) (existing q-table).
  Proof: componentwise |arctan(e x'/(psi_c + s))| <= |arctan(e x'/psi_0)| and |arctanh(e y'/(psi_c + q^2 s))| <=
  |arctanh(e y'/psi_0)| since psi_c + s >= psi_0, psi_c + q^2 s >= psi_0 (psi_0 the SIE's psi) and both functions are odd
  and increasing, so |alpha_PIE(c)(x)| <= |alpha_SIE(x)| <= C_A(q); and alpha(0) = 0 with ||D alpha|| <= l(q, 0)/c.
  Finite at every centre, cored or zero-core (the zero-core SIE piece uses the existing 2 C_A).
- **Ball envelope**: the C2 table is also the Lipschitz constant of D alpha (polarisation, as bounds.py), so M_ball adds
  |amp| m(q, (|x - c| - rho)/c)/c^2 per piece.
- **Noise** per piece: 64 eps |amp| C_A(q) (measured <= 8.7 % used) + the input-rounding term L_up(d) 8 eps (|x| + |c|).
- **Looseness**: the triangle inequality loses the cancellation between the pieces: bound/true median 2.3 (zero core),
  5.2 (cored), 3.9 (tiny core), 49 (ra 0.5-0.95 rs, where K = b0 rs/(rs - ra) is large), minimum 1.06.

### Property tests (0 violations required)

| test | size | result |
|---|---|---|
| bound property test, random elliptical dPIEs (zero core, cored, ra 0.5-0.95 rs, ra 1e-6..1e-3 rs; q 0.20-0.996; triangles at core and cut scales, side 1e-4..3 scales, 30 % containing the centre, 10 % containing the library's p*) | 200 profiles, 200,000 triangles (79,000 containing a centre or p*) | **0** violations of bound + noise; bound alone (+1e-13 K) violated 14 times on tiny cores before the input-rounding term existed (see above) |
| member-centre (cut) test, lenses with zero-core elliptical dPIEs (cluster-like and galaxy-like; shipped path = radial pre-test OR 4-block hierarchical test, and the 720-sample path) | 120 models: 48,000 planted-root cells + 48,000 dense-search cells; 67,321 of the 96,000 are nearest an SIE piece (zero-core elliptical dPIEs), 15,863 a zero-core spherical dPIE, 12,816 an SIS | **0** exclusions of a cell holding a planted root; dense search: 0 roots in 6,834 excluded cells; shipped path excludes 14 fewer than the 720-sample path, never more |
| proven-faint class, same models, cells 1e-3..0.05" | 48,000 cells per mu_min; 5.7 M / 7.6 M / 9.1 M points checked | **0** points with |mu| >= mu_min at mu_min 0.1 / 0.3 / 1; tightest 1.015 / 1.013 / 1.017 x threshold; 18,885 of the 22,774 faint cells at 0.1 are elliptical-dPIE SIE pieces; empty at mu_min 0 |

### Test sets and validation (UNCHANGED phase-5 configuration; nothing tuned on any set)

Sets (`scripts/cluster/image_plane/point_solver/cases_elliptical.py`; betas frozen in `results/cluster/image_plane/point_solver/truth/sources/elliptical/<set>__sources.json`; oracle as truth.py, box
+-60" at h 0.1"):
- ell_cluster_tune (10 models, 40 problems) / ell_cluster_unseen (16 models, 64 problems): elliptical dPIE host (q 0.3-0.9,
  ra 2-6", rs 150", b0 12-22"), elliptical BCG (q 0.4-0.9, b0 1-3", rs 10-40", zero core in 5 resp. 11 problems' models),
  8-15 spherical dPIE members (b0 0.2-1", half zero-core), shear; sources at z 1 and 2 by image-plane and source-plane
  sampling. Field 100".
- ell_open_fold: the elliptical host (q 0.55) + shear, sources 1e-4 .. 0.3" either side of fold points and 1e-3 .. 0.1" of
  cusps (cases_targeted's construction): 216 problems.
- ell_wild_smacs: 60 draws x 2 sources from the priors of the workspace's Lenstool SMACS J0723 refit
  (`lenstool/modeling.py`: O1-O5 halos, all elliptical dPIEMass, ellipticity up to 0.8 i.e. q down to 0.33, cores 0 to 150
  kpc). The workspace's member catalogue here is a 2-member stub, so 40 synthetic elliptical members were added
  (r_core 0.15 kpc, the potfile scaling with sigma* U(50, 500), r_cut* U(1, 100) kpc). 47 elliptical dPIEs = 94 pieces per
  model. Oracle on the first 20 models (40 problems; 39 min); NumPy on all 120.

Truth: oracle AND uncapped NumPy (`bounds_elliptical`: same pieces and tables, its own FD-Jacobian classifier, a stable
copy of the library profile for tracing because of the library NaN; field-box lattice). **Oracle vs NumPy: 0
disagreements** on every set (68 / 112 / 552 / 127 in-field images |mu| > 0.1). NumPy unresolved in 0 problems.

| set | problems | images (in field, |mu|>0.1) | lost in field | SILENT | spurious | dup | overflow search / Newton / cut | unresolved | proven-faint | flagged | peak kept | JAX vs NumPy lost / silent / extra | fallback on flagged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ell_cluster_tune | 40 | 68 | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 1 | 0 | 1 | 25 | 0 / 0 / 0 | 1 -> 0 flagged, 0 lost |
| ell_cluster_unseen | 64 | 112 | 0 | **0** | 0 | 0 | 0 / 0 / 0 | 0 | 0 | 0 | 34 | 0 / 0 / 0 | - |
| ell_open_fold | 216 | 552 | 0 | **0** | 0 | 0 | 0 / 2 / 0 | 14 | 0 | 14 (6.5 %) | 86 | 0 / 0 / 0 | 14 -> 8 flagged, 0 lost |
| ell_wild_smacs (oracle subset) | 40 | 127 (+3 outside the box) | 0 | **0** | 0 | 0 | 7 / 0 / 0 | 1 | 0 | 8 | 257 | | |
| ell_wild_smacs (all, vs NumPy) | 120 | 424 (NumPy) | 0 | **0** | | | 21 / 0 / 0 | 3 | 0 | 23 (19 %) | 402 | 0 / 0 / 0 | 23 -> 1 flagged, 0 lost |

**The SMACS-like models overflow 128 slots in 21 of 120 problems** (peak kept median 45, p90 189, max 402): every cored
piece with a tiny core (members 0.028") keeps the cells round its centre until they are smaller than the core, and there
is no member-centre test for cored pieces. All overflows are flagged; K 256 with two more levels clears 22 of 23. The
128-slot default is not adequate for a 47-elliptical-member Lenstool model.

### Cost (task 4)

Model ell_cluster_unseen/m00 (elliptical host q 0.62 + zero-core elliptical BCG + 13 spherical members, 8 zero-core, + shear:
16 library profiles, 18 stacked entries), its two z = 1 sources. Same block as above, right after it
(`results/cluster/image_plane/point_solver/elliptical/timing_elliptical.json`, load 1.3-2.6 per item).

Static cost (phase-5 configuration, per source): 3,072 points traced in the search (9 levels x 3 x 128) + 1,280
evaluation-equivalents of Newton (32 slots) = 4,352 per source; 5,040 lattice vertices traced once per model; 73,728
per-piece bound evaluations per source; 2,304 cut-test cells; 32 faint cells.

| solver | 1 source, ms | 2 sources, per source, ms | compile s |
|---|---|---|---|
| certified (phase 5) | 20.0 | 17.4 | 9.0 |
| library PointSolver, 1.0" | 9.2 | 5.2 | 11.8-13.8 |
| library PointSolver, 0.25" | 41.5 | 26.8 | 14.2-15.2 |

So about 2.2x (one source) to 3.3x (two sources) the production triangle solver and 0.5-0.65x the fine one, in a slow
block (see the note above: all solvers were ~3x slower than in the phase-4 block). Whether the library solver at 1.0" loses
images on these elliptical lenses was not measured.

### Elliptical NFW (`al.mp.NFW`): not done, and why

What the library does (bf4d9552, `dark/nfw.py`): an ANALYTIC closed form (Heyrovsky & Karamazov 2024, eqs. 30-31, via
`nfw_hk24_util`), not numerical integration or a series; a cored-steep-ellipsoid decomposition (Oguri 2021) exists as an
alternative method. Measured against an independent mpmath evaluation of Keeton's 1-D integral (30 digits): error
<= 3.4e-16" at generic points and from r = 1e-12" to 1e-3" of the centre. **Defect:** at the two HK24 focal points
(x', y') = (+-e_hk r_s, 0), e_hk = 2 sqrt(e)/(1 + e) (the prefactor has 1/(((x1 - e)^2 + x2^2)((x1 + e)^2 + x2^2))), the
library returns 0 (e = 0.25) or NaN (e = 0.5) where the deflection is about 0.51" / 0.33" for kappa_s 0.2, r_s 3", and it
is wrong by 0.11" (e 0.25) and 0.026" (e 0.5) at 1e-12 .. 1e-9" from the focus, 9e-5" / 2e-5" at 1e-6", 6e-11" / 1e-11" at
1e-3". A certified bound is feasible with this work's machinery (alpha = kappa_s r_s F(x/r_s; q): a (q, r/r_s) table as
for the PIE, with the NFW's logarithmic central cusp handled as the spherical NFW table does, C2 / C1 refused below 1e-6
r_s and an A_dn table for C0), but it needs a stable kernel (or a noise term that diverges at the foci, which would keep
every cell touching them) and its own tests. Not started, by the brief's priority rule.

### Library defect to file: elliptical dPIE NaN at a removable singular point (and at a zero-core centre)

- Class: `autogalaxy.profiles.mass.total.dual_pseudo_isothermal_mass.dPIEMassB0` and its subclass `dPIEMass` (method
  `deflections_yx_2d_from` -> `_ci05f`), PyAutoGalaxy bf4d9552.
- Reproduction: `ag.mp.dPIEMassB0(centre=(0.0, 0.0), ell_comps=(0.0, 1/3), ra=0.5, rs=10.0, b0=1.0)` (eps = 1/3, q = 0.5,
  angle 0). At (y, x) = (0.5773502691896257, 0.0), i.e. x' = 0, y' = 2 ra sqrt(eps), it returns **[nan, nan]**; the exact
  value (mpmath, 60 digits, the same K&K formula) is (alpha_y, alpha_x) = (0.521219845226228, 0.0). Same at y' = 2 rs
  sqrt(eps) = 11.547005383792515: [nan, nan], exact (0.46610509762495844, 0.0). Nearby the error is about 1e-15 K c /
  delta: at delta = 1e-12" it returns 0.521129885 (error 9.0e-5" here; 0.90" worst over 28 random profiles), 1e-9":
  2.7e-7", 1e-6": 6e-11" here. Cause: the complex ratio (q x + i(2 sqrt(eps) w - y/q)) / (x + i(2 c sqrt(eps) - y)) is
  0/0 there (numerator and denominator vanish together on the minor axis).
- Zero core: `dPIEMassB0(..., ra=0.0, rs=10.0, b0=1.0)` at its centre returns [nan, nan], while the library's `Isothermal`
  and spherical dPIEs return 0 there by convention (PyAutoGalaxy #769).
- The cancellation-free form above (arctan / arctanh, Keeton 2001) has neither problem and matches elsewhere to 1e-14".

## Surprises

1. My finding-9 guard first dropped every uncertified converged root whenever a cored dPIE was present (an infinite
   placeholder centre made the tolerance infinite): 20 images "lost" in member_size, all in already-flagged problems.
   Fixed before the final runs.
2. The ratio cache keyed by `id(tracer)` produced 3 fake silent losses when 18 sets ran in one process (above).
3. The input-rounding gap (above): small, but it is a hole in every noise model, found only because tiny cores make L huge.
4. Lenstool members with r_core 0.15 kpc and r_cut* (L/L0)^0.5 as small as 0.1 kpc have ra > rs; the first version of
   my elliptical decomposition refused them (2 of 120 SMACS problems). Now handled (|K|).
5. The library's elliptical NFW has the same kind of removable-singularity defect as the elliptical dPIE (focal points).

## Not done or not proven

- Elliptical NFW (above). Backend A (library tracer) refuses elliptical dPIEs; the stacked kernels are required.
- The tables are sampled maxima with safety factors (as every non-SIS family before); no interval arithmetic.
- 128 slots overflow on 19 % of SMACS-like problems (flagged); no setting was tuned for it, as instructed.
- Oracle on 40 of the 120 SMACS problems only (laptop budget).
- The NumPy reference's ball test lacks the input-rounding term for the existing families.

