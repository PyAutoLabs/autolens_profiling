# Elliptical NFW for the certified solver: kernel, bounds, tests (2026-12-02)

Worker: Claude Opus 5.5. PyAutoGalaxy 5e532c7a (shared checkout, read-only). New files only:
`scripts/cluster/image_plane/point_solver/prototype/nfw_elliptical.py` (kernel), `scripts/cluster/image_plane/point_solver/prototype/nfw_elliptical_bounds.py` (tables, JAX and NumPy bounds),
`scripts/cluster/image_plane/point_solver/test_nfw_elliptical.py` (tests), `scripts/cluster/image_plane/point_solver/prototype/nfw_elliptical_centre.py` (task 4), `scripts/cluster/image_plane/point_solver/coverage_inventory.py`
(task 5); results in `results/cluster/image_plane/point_solver/elliptical_nfw/`, `results/cluster/image_plane/point_solver/coverage_inventory.md`; progress log `results/cluster/image_plane/point_solver/_progress_nfw.md`.
Nothing is wired into the solvers (wiring plan below).

## Headline

- **Kernel (proven form, measured accuracy).** The library's HK24 closed form is alpha* = 4 kappa_s N(z)/(z^2 - e^2)
  in complex form; its focal singularity is a removable 0/0 that I removed analytically (an exact rewrite of N in
  which every term carries a factor vanishing at both foci; exact focal limit in closed form). Largest error against
  an independent 32-digit mpmath evaluation of Keeton's integral over 1,054 points (q 0.2 .. 1, all angles, r 1e-12 ..
  1e3 r_s, the exact foci and 1e-14 .. 1e-3 r_s from them, centre on both axes): **6.9e-15 relative, 16 eps kappa_s
  r_s absolute** (NumPy and JAX). The library is wrong by up to 238 x |alpha| at 1e-12 r_s from a focus. Convention
  confirmed: kappa_s, r_s on the MAJOR axis (xi^2 = x'^2 + y'^2/q^2), eps unclipped.
- **Bounds: tabulated with safety factors, same standard as the elliptical dPIE.** C2, C1, C0 (a_up and a_dn) and the
  ball envelope are (q, r/r_s) tables built from exact autodiff derivatives; input rounding and kernel noise are
  closed form given the tables. Table check off the nodes: 320,000 points, **0 violations** (min margin 1.016).
- **Property tests: 0 violations** in 1,000,000 random triangles (1,000 profiles; 30 % containing the centre, 19 % a
  focus), bound/true median 4.2, min 1.28; 48,000 centre cells holding a planted root (6,960 at the centre exactly):
  **0 wrongly discarded**. End-to-end through the UNEDITED NumPy reference solver (`lb = NB.lens_bounds_x`): 12
  problems, 0 lost, 0 extra, 0 unresolved against brute force.
- **Jacobian (follow-up):** autodiff of the stable kernel was wrong next to a focus (100 % AT a focus, 6e-4 at
  1e-12 r_s; mu of a cluster lens 33 % wrong at the focus). Fixed: `nfw_elliptical_jac.nfw_defl_j` (custom_jvp,
  Keeton's Jacobian integrals by fixed quadrature for xi < 2): 200,000 points, 0 violations of 16 eps, max 10.4 eps,
  jacfwd and jacrev, under jit / vmap / parameter gradients. Values bit-identical.
- **NFW centre:** a central image exists unless something singular sits on the centre; |mu| 0.03 .. 0.65 (pure NFW),
  0.004 .. 0.05 (with a cored BCG / stellar core). The ball test resolves it unless it lies within ~1e-6" of the centre;
  a root exactly at the centre flags. No proven-faint class covers an NFW centre yet (design sketched).
- **Inventory:** 70 classes in `autogalaxy.mp`, 9 covered today; the cluster workspace uses 7, all covered once `nfwe`
  is wired. The largest uncovered galaxy-scale class is `PowerLaw` (45 scripts).


## 1. The stable kernel

### Convention (exactly the library's)

`al.mp.NFW(centre, ell_comps, kappa_s, scale_radius)`: kappa = 2 kappa_s g(xi / r_s) with the elliptical radius held
on the MAJOR axis, xi^2 = x'^2 + y'^2 / q^2 (x' along the major axis), q = (1 - eps)/(1 + eps), eps = |ell_comps| (NOT
clipped, unlike the dPIE), position angle as every library profile. HK24's eccentricity is e = sqrt(1 - q^2) =
2 sqrt(eps)/(1 + eps). Checked three ways: (i) the library's HK24 route agrees with my kernel to 1e-13 relative on 12,000
random points of 6 random rotated, off-centre profiles (r 1e-3 .. 1e2 r_s); (ii) against the independent mpmath
reference below (which takes kappa_s, r_s on the major axis by construction) the library agrees to 6e-15 relative for
q < 0.99 away from the foci; (iii) the library's CSE route uses the same elliptical radius
(`elliptical_radii_grid_from` = sqrt(x^2 + y^2/q^2)) and agrees to 6e-6 (median) inside its fit range. So kappa_s and
r_s are major-axis quantities; nothing is held on the intermediate axis.

### Derivation

The library's eqs. (HK24 30-31) are, written in complex form (z = x1 + i x2 in units of r_s, frame;
alpha* = alpha_x - i alpha_y; I derived this and checked it term by term against `nfw.py`):

    alpha* = 4 kappa_s N(z) / (z^2 - e^2),
    N = F(xi) A + q z [ln|z| - ln(1 + q) - i f3],   A = q^2 x1 + i x2,
    f3 = arctan(x1 x2 (1 - q) / (q x1^2 + x2^2)),   F(xi) = arccosh(1/xi)/sqrt(1 - xi^2) (arccos form for xi > 1).

The library multiplies by conj(z^2 - e^2) and divides by |z^2 - e^2|^2 = ((x1-e)^2 + x2^2)((x1+e)^2 + x2^2): that is its
prefactor. At the foci z = +-e (the foci of the xi = 1 ellipse, (+-e r_s, 0) in the frame) z^2 - e^2 = 0 and N = 0 too,
because F(e) = ln((1+q)/e)/q makes F(e) q^2 e + q e ln(e/(1+q)) = 0. The singularity is removable (the 1-D integral
kappa(a) a da / sqrt(z^2 - e^2 a^2) over a < xi = e < 1 is perfectly regular there); it comes from splitting
g = (1 - F)/(a^2 - 1) into 1 and F before integrating. N is formed as a sum of O(1) terms that cancel to O(|z -+ e|), so
the library loses all digits there.

Cancellation-free form. With s = sqrt(1 - xi^2), lambda = ln(xi/|z|) = (1/2) log1p(e^2 x2^2/(q^2 |z|^2)),
Ds = s - q = (e^2 - xi^2)/(s + q), xi^2 - e^2 = (x1 - e)(x1 + e) + x2^2/q^2 (accurate next to EITHER focus), and
DPsi = ln(1+s)/s - ln(1+q)/q = [q log1p(Ds/(1+q)) - Ds ln(1+q)]/(q s):

    N = [ln(xi) Ds/(q s) + DPsi] A - i (e^2 x2/q) ln(xi/(1 + q)) - q z (lambda + i f3)        (xi < 1)

Proof: substitute F = [ln(1+s) - ln xi]/s and ln|z| = ln xi - lambda in N, then
q z - A/s = A Ds/(q s) - i e^2 x2/q and A ln(1+s)/s - q z ln(1+q) = A DPsi + i e^2 x2 ln(1+q)/q (both use q^2 + e^2 = 1).
Every term is (a factor that vanishes at both foci: Ds and DPsi at xi = e; x2; lambda and f3 at x2 = 0) x (a smooth
factor), and every small factor is formed from exactly computed small quantities, so N carries a few ulp of its own
size; z^2 - e^2 is formed as (z - e)(z + e) (relative accuracy) and the complex quotient by Smith's method. The same
form is the cancellation-free one at the centre (every term is O(e^2 |z| ln|z|) or O(|z|^3 ln|z|), the size of N
there) and for q -> 1: at e = 0 it reduces exactly to the cancellation-free spherical
h(x) = [(s - 1) ln(x/2) + ln((1 + s)/2)]/s, so the spherical NFW needs no special case and nothing degrades as q -> 1.
For s <= 0.1 (xi >= 0.995, far from both foci for q >= 0.2: the foci sit at s = q) the plain form N above is used, with
F by its series in 1 - xi^2 near xi = 1.

Focal limit (exact floating-point foci, where the quotient is 0/0): on the x'-axis N = k q^2 x1 with
k = ln(xi) Ds/(q s) + DPsi and z^2 - e^2 = xi^2 - e^2; dividing, Ds/(xi^2 - e^2) -> -1/(2q),
DPsi/(xi^2 - e^2) -> -Psi'(q)/(2q) with Psi(t) = ln(1+t)/t, so

    alpha(+-e r_s) = +-(2 e/q) [ln((1+q)/e) - q/(1+q)] kappa_s r_s  along x'  (alpha_y' = 0).

At z = 0 alpha = 0. Every special point is handled by a double `where` (finite JAX derivatives everywhere).
Stacked API (backend B style): `nfw_defl(c_yx (n,2), q, phi_deg, ks, rs (n,), X (N,2), xp=jnp|np) -> (n, N, 2)`;
`params_of(profile)` gives {c, q, phi, ks, rs} from any library NFW class.

### Accuracy (`test_nfw_elliptical.py deflection`, `results/cluster/image_plane/point_solver/elliptical_nfw/deflection.json`)

Reference: mpmath, 32 digits, Keeton's 1-D integrals alpha_x = q x J0, alpha_y = q y J1,
J_n = int_0^1 kappa(xi(u)) / (1 - (1 - q^2) u)^(n+1/2) du, kappa = 2 g(xi) (independent of HK24; split at xi = 10^k and
xi = 1; checked against 50-digit runs to 2e-29). 1,054 points: 540 generic (45 axis ratios 0.2 .. 1 incl. 0.9999,
0.99999 and 1, random angles, r log-uniform 1e-12 .. 1e3 r_s), 24 exact foci + 168 within 1e-14 .. 1e-3 r_s of a focus
(12 axis ratios, both foci, random directions), 210 centre points (r = 1e-12 .. 1e-3 r_s on both axes and the
diagonal), 112 axis points (0.5 .. 1e3 r_s). Errors |alpha - alpha_ref| in units of kappa_s r_s, relative = / |alpha_ref|:

| where | n | kernel NumPy abs / rel | kernel JAX abs / rel | library HK24 abs / rel | library CSE rel (median / max) |
|---|---|---|---|---|---|
| generic | 540 | 3.6e-15 / 3.0e-15 | 1.4e-15 / 2.2e-15 | 2.0e-13 / 2.5e-11 | 3.9e-01 / 7.8e-01 |
| centre | 210 | 1.9e-17 / 2.1e-15 | 1.9e-17 / 2.1e-15 | 7.9e-15 / 5.5e-13 | 6.4e-01 / 7.8e-01 |
| axis | 112 | 3.1e-15 / 3.6e-15 | 8.0e-15 / 6.5e-15 | 5.1e-15 / 1.1e-14 | 4.4e-06 / 1.7e-02 |
| focus exact | 24 | 6.7e-16 / 1.7e-15 | 6.7e-16 / 1.7e-15 | NaN at 12 of 24; finite but wrong at the other 12, by 0.25 to 210 x |alpha| (0 at 4 of them; true |alpha| 0.30 .. 0.98) | 6.7e-06 / 4.4e-04 |
| focus 1e-14 | 24 | 6.7e-16 / 1.1e-15 | 6.7e-16 / 1.1e-15 | 1.8e+01 / 2.9e+01 | 6.7e-06 / 4.4e-04 |
| focus 1e-12 | 24 | 3.7e-16 / 7.4e-16 | 4.5e-16 / 7.4e-16 | 7.1e+01 / 2.4e+02 | 6.7e-06 / 4.4e-04 |
| focus 1e-10 | 24 | 5.5e-16 / 1.3e-15 | 5.5e-16 / 1.3e-15 | 5.8e+01 / 2.0e+02 | 6.7e-06 / 4.4e-04 |
| focus 1e-08 | 24 | 6.1e-16 / 1.4e-15 | 6.2e-16 / 1.2e-15 | 3.9e-01 / 5.5e-01 | 6.7e-06 / 4.4e-04 |
| focus 1e-06 | 24 | 2.4e-15 / 6.9e-15 | 2.4e-15 / 6.9e-15 | 3.8e-05 / 4.1e-05 | 6.7e-06 / 4.4e-04 |
| focus 1e-04 | 24 | 1.8e-15 / 4.2e-15 | 1.8e-15 / 4.2e-15 | 4.1e-09 / 5.1e-09 | 6.7e-06 / 4.4e-04 |
| focus 1e-03 | 24 | 1.0e-15 / 2.9e-15 | 1.0e-15 / 2.9e-15 | 3.1e-11 / 4.7e-11 | 6.7e-06 / 4.3e-04 |

The CSE route is a fit (30 cored-steep ellipsoids fitted from 0.005 to 7.5 r_s): 6e-6 median, 1.5e-2 max relative
for 0.005 <= r < 7.5 r_s, 1e-5 / 3e-2 beyond, and wrong by 63 % (median) below 0.005 r_s (the 'generic' and 'centre'
rows). It confirms the convention, not the digits.

The kernel's largest error anywhere is 16 eps kappa_s r_s (6.9e-15 relative); the noise model charges 64 eps
kappa_s r_s a_max(q) (a_max >= 0.57, so at least 36 eps; the largest kernel error is 0.44 of the allowance at its point).

Two library findings (not fixed; for the existing Mind bug file): the focal defect is worse than recorded in phase 5 (at
1e-10 .. 1e-12 r_s from a focus the library is wrong by up to 238 times |alpha|, 71 kappa_s r_s; at the exact focus NaN
for half the axis ratios and finite garbage, 0.25 to 210 x |alpha|, for the others); and a second, small one: as q -> 1 the HK24 prefactor 1/|z^2 - e^2|^2
amplifies round-off near the centre (relative error 3.5e-13 at q = 0.999, 3.9e-12 at 0.9999, 2.5e-11 at 0.99999, at
r ~ 4e-4 r_s).

## 2. Bounds (`scripts/cluster/image_plane/point_solver/prototype/nfw_elliptical_bounds.py`)

Unit profile kappa_s = 1, r_s = 1 at axis ratio q; alpha(x) = kappa_s r_s alpha_u((x - c)/r_s), so D alpha = kappa_s
D alpha_u and D^2 alpha = (kappa_s/r_s) D^2 alpha_u. t = r/r_s, r the distance from the centre; [d, D] the distance
range of a cell; R its circumradius, s its side.

| term | statement | how |
|---|---|---|
| C2 | M_up(d) = kappa_s m(q, d/r_s)/r_s >= sup over r >= d, \|u\| = 1 of \|D^2 alpha[u,u]\|; eps <= M_up R^2/2 | TABLE (sup over the annulus, monotone envelope) |
| C1 | L_up(d) = kappa_s l(q, d/r_s) >= sup over r >= d of \|\|D alpha\|\|; eps <= L_up s | TABLE |
| C0 | A(cell) <= kappa_s r_s min(a_up(q, d/r_s), a_dn(q, D/r_s)) (sup \|alpha\| over r >= d, resp. r <= D); eps <= 2 A | TABLE; finite at the centre, ~ 2 kappa_s D ln(r_s/D) there |
| ball (Jacobian Lipschitz) | M_up(dist - rho) (polarisation: the C2 sup over directions is the Lipschitz constant of D alpha, as bounds.py) | same TABLE as C2 |
| centre | C2 and C1 are infinite for d < T_LO r_s = 1e-14 r_s (the convergence has a logarithmic cusp: D^2 alpha ~ 1/r, \|\|D alpha\|\| ~ ln(1/r)); C0 alone there, as the spherical NFW does below 1e-6 r_s (its library zero guard; the stable kernel has none, so the cut-off moves down 8 decades) | |
| kernel noise | 64 eps kappa_s r_s a_max(q), a_max = a_up(q, 0) (0.57 at q = 0.2 .. 1.26 at q = 1) | MEASURED: largest kernel error over the 1,054 reference points = 0.44 of this allowance |
| input rounding | x - c and the rotation are rounded: a displacement eta <= 8 eps (\|x\| + \|c\|). If d - eta >= T_LO r_s: L_up(d - eta) eta; otherwise max(L_up(T_LO r_s) eta, 2 kappa_s r_s a_dn(T_LO + 2 eta/r_s)) | closed form given the tables (the second branch is the modulus of continuity at the cusp: both points lie within T_LO r_s + 2 eta of the centre) |
| range | q in [0.2, 1] (q < 0.2 or > 1 gives inf, i.e. refused / kept); any kappa_s > 0, r_s > 0; t from 1e-14 to 1e6 tabulated, beyond 1e6 the last node (m, l, a decrease there: checked on the last 30 nodes of every row) | |

Tables (`results/cluster/image_plane/point_solver/elliptical_nfw/nfw_tables.npz`, 1,376 s on 4 cores): 81 q nodes log-uniform 0.2 .. 1; 2,327 t nodes
1e-14 .. 1e6 (ratio 1.02); 721 position angles per quadrant (the profile is symmetric under x' -> -x' and y' -> -y').
Derivatives are exact autodiff (jax.hessian / jacfwd of the stable kernel), except within 1e-3 r_s of a focus, where
autodiff of N/(z^2 - e^2) loses digits (Hessian 1e-3 relative wrong at 1e-6 r_s); there 4th-order central finite
differences of the kernel (step 1e-5 r_s; agree with autodiff to 7e-6 at 1e-3 r_s) are used. Direction sup:
`pie_elliptical._dir_sup` (36 directions of 2 theta plus the proven Lipschitz margin). Safety factors, all from the
computed values (the same construction as the PIE tables): per (q, t) node exp(max adjacent log ratio over position
angle) (largest 0.026 for M, 0.0071 for L, 0.0051 for A, at q = 0.2); between t nodes exp(2 x the largest adjacent log
ratio within +-2 intervals) (local, because the far field falls like t^-3: 0.0585 per node there, 0.0198 near the
centre; a global factor would have cost 12 % everywhere); per q interval max(two rows) exp(|log ratio|) elementwise
(largest 0.0198); x1.01 overall. Monotone envelopes: reverse cumulative max over t (m, l, a_up), forward cumulative max
(a_dn). Below the first node: |alpha_u| ~ t ln(1/t) increases along every ray (checked from 1e-300 to 1e-14, below), so
a_dn(T_LO) covers [0, T_LO].

Shape of the tables (per q interval): t m(t) -> 12.3 (q 0.2) .. 3.25 (q 1) as t -> 0 (D^2 alpha ~ C(q) kappa_s / r);
l(1e-14) = 108 .. 67 kappa_s (ln growth); a_dn(1e-14) ~ 1e-12 kappa_s r_s.

Table check (`test_nfw_elliptical.py tables`, `results/cluster/image_plane/point_solver/elliptical_nfw/tables_check.json`): 320,000 random (q, t,
angle) points off the nodes, q log-uniform 0.2 .. 1 with 5 % in 1 - 1e-2 .. 1 - 1e-6 and some exactly 1, t log-uniform
1e-14 .. 1e5, 10 % within 1e-12 .. 1e-1 r_s of a focus; exact derivatives (autodiff, FD next to the foci), 36-direction
sup with its margin: **0 violations** of m, l, a_up, a_dn; smallest table / true 1.070 (M), 1.016 (L), 1.018 (a_up),
1.018 (a_dn). Below the first node (t from 1e-300 to 1e-14, 4,000 points, 200 rays of 600 points): |alpha_u| never
exceeds a_dn(1e-14) (largest ratio 0.89) and increases along every ray (0 decreases).

## 3. Property tests (0 violations required)

| test | size | result |
|---|---|---|
| bound + noise vs true interpolation error (`property`; true = the stable kernel at 196 points per triangle: a 14-per-edge barycentric grid + 60 random; error compared with eps + 2 x (kernel noise + input rounding)) | 200 random elliptical NFWs (q 0.2 .. 0.999 log-uniform, 5 % q = 1, 7 % q in 1 - 1e-3 .. 1 - 1e-5; kappa_s 0.03 .. 1, r_s 0.5 .. 200", random centres within +-30" and angles), 200,000 equilateral triangles, side 1e-4 .. 3 r_s: 30 % contain the centre, 20 % a focus, 10 % have a vertex exactly on the centre or a focus, 40 % anywhere at 1e-3 .. 10 r_s | **0 violations** (bound alone, without noise: also 0). bound / true: median 4.2, min 1.30. By kind: centre median 21 (min 1.32; C0 = 2A dominates there and is loose), focus 2.5 (1.37), vertex on centre or focus 4.3 (1.54), random 3.4 (1.30) |
| same, 5x larger (`NFWE_NPROF=250`, `property_1M.json`) | 1,000 profiles, 1,000,000 triangles (300,040 containing the centre, 189,972 a focus, 100,153 with a vertex on one) | **0 violations** (bound alone: 0). bound / true median 4.2, min 1.28 (centre 21 / 1.28, focus 2.5 / 1.37, vertex 4.5 / 1.54, random 3.3 / 1.30) |
| end-to-end, NumPy reference solver UNEDITED (`test_nfw_elliptical.py numpy_solver`; `solve_certified(LensMap(NB.stable_tracer_x(tracer)), ..., lb=NB.lens_bounds_x(lm))`, scale 0.4" galaxies / 2" cluster) vs brute-force dense Newton | 3 lenses (galaxy NFW + SIE + shear; pure NFW q 0.45 + shear; cluster NFW + SIE BCG + shear), 12 sources, 33 images with \|mu\| > 0.1 | **0 lost, 0 extra, 0 unresolved, 0 refused**; the bound families reported include `NFW: enveloped (2-D table in q and r/r_s)` |
| centre cells are kept or bounded, never wrongly discarded (`centre`; the solver's rule: keep iff dist(beta, traced cell) <= eps_T, eps_T = ratio (eps + noise + input) + delta_fp, `solver_proto.tri_distance`) | 120 lenses (random elliptical NFW + external shear, distance ratio 0.4 .. 1); 48,000 cells containing BOTH the centre and a planted root (root at the centre exactly in 6,960, else 1e-12 .. 1e-1 r_s from it; side 4 x offset .. 1 r_s) | **0 wrongly discarded**. Cells containing the centre but no root (12,000, root planted at (0.3, -0.2) r_s): 98.7 % discarded (all below 1e-3 r_s side; 90 % at 0.01 .. 0.04 r_s), i.e. C0 does shrink the centre cell away |

## 4. The centre of an elliptical NFW in the finish (`nfw_elliptical_centre.py`, `results/cluster/image_plane/point_solver/elliptical_nfw/centre.json`)

Brute force, no certified solver: damped Newton from every node of a uniform lattice (0.5" over +-60" for clusters, 0.05"
over +-5" for galaxies) plus a log-polar lattice round the NFW centre (48 angles x 140 radii, 1e-10" .. 5"), roots
merged, mu from the autodiff Jacobian of the stable kernel (a root exactly on the centre has mu = 0: kappa is infinite
there). 10 lenses: NFW by mass and Ludlow concentration (z 0.3 -> 2) M200 1e15 (kappa_s 0.175, r_s 111", q 0.69) and
5e14 (0.153, 81", q 0.52), each alone, + an offset singular SIE BCG (b 2") + shear, + a co-centred cored elliptical dPIE
BCG (core 0.3", cut 30"); galaxy-scale NFW (0.25, 8", q 0.82) and (0.12, 15", q 0.63), alone, + SIE (b 0.7") + shear,
+ a cored stellar PIE (core 0.05"). 13 sources each: beta = 0, 1e-6", 2e-3", 1.4e-2", 0.11" from the centre's source
position and 8 random.

| lens | central image (beta 1e-6" / 2e-3" / 1.4e-2" / 0.11") distance from the NFW centre and mu | det(I - D alpha), min over angle, at 1e-8 / 1e-6 / 1e-4 / 1e-3 r_s |
|---|---|---|
| cluster 1e15 alone | 1.5e-7" mu 0.030 / 9.3e-4" 0.12 / 4.9e-3" 0.20 / 0.091" 0.65 | 26 / 12.5 / 3.8 / 1.35 |
| cluster 1e15 + cored BCG | 9.1e-8" 0.0099 / 3.7e-4" 0.019 / 1.8e-3" 0.023 / 0.021" 0.029 | 84 / 58 / 36 / 24 |
| cluster 1e15 + SIE BCG | none near the NFW centre (nearest image 8.4", the SIE removes the central image) | 54 / 32 / 14 / 6.2 |
| cluster 5e14 q 0.52 alone | 2.8e-7" 0.051 / 1.6e-3" 0.27 / 5.6e-3" 0.44 / (3 images, none central) | 17 / 7.5 / 1.9 / 0.47 |
| cluster 5e14 + cored BCG | 1.2e-7" 0.013 / 4.2e-4" 0.024 / 1.8e-3" 0.028 / 0.025" 0.036 | 67 / 47 / 30 / 22 |
| galaxy 0.25/8" alone | 1.3e-7" 0.017 / 6.6e-4" 0.083 / 4.5e-3" 0.16 / 0.11" 1.23 | 63 / 32 / 11 / 4.8 |
| galaxy 0.25/8" + cored stars | 5.9e-8" 0.0039 / 2.0e-4" 0.0070 / 1.2e-3" 0.0082 / 0.011" 0.010 (random sources: 0.011 .. 0.054") | 250 / 183 / 126 / 99 |
| galaxy 0.12/15" alone | 3.1e-7" 0.11 / 4.0e-3" 1.9 / 0.021" 9.9 / (1 image) | 9.8 / 4.2 / 0.95 / 0.13 |
| galaxy 0.12/15" + cored stars | 8.0e-8" 0.0079 / 2.7e-4" 0.011 / 1.5e-3" 0.013 / 0.013" 0.015 | 122 / 99 / 79 / 63 |
| both galaxies + SIE | none (nearest 0.8 .. 2.3") | huge (the SIE's own kappa) |

What this means:
- **There is an image at an NFW centre** whenever nothing singular sits on it: the map is continuous (alpha -> 0 at the
  centre), so the image count is odd (5 or 3 or 1 here) and the extra one lies at the NFW centre. Its parity is positive
  and det A -> +inf at the centre, but only logarithmically: kappa ~ 2 kappa_s ln(r_s/r) and, a new finding, the shear
  grows logarithmically too for an elliptical NFW (the m = 2 part of kappa is degree 0, which resonates with the
  harmonic r^2 cos 2 phi: |gamma| / kappa -> 0.55 at q 0.3, 0.2 at q 0.7; measured at 1e-10 .. 1e-2 r_s), so
  |mu| = 1/det falls off slowly: 0.03 .. 0.65 for a pure NFW at 1e-7 .. 0.1" (BRIGHTER than 0.1 unless the source is
  within ~1e-3" of the centre's source position); with a cored BCG or stellar core 0.004 .. 0.05 (always below the
  mu > 0.1 threshold here); a singular SIE on the centre removes it.
- **The ball test resolves it** whenever the image is not on the centre itself: it is a regular point (kappa finite),
  and the C2 table at d = x0 - rho gives M ~ C(q) kappa_s / (x0 - rho) (t m(t) -> 3.3 .. 12.3 as t -> 0). With the NFW
  alone, the Krawczyk-type condition M rho ||A^-1|| <= 1/2 needs rho = 0.016 .. 0.5 x0 (computed for every image
  above). So a central image x0 from the centre is certified once the finish has refined to cells of order x0: fine
  for x0 >~ 1e-5" (the solver's extra local levels reach ~2e-6" from a 2e-3" final cell); a source within ~1e-6" of the
  centre's source position (x0 ~ 1e-7", as in the beta = 1e-6" rows) would leave its cell unresolved and FLAG.
- **A root exactly at the centre** (beta exactly at the centre's source position, e.g. a symmetric test problem; mu = 0
  there) cannot be certified by the ball test (M is infinite there, and C2 / C1 are refused within 1e-14 r_s) and is
  not excluded either (there is a root): it stays unresolved and FLAGS. Never silent.
- **Proven-faint does not cover an NFW centre today**: the existing class needs a zero-core SIS / SIE / dPIE nearest the
  cell. Nearly every NFW central image in a realistic model (cored BCG or stellar core) has |mu| 0.004 .. 0.05, so a
  faint class for the NFW centre would remove both the flag and the ball-test cost. It is feasible with the same
  machinery: on a cell within D of the centre, kappa >= 2 kappa_s g(D/(q r_s)) (closed form: g decreasing, xi <= r/q)
  and |gamma| <= c(q, D) kappa with c tabulated (sup over r <= t of |gamma|/kappa; < 1 for every q measured), so
  det A >= (r_j kappa_min - 1 - r_j L_rest)^2 - (r_j c kappa_max + r_j L_rest)^2 ... (to be written with the rest
  terms exactly as the existing faint class does). Not built (outside this brief).

## 4b. The Jacobian (follow-up, 2026-12-02: `scripts/cluster/image_plane/point_solver/prototype/nfw_elliptical_jac.py`, `scripts/cluster/image_plane/point_solver/test_nfw_elliptical_jac.py`)

The JAX solver differentiates the deflection with `jax.jacfwd` only (finish Newton and its final Jacobian at
`solver_certified_jax.py` 2004, 2183, 2193; the faint and core tests' `jac_rest` at 1339, 1464; the SIE table build at
390-391). It never uses `jacrev`; both were measured.

**Measured defect of the plain kernel** (`jac_measure.json`: 1,512 points, q = 0.2, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999,
0.9999, 1; reference = 4th-order differences of the HK24 closed form at 60 digits, `jac_mp`, which agrees with an
independent Keeton-integral Jacobian in mpmath to the last double digit at 40 points). Relative error max|dJ| / max|J|
of `jacfwd` of `nfw_elliptical.nfw_frame` (jacrev the same):

| distance from a focus (r_s) | 0 (exact) | 1e-16 | 1e-14 | 1e-12 | 1e-10 | 1e-8 | 1e-6 | 1e-4 | 1e-2 | 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|
| plain kernel, autodiff | 1.0 (returns J = 0) | 5.2 | 5.7e-2 | 6.2e-4 | 6.3e-6 | 1.8e-7 | 1.5e-9 | 1.4e-11 | 9.9e-14 | 1.2e-14 |
| nfw_frame_j (new) | 4.9e-16 | 6.4e-16 | 8.0e-16 | 8.0e-16 | 7.3e-16 | 9.6e-16 | 6.4e-16 | 6.4e-16 | 8.0e-16 | 8.3e-16 |

The error falls like ~1e-15 e / delta, as the coordinator predicted. A SECOND region: autodiff of the stable form is
also poor just inside its switch at xi = 0.995 (the 1/s factors): 2.7e-13 relative at xi = 0.991 ('generic' rows).
Centre (1e-12 .. 1e-3 r_s): plain 2.6e-15, new 8.2e-16. Representative lens (cluster NFW 1e15: kappa_s 0.175,
q 0.695, distance ratio 1, det A = 0.672 at the focus): plain-kernel det A wrong by 0.33 at the exact focus (mu 33 %
wrong), 0.39 at 1e-16 r_s (mu 140 %), 3.5e-3 at 1e-14, 7.2e-5 at 1e-12, 5e-7 at 1e-10, 7.6e-11 at 1e-6, 9e-15 at 1e-2;
new: <= 2.2e-16 (mu <= 3.3e-16 relative) at every distance including the focus.

**Fix (proven form, measured accuracy).** `nfw_frame_j` = the stable kernel's VALUE (bit for bit) with a
`jax.custom_jvp` whose x-derivative is, for xi < 2 (both foci for every q, the xi ~ 1 band, the centre), Keeton's
(2001) Jacobian integrals d alpha_x/dx = 2 q x^2 K0 + q J0, d alpha_y/dy = 2 q y^2 K2 + q J1, d alpha_x/dy =
d alpha_y/dx = 2 q x y K1 (J_n, K_n 1-D integrals of kappa and d kappa/d xi^2 over u in [0, 1]); they are regular at
the foci (the focus is an interior point of the homoeoid xi = e < 1, so nothing in the integrand vanishes), evaluated
by a fixed 169-node tanh-sinh rule (symmetric integer grid h = 1/20, |t| <= 4.2; g and g' in closed form with a 48-term
series for |1 - xi^2| < 0.3). Beyond xi = 2: autodiff of the closed form (no focus, no switch there). The derivative in
q is autodiff of the closed form (finite everywhere; NOT accurate next to a focus; model gradients in q are not part
of any certificate). Within 1e-80 r_s of the centre (D alpha is infinite there) the rule returns the Jacobian at
1e-80 r_s on the x' axis: |mu| ~ 1e-4 .. 1e-5 (true 0), a convention a certificate must not use (C2 / ball are
infinite within 1e-14 r_s). `nfw_defl_j(c, q, phi, ks, rs, X)` = `nfw_defl` with this Jacobian.

Transforms (`jac_transforms.json`): jit + vmap of jacfwd and jacrev at the two exact foci, the exact centre, 1e-13 from
a focus, 1e-200 from the centre, a generic and a far point: all finite, jacfwd = jacrev to 1.1e-16; jax.grad of
sum(det A) w.r.t. centre, q, angle, kappa_s, r_s: finite; position Hessian through the rule: finite. The plain kernel
also gained (values unchanged, bit for bit on all 1,054 deflection points): an underflow-safe |z| below 1e-145 r_s
(it returned NaN derivatives at 1e-200) and a finite d e/dq at q = 1 (jacfwd of the rule was NaN at q = 1 before).

**Property test (0 violations required):** 200,000 random points (two seeds), 40 % within 1e-16 .. 1e-1 r_s of a focus
(2 % at the exact floating-point focus), 20 % at the centre (1e-14 .. 1e-2 r_s, a tenth at 1e-79 .. 1e-14), 20 % with
q in 1 - 1e-2 .. 1 - 1e-7 (r 0.01 e .. 10 e and next to their foci), 20 % generic (1e-3 .. 1e3 r_s); stated accuracy
|dJ|_max <= 16 eps max(1, |J|_max): **0 violations** for jacfwd and for jacrev; largest 10.4 eps (centre), focus 9.6,
exact focus 8.9, generic 9.5, q -> 1 5.1, median 0.4 .. 0.85 eps. The plain kernel violates it at 48,800 of the
200,000 points (99 % of the focus points, every exact focus, 0.25 % of generic points near xi = 0.99).

Values unchanged: the 1,054 deflection points re-evaluated against their stored mpmath references give bit-identical
errors (NumPy, JAX, and nfw_frame_j = the JAX kernel exactly; `jac_recheck_values.json`). `numpy_solver` re-run: 12 problems, 0 lost, 0 extra, 0 unresolved, 0 refused, the same certified and brute-force image counts in every
problem as before. The brute-force reference's own root positions and mu (JAX dense Newton with the PLAIN kernel's
autodiff; not part of the solver) moved by <= 2e-14 relative (largest: mu -10.094212552430275 -> -10.094212552430433),
which I attribute to the run's 2-core XLA configuration (the kernel values are bit-identical and the plain kernel's
derivative graph changed only below 1e-145 r_s); not verified by re-running on 4 cores (core limit).

## 5. Wiring plan (a registration; nothing below has been applied)

Family name `nfwe`, stacked parameters `{"c" (n,2), "q", "phi", "ks", "rs"}` (built by `nfw_elliptical.params_of`),
deflection `nfw_elliptical.nfw_defl`, bounds `nfw_elliptical_bounds.NfweBounds` (same method names and shapes as
`pie_elliptical.PieBounds`, plus `A_bound`). Classes: `NFW`, `NFWMCRLudlow`, `NFWMCRScatterLudlow` (the MCR classes set
`kappa_s`, `scale_radius` themselves, so `params_of` is the adapter). `NFWSph` stays on the spherical family; an
elliptical class with ell_comps = (0, 0) can go to either (the kernel is exact at q = 1).

`scripts/cluster/image_plane/point_solver/prototype/solver_certified_jax.py` (line numbers at the current file, 2,257 lines):

| line(s) | site | change |
|---|---|---|
| 135-144 | `FAMILY_OF`, `EDPIE_CLASSES` | `NFWE_CLASSES = ("NFW", "NFWMCRLudlow", "NFWMCRScatterLudlow")`; `FAMILY_OF.update({n: "nfwe" for n in NFWE_CLASSES})`; also map `NFWMCRDuffySph`, `NFWVirialMassConcSph`, `NFWMCRScatterLudlowSph` to `"nfw"` (spherical adapters, same attributes). `FAMILIES` unchanged (nfwe is optional, like pie). |
| 197-246 | `defl_B_parts` | after the pie block (243-246): `p = params.get("nfwe")`; if present, `out["nfwe"] = NJ.nfw_defl_j(p["c"], p["q"], p["phi"], p["ks"], p["rs"], X)` (`import nfw_elliptical_jac as NJ`). MUST be `nfw_defl_j`, not `NE.nfw_defl`: every `jax.jacfwd` in the finish (2004, 2183, 2193) and in the faint / core tests (1339, 1464) then gets the 16-ulp Jacobian; with `NE.nfw_defl` the Jacobian is wrong by up to 100 % at a focus. Values are identical, and the custom rule costs nothing on value-only paths (search, lattice). |
| 278-304 | `structure_of` | count `counts["nfwe"]`; refuse inner_slope != 1, q < 0.2 (`NB.Q_MIN`), and (like pie, line 297) a profile whose `NB.NOISE_FACTOR * EPS * ks * rs * 2.0 > NOISE_CAP`. |
| 307-351 | `params_from_profiles` | `fam` (310) gets `"nfwe"`; after 350: `out["nfwe"] = {...}` from `NE.params_of` (concrete parameters, as pie), only when the model has one (older pytrees unchanged). |
| 537-547 | `Bounds.__init__`, `pie` property | `self._nfwe = None`; property `nfwe` returning `NB.NfweBounds()` (tables load from `results/cluster/image_plane/point_solver/elliptical_nfw/nfw_tables.npz`). |
| 559-575 | `A_max_sum` | `+ jnp.sum(self.nfwe.CA(p))` (feeds `delta_fp`). |
| 596-639 | `input_noise_ball` | `tot += self.nfwe.noise_input(p, d, xa + |c| + rho).sum(0)` (NOT `L_up * w`: L_up is inf within T_LO r_s; `noise_input` has the finite centre branch). |
| 641-692 | `M_ball` | `tot += keep_("nfwe", self.nfwe.M_up(p, dist(p["c"]))).sum(0)` (inf if the ball reaches T_LO r_s of the centre: correct, the ball test then fails there). |
| 694-838 | `eps_parts` | block like the pie one at 800-834 without the pair logic: `d, D, rv = geom(p["c"])`; `e = self.nfwe.eps(p, d, D, R, s)`; `nz = self.nfwe.noise(p)[:, None] + self.nfwe.noise_input(p, d, 2 |c| + D)`; `add_rest("nfwe", e, nz)`. |
| 840-845 | `_empty` | `"nfwe": {"c": z2, "q": z1, "phi": z1, "ks": z1, "rs": z1}`. |
| 848-873 | `domain_ok` | `nfwe`: finite, ks > 0, rs > 0, 0.2 <= q <= 1. |
| 880 | NumPy-mode `bdata` | nothing (nfwe has no per-profile bdata). |
| 1281, 1366-1501 | faint classes, core tests | nothing: an NFW is regular, so it is never a member-centre / zero-core / cored candidate; it enters every "rest" term through `eps_parts`, `M_ball`, `defl_B_parts` (the faint test's autodiff Jacobian) and `A_max_sum`. |
| 1993 | finish point noise `n_profiles * NOISE_CAP` | valid once `structure_of` enforces the cap above. |

Jacobian rules for the wiring (from section 4b): (1) use `nfw_defl_j` (above), nothing else is needed for Newton, the
ball test's A^-1 and residual, mu and the faint test: the Jacobian error is <= 16 eps max(1, |J|) kappa_s, below the
solver's existing Jacobian round-off allowance for the other families; no J_err term and no exclusion radius round the
foci. (2) A Newton point within T_LO r_s = 1e-14 r_s of an NFW CENTRE cannot be certified (C2 / ball infinite there;
inside 1e-80 r_s the Jacobian is a convention): it must stay unresolved / flagged, which the existing `M_ball` = inf
already does once `M_ball` includes nfwe; its reported mu is not certified. (3) Do not differentiate nfwe w.r.t. q for
anything certified (q-derivatives near a focus are plain autodiff).

Backend A (library tracer) must keep refusing elliptical NFWs (the library is wrong by up to 238 x |alpha| next to its
foci); backend B only, as for the elliptical dPIE.

NumPy reference (`solver_certified.solve_certified(..., lb=...)`): no edit to `solver_certified.py`. The runners that
build `lb` (`run_elliptical_sets.py` 96-97, `run_phase6.py` 474-475, `run_phase7.py` 79-80) replace
`BE.stable_lensmap` / `BE.lens_bounds_e` by `LensMap(NB.stable_tracer_x(lm.raw_tracer), ...)` / `NB.lens_bounds_x`
(the elliptical dPIE handling is included). The nfwe bound has kind `"nfwe"`, so `solver_certified` treats it like the
pie pieces (generic group, its own noise includes the input rounding, no repair, not a cut-test candidate); I checked the
`kind` / `family` branches at lines 108-140, 195, 257-283, 380, 543-576.

## 6. Inventory headline (`scripts/cluster/image_plane/point_solver/coverage_inventory.py`, `results/cluster/image_plane/point_solver/coverage_inventory.md`)

70 mass-profile classes are exported by `autogalaxy.mp` at 5e532c7a; 9 are covered today (IsothermalSph, Isothermal,
dPIEMassB0Sph, dPIEMassSph, NFWSph, NFWMCRLudlowSph, ExternalShear, dPIEMass, dPIEMassB0). The cluster workspace scripts
use 7 classes: IsothermalSph, NFW, NFWMCRLudlowSph, dPIEMass, dPIEMassB0, dPIEMassB0Sph, dPIEMassSph, so **every
cluster class is covered once `nfwe` is wired**. Grouped by what a bound needs:
- this work, after wiring: NFW, NFWMCRLudlow, NFWMCRScatterLudlow;
- adapters only: NFWMCRDuffySph, NFWVirialMassConcSph, NFWMCRScatterLudlowSph (spherical NFW); PIEMass, IsothermalCore,
  IsothermalCoreSph, Chameleon, ChameleonSph (PIE pieces; conventions to check); dPIEPotentialSph; SMBH, SMBHBinary;
- trivial closed-form families: MassSheet (linear, exact), ExternalPotential (cubic potential: constant D^2 alpha),
  PointMass (M = 2 b^2/r^3, needs a cut test at its centre);
- new tables on existing machinery: the power laws (PowerLaw, PowerLawSph, PowerLawIntermediate, PowerLawMultipole;
  alpha is homogeneous, so only an angular (q, slope) table, as the SIE): **the highest-value gap, 45 galaxy-scale
  scripts use PowerLaw**; Gaussian (the building block for SersicCore, GaussianGradient and every MGE-evaluated class:
  gNFW x 5, cNFW x 3 elliptical); the CSE pieces for the Sersic family (7 classes; certifies the CSE model, which is
  itself a fit); spherical radial tables (NFWTruncated x 4, cNFWSph x 3, YangSIDM x 2; Kaplinghat x 2 is an
  interpolated ODE table with kinks, low priority); PowerLawCore / PowerLawBroken (quadrature / series kernels);
- not feasible as a certificate: InputDeflections, InputPotential, GaussianRandomField (interpolated input).

## Surprises

1. The library's NFW focal defect is far larger than recorded in phase 5: at 1e-10 .. 1e-12 r_s from a focus it is
   wrong by up to 238 x |alpha| (71 kappa_s r_s), and at the exact focus it returns NaN for half the axis ratios and
   finite garbage for the rest. A second, small defect: as q -> 1 the HK24 prefactor amplifies round-off at the centre
   (2.5e-11 relative at q = 0.99999). The stable form has neither and is exact at q = 1 (it is then the spherical
   cancellation-free h(x)), so the elliptical and spherical NFW could share one kernel.
2. The shear of an elliptical NFW diverges logarithmically at the centre (resonant m = 2 term), not just kappa; |gamma|
   stays below kappa (ratio 0.2 .. 0.55), so det A still goes to +inf. Any NFW faint class must bound |gamma|/kappa,
   not |gamma|.
3. Autodiff of the stable kernel is not accurate next to a focus (Hessian 1e-3 relative wrong at 1e-6 r_s; the
   Jacobian 100 % wrong AT the focus, where autodiff through the double `where` returns 0): the value is round-off
   accurate, but differentiating N/(z^2 - e^2) is not (Jacobian error ~1e-15 e / delta). My first report called the
   Jacobian "fine" on the strength of 6e-10 at 1e-6 r_s; that was wrong for points closer to a focus. FIXED for the
   Jacobian by `nfw_frame_j` (section 4b); the tables use finite differences within 1e-3 r_s of a focus.
4. A pure elliptical NFW's central image is often BRIGHTER than |mu| = 0.1 (up to 0.65 for the clusters, 9.9 for a
   low-kappa_s galaxy halo near its radial caustic): it is a real image the solver must certify, not a curiosity.
5. The library's CSE route is wrong by 63 % below 0.005 r_s (its fit range starts there).
6. The first table build crashed on a read-only array after 10 rows (fixed), and the between-node safety factor had to
   become local: the far field falls as t^-3, which with a global factor costs 12 % everywhere.

## Not done or not proven

- Jacobian (section 4b): accuracy is measured (16-eps statement, 200,000 points, max 10.4 eps), not proved; the
  tanh-sinh rule's error is not bounded analytically. Its second derivatives (position Hessian through the rule) are
  finite but not accuracy-tested; the tables keep their own finite-difference treatment near the foci. d/dq near a
  focus is plain autodiff (finite, inaccurate). Within 1e-80 r_s of the centre the Jacobian is a convention.
- Not wired into either solver (by instruction); the wiring plan above is a registration. The JAX path has therefore
  not been run with `nfwe` (only the NumPy reference, end to end, without edits, through `lb=`).
- The tables are sampled maxima with safety factors (as every non-SIS family before), not interval arithmetic. Below
  t = 1e-14 the C0 bound rests on |alpha| increasing along rays (checked to 1e-300, not proved); beyond t = 1e6 on
  m, l, a decreasing (checked on the last 30 nodes of every row).
- The noise factor 64 eps kappa_s r_s a_max(q) is measured (largest use 0.44 of it on 1,054 reference points), not
  derived.
- No proven-faint class for the NFW centre (design in section 4); roots within ~1e-6" of an NFW centre, or exactly on
  it, flag.
- q < 0.2 is refused (the library allows any eps < 1); no tables there.
- `NFWSph` stays on the existing spherical family; the stable kernel could replace it (exact at q = 1) but that would
  change phase-4..7 results, so I did not propose it for this step.
- Wall time: kernel cost vs the library HK24 was not measured (other worker's timing block). The kernel evaluates two
  branches (both are computed and one selected, for JAX), roughly twice the arithmetic of HK24.

## Phase 8 correction (2026-12-02)

`NfweBounds.noise_input` and `NfwePieceBound.noise` returned INF on every cell holding an NFW centre (the cusp branch called
`L_up(T_LO r_s)`, which rounds below T_LO for some r_s). Sound but such a cell could never be excluded; found by the phase-8
validation and fixed (table rows read directly). Details: `results/cluster/image_plane/point_solver/phase8_summary.md` section 4.
