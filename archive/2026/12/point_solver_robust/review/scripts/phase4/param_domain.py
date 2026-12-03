"""Parameter-domain attack. The JAX solver takes stacked parameters with no domain check (structure_of only refuses
unknown classes and NFW inner_slope != 1). The NumPy bounds.py refuses a dPIE unless 0 <= ra < rs and b0 > 0.
Here: a dPIE member with ra > rs (a physical, positive-mass profile in the library: both K and the PIE difference flip
sign), which makes the JAX cored-dPIE eps K (e(ra) + e(rs)) negative; and, for completeness, a negative-amplitude SIS.

Truth: brute-force Newton from a dense lattice around the member (common.all_roots). Reports images with
|mu| > 0.1 that the phase-4 configuration misses, and whether the problem is flagged.
"""
import numpy as np

import autolens as al
from common import SJ, solver, solve, params_of, beta_of, absdet, flagged, images, all_roots, tables

rng = np.random.default_rng(11)
fld, scale = {"origin": [0.0, 0.0], "size": 100.0}, 2.0
cj = solver(fld, scale)
host = [al.mp.dPIEMassB0Sph(centre=(0.3, -0.2), ra=3.0, rs=150.0, b0=20.0), al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.02)]
mc = np.array([14.0, 9.0])
variants = {
    "dPIE member ra 0.6 > rs 0.3, b0 1.0": al.mp.dPIEMassB0Sph(centre=tuple(mc), ra=0.6, rs=0.3, b0=1.0),
    "dPIE member ra 0.3 < rs 0.6, b0 1.0 (control)": al.mp.dPIEMassB0Sph(centre=tuple(mc), ra=0.3, rs=0.6, b0=1.0),
}
B = SJ.Bounds(tables(), mode="jax", repaired=True)
for name, mem in variants.items():
    profs = host + [mem]
    params = params_of(profs)
    # library vs backend-B deflection of the member (is the profile physical?)
    pts = mc + np.array([[0.2, 0.1], [0.5, -0.4], [1.5, 0.3]])
    lib = np.asarray(mem.deflections_yx_2d_from(grid=al.Grid2DIrregular(pts)))
    import jax.numpy as jnp
    pB = SJ.params_from_profiles([mem], xp=np)
    bB = np.asarray(SJ.defl_B({k: {kk: jnp.asarray(vv) for kk, vv in v.items()} for k, v in pB.items()}, jnp.asarray(pts)))
    radial = ((lib * (pts - mc)).sum(1) > 0)
    # eps of the member alone over a small triangle 1" from its centre
    g = jnp.asarray((mc + np.array([1.0, 0.0]))[None])
    s = 0.1
    Vt = g[:, None] + (s / np.sqrt(3)) * jnp.asarray(np.stack([[np.sin(t), np.cos(t)] for t in (0, 2.094, 4.189)])[None])
    tot, nz = B.eps_parts(pB_j := {k: {kk: jnp.asarray(vv) for kk, vv in v.items()} for k, v in pB.items()}, {}, g, Vt, s)
    print(f"{name}: library deflection points outward {radial.tolist()}, |lib - B| {np.abs(lib - bB).max():.1e}; "
          f"member eps on a 0.1\" cell 1\" away = {float(tot[0]):+.3e}")
    # sources: random betas near the member's caustic region -> images around the member
    th = mc + rng.normal(0, 0.8, (24, 2))
    betas = beta_of(params, th, 1.0)
    out = solve(cj, profs, betas, np.ones(len(betas)))
    tot_lost = tot_silent = tot_img = 0
    for j, b in enumerate(betas):
        roots = all_roots(params, b, 1.0, (mc[0] - 4, mc[0] + 4, mc[1] - 4, mc[1] + 4), h=0.02)
        bright = [x for x, m in roots if abs(m) > 0.1]
        im = images(out, j)
        lost = [x for x in bright if (np.hypot(*(im - x).T).min() if len(im) else np.inf) > 0.01]
        tot_img += len(bright)
        tot_lost += len(lost)
        tot_silent += len(lost) if not flagged(out, j) else 0
    print(f"   24 sources: {tot_img} images |mu|>0.1 within 4\" of the member (brute force); lost {tot_lost}, SILENT {tot_silent}")
