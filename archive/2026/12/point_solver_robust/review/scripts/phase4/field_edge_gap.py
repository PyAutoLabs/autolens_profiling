"""Counterexample attempt: an image inside the field box but in no step-0 lattice triangle (the band along the
y = +-size/2 edges, see lattice_coverage.py). Galaxy field (size 7", scale 0.4") and cluster field (size 100", 2").

Lens: SIE + shear (galaxy), and a cored dPIE host + shear (cluster). Plant theta in an uncovered spot, beta = beta(theta),
run the phase-4 configuration, and report whether the planted image (|mu| > 0.1, inside the box) is returned and
whether the problem is flagged.
"""
import numpy as np

from common import SJ, solver, solve, params_of, beta_of, absdet, flagged, images
from lattice_coverage import in_any
import autolens as al

rng = np.random.default_rng(7)
cases = [
    ({"origin": [0.0, 0.0], "size": 7.0}, 0.4,
     [al.mp.Isothermal(centre=(0.05, -0.1), einstein_radius=1.6, ell_comps=(0.1, -0.05)),
      al.mp.ExternalShear(gamma_1=0.03, gamma_2=-0.02)]),
    ({"origin": [0.0, 0.0], "size": 100.0}, 2.0,
     [al.mp.dPIEMassB0Sph(centre=(0.3, -0.2), ra=3.0, rs=150.0, b0=20.0),
      al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.02)]),
]
for fld, scale, profs in cases:
    cj = solver(fld, scale)
    V = cj.V0_np
    h = fld["size"] / 2
    P = np.stack([rng.uniform(h - 0.3 * scale, h, 4000) * rng.choice([-1, 1], 4000), rng.uniform(-0.6 * h, 0.6 * h, 4000)], 1)
    U = P[~in_any(V, P)]
    params = params_of(profs)
    thetas = U[:12]
    betas = beta_of(params, thetas, 1.0)
    mu = 1.0 / absdet(params, thetas, 1.0)
    out = solve(cj, profs, betas, np.ones(len(betas)))
    n_lost_silent = 0
    for j, (th, b, m) in enumerate(zip(thetas, betas, mu)):
        im = images(out, j)
        d = np.hypot(*(im - th).T).min() if len(im) else np.inf
        lost = d > 0.01
        fl = flagged(out, j)
        n_lost_silent += int(lost and not fl and abs(m) > 0.1)
        print(f"size {fld['size']:5.0f}: planted theta ({th[0]:+.4f}, {th[1]:+.4f}) depth from edge {h - abs(th[0]):.3f}\" mu {m:+.3f} "
              f"-> returned {len(im)} images, nearest {d:.2e}\"  {'LOST' if lost else 'found'}  flagged={fl} "
              f"(overflow {bool(out['overflow'][j])}, unresolved {int(out['n_unresolved'][j])})")
    print(f"  silent losses of in-field |mu|>0.1 images: {n_lost_silent} / {len(thetas)}")
