"""review2: validate my closed-form reference against my Keeton integrals and against the library NFW."""

import sys, math
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1])
)  # harness (autolens_profiling)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import _paths  # noqa: E402,F401  (prototype/ on sys.path)
import mpmath as mp
import r2_ref as R
import nfw_elliptical as NE

pts = [
    (0.2, 0.9798, 1e-7),
    (0.2, 0.5, 0.3),
    (0.2, 3.0, -2.0),
    (0.5, 1e-6, 2e-6),
    (0.97, 0.24, 0.001),
    (0.6, 0.8 + 1e-4, 1e-5),
    (0.2, 0.995, 0.0),
    (0.2, 1.2, 0.05),
    (0.999, 1e3, 7e2),
]
for q, x, y in pts:
    a = R.closed_alpha(x, y, q)
    b = R.keeton_alpha(x, y, q)
    k = NE.nfw_frame(np.array(x), np.array(y), np.array(q), xp=np)
    print(
        f"q {q} ({x},{y}): closed-keeton {float(abs(a[0] - b[0])):.2e} {float(abs(a[1] - b[1])):.2e}; "
        f"kernel-closed {abs(float(k[0]) - float(a[0])):.2e} {abs(float(k[1]) - float(a[1])):.2e}  |a| {float(mp.hypot(*a)):.4g}"
    )

# library comparison at generic points (frame: ell_comps (0, eps) -> angle 0?)
import autogalaxy as ag

for q in (0.3, 0.7):
    eps = (1 - q) / (1 + q)
    p = ag.mp.NFW(centre=(0.0, 0.0), ell_comps=(0.0, eps), kappa_s=1.0, scale_radius=1.0)
    print("params_of", NE.params_of(p))
    for x, y in ((0.4, 0.7), (2.0, -1.3), (0.1, 0.05)):
        d = np.asarray(
            p.deflections_yx_2d_from(grid=ag.Grid2DIrregular(values=[(y, x)]), xp=np)
        ).reshape(-1)
        a = R.keeton_alpha(x, y, q)
        print(
            f"  lib q {q} ({x},{y}) lib(y,x) {d}  keeton(y,x) ({float(a[1]):.15g}, {float(a[0]):.15g})"
        )
