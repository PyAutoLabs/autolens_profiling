"""Library-only reproduction: elliptical dPIE and elliptical NFW deflections at their removable singular points."""
import numpy as np
import autogalaxy as ag

def defl(p, pts):
    return np.asarray(p.deflections_yx_2d_from(grid=ag.Grid2DIrregular([tuple(q) for q in pts])))

print("== elliptical dPIE (dPIEMassB0), ell_comps (0, 1/3), ra 0.5, rs 10, b0 1 ==")
for ra, rs, tag in [(0.5, 10.0, "cored"), (0.0, 10.0, "zero core")]:
    p = ag.mp.dPIEMassB0(centre=(0.0, 0.0), ell_comps=(0.0, 1.0 / 3.0), ra=ra, rs=rs, b0=1.0)
    eps = 1.0 / 3.0
    for c, name in [(ra, "ra"), (rs, "rs")]:
        if c == 0.0:
            continue
        y0 = 2.0 * c * np.sqrt(eps)
        for axis in ("y", "x"):
            base = np.array([y0, 0.0]) if axis == "y" else np.array([0.0, y0])
            at = defl(p, [base])[0]
            near = {d: defl(p, [base + (np.array([d, 0.0]) if axis == "y" else np.array([0.0, d]))])[0] for d in (1e-12, 1e-9, 1e-6, 1e-3)}
            print(f"  {tag}: point on the {axis} axis at 2 {name} sqrt(eps) = {y0:.16g}: returns {at}; "
                  + "; ".join(f"+{d:g}: {v}" for d, v in near.items()))
    print(f"  {tag}: at the centre (0, 0): returns {defl(p, [(0.0, 0.0)])[0]}; at (1e-6, 0): {defl(p, [(1e-6, 0.0)])[0]}")

print("== elliptical NFW, kappa_s 0.2, scale_radius 3 ==")
for e in (0.25, 0.5):
    p = ag.mp.NFW(centre=(0.0, 0.0), ell_comps=(0.0, e), kappa_s=0.2, scale_radius=3.0)
    f = 2.0 * np.sqrt(e) / (1.0 + e) * 3.0
    for axis in ("x", "y"):
        base = np.array([0.0, f]) if axis == "x" else np.array([f, 0.0])
        step = (lambda d: np.array([0.0, d])) if axis == "x" else (lambda d: np.array([d, 0.0]))
        at = defl(p, [base])[0]
        near = {d: defl(p, [base + step(d)])[0] for d in (1e-12, 1e-9, 1e-6, 1e-3, -1e-3)}
        print(f"  e {e}: point on the {axis} axis at e_hk r_s = {f:.16g}: returns {at}; " + "; ".join(f"{d:+g}: {v}" for d, v in near.items()))
