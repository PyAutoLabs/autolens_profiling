"""
Counter-example to the oracle (_oracle.py) as tier-1 "truth".

Lens: the oracle's own calibration host (Isothermal b=1.6 + ExternalShear 0.1, the
analytic quad) plus ONE small singular isothermal member (IsothermalSph, b_m), placed
next to one host image. A small zero-core member beside an image is exactly the
cluster situation (Pandora's 188 scaling members are zero-core dPIE).

The oracle is run as the sweep runs it (box +-3", h = 0.1" as for `simple`, and 0.2" as
for A2744), with its h/2 stability pass. "Truth" is the same oracle machinery on a
small box around the member at h = 0.002" (50x finer than the member's Einstein
radius), plus the coarse roots elsewhere.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/jammy/Code/PyAutoLabs/lens/autolens_profiling/scripts/cluster/image_plane")
import _oracle  # noqa: E402
import autolens as al  # noqa: E402


def tracer(member_centre=None, b_m=0.0):
    g = {"mass": al.mp.Isothermal(centre=(0.0, 0.0), einstein_radius=1.6, ell_comps=(0.0, 0.0)),
         "shear": al.mp.ExternalShear(gamma_1=0.1, gamma_2=0.0)}
    gals = [al.Galaxy(redshift=0.5, **g)]
    if member_centre is not None:
        gals.append(al.Galaxy(redshift=0.5, mass=al.mp.IsothermalSph(centre=tuple(member_centre), einstein_radius=b_m)))
    return al.Tracer(galaxies=gals + [al.Galaxy(redshift=1.0)])


def accepted(res):
    return [r for r in res["roots"] if r["accepted"]]


def show(tag, roots):
    print(f"  {tag}: {len(roots)} roots, parity sum {sum(r['parity'] for r in roots)}")
    for r in sorted(roots, key=lambda r: r["position"]):
        print(f"     ({r['position'][0]:+.5f}, {r['position'][1]:+.5f})  mu={r['magnification']:+8.3f}")


def main():
    beta = np.array([0.05, 0.03])
    box = (-3.0, 3.0, -3.0, 3.0)
    host = _oracle.LensEquation(tracer())
    h0 = _oracle.solve(host, 1, beta, box, 0.05)
    show("host only, h=0.05", accepted(h0))
    # Put the member beside the host image with the largest |mu| on the +y axis side.
    img = max(accepted(h0), key=lambda r: r["magnification"])["position"]  # a minimum (+ parity)
    for b_m, offset in ((0.03, (0.003, 0.002)), (0.01, (0.001, 0.0007)), (0.003, (0.0003, 0.0002))):
        centre = np.array(img) + np.array(offset)
        eq = _oracle.LensEquation(tracer(centre, b_m))
        print(f"\nmember IsothermalSph b_m={b_m} at {centre.round(4).tolist()} (host image at {np.round(img, 4).tolist()})")
        for h in (0.1, 0.2):
            t0 = time.time()
            res = _oracle.solve(eq, 1, beta, box, h)
            show(f"oracle h={h} (stable={res['stability']['stable']}, {time.time() - t0:.1f}s)", accepted(res))
        # truth near the member: same machinery, local box, h = 0.002
        lb = (centre[0] - 0.3, centre[0] + 0.3, centre[1] - 0.3, centre[1] + 0.3)
        loc = _oracle.solve(eq, 1, beta, lb, 0.002)
        near = [r for r in accepted(loc) if abs(r["position"][0] - centre[0]) < 0.25 and abs(r["position"][1] - centre[1]) < 0.25]
        show(f"truth within 0.25\" of the member (oracle, local box, h=0.002, stable={loc['stability']['stable']})", near)


if __name__ == "__main__":
    main()
