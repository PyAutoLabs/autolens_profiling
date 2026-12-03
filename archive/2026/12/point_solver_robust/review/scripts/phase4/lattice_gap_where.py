"""Where are the field points that lie in no step-0 lattice triangle? (galaxy field, size 7, scale 0.4)"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(Path(__file__).parent))
import solver_certified_jax as SJ  # noqa
from lattice_coverage import in_any  # noqa
for fld, sc in (({"origin": [0.0, 0.0], "size": 7.0}, 0.4), ({"origin": [0.0, 0.0], "size": 100.0}, 2.0)):
    verts, idx, V, side = SJ.lattice(fld, sc)
    h = fld["size"] / 2
    rng = np.random.default_rng(1)
    P = rng.uniform(-h, h, (40000, 2))
    cov = in_any(V, P)
    U = P[~cov]
    print(f"size {fld['size']} side {side}: uncovered {len(U)}/40000; |y| min {np.abs(U[:,0]).min():.3f} max {np.abs(U[:,0]).max():.3f}; "
          f"|x| min {np.abs(U[:,1]).min():.3f} max {np.abs(U[:,1]).max():.3f}")
    ys = np.unique(np.round(verts[:, 0], 6)); print("  vertex rows y: first", ys[:3], "last", ys[-3:], "row spacing", np.diff(ys)[:2])
    # depth of the uncovered band from the box edge
    dy = h - np.abs(U[:, 0]); dx = h - np.abs(U[:, 1])
    print("  uncovered depth from nearest box edge: max", float(np.minimum(dy, dx).max()), " (side*sqrt3/2 =", side*np.sqrt(3)/2, ")")
