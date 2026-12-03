"""Does the step-0 lattice (solver_certified_jax.lattice) cover the whole field box the scoring calls "in field"?
Are its triangles equilateral (eps_parts and cut_exclude assume circumradius R = s / sqrt 3)?

For each distinct field in the truth files: lattice triangles, edge-length spread, and the fraction of a dense set of
points in the box (and on its boundary) that lie in no lattice triangle.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import solver_certified_jax as SJ  # noqa: E402

START = {"galaxy": 0.4, "cluster": 2.0}


def in_any(V, P, tol=0.0):
    a, b, c = V[:, 0], V[:, 1], V[:, 2]

    def cr(u, v, p):
        return (v[None, :, 0] - u[None, :, 0]) * (p[:, None, 1] - u[None, :, 1]) - (v[None, :, 1] - u[None, :, 1]) * (p[:, None, 0] - u[None, :, 0])
    out = np.zeros(len(P), bool)
    for i in range(0, len(P), 2000):
        p = P[i:i + 2000]
        s1, s2, s3 = cr(a, b, p), cr(b, c, p), cr(c, a, p)
        ins = ((s1 >= -tol) & (s2 >= -tol) & (s3 >= -tol)) | ((s1 <= tol) & (s2 <= tol) & (s3 <= tol))
        out[i:i + 2000] = ins.any(1)
    return out


if __name__ == "__main__":
    fields = {}
    for f in sorted((ROOT / "results" / "truth").glob("*.json")):
        t = json.loads(f.read_text())
        for k, rec in t.get("problems", {}).items():
            fl = rec.get("field")
            sc = rec.get("meta", {}).get("scale")
            if fl is None or sc is None:
                continue
            key = (tuple(fl["origin"]), fl["size"], sc)
            fields.setdefault(key, []).append(f.stem)
    for (orig, size, sc), cases in fields.items():
        fld = {"origin": list(orig), "size": size}
        verts, idx, V, side = SJ.lattice(fld, START[sc])
        e = np.stack([np.hypot(*(V[:, i] - V[:, (i + 1) % 3]).T) for i in range(3)], 1)
        rng = np.random.default_rng(0)
        h = 0.5 * size
        P = np.asarray(orig) + rng.uniform(-h, h, (20000, 2))
        t_ = np.linspace(-h, h, 2001)
        edge = np.concatenate([np.stack([np.full_like(t_, s * h), t_], 1) for s in (-1, 1)] +
                              [np.stack([t_, np.full_like(t_, s * h)], 1) for s in (-1, 1)]) + np.asarray(orig)
        cov = in_any(V, P)
        cove = in_any(V, edge)
        lo = V.reshape(-1, 2).min(0) - np.asarray(orig)
        hi = V.reshape(-1, 2).max(0) - np.asarray(orig)
        print(f"field origin {orig} size {size} scale {sc} ({sorted(set(cases))[:4]}...): {len(V)} tris side {side:.4f}; "
              f"edge len rel spread {(e.max() - e.min()) / side:.2e}; lattice extent y [{lo[0]:.2f},{hi[0]:.2f}] x [{lo[1]:.2f},{hi[1]:.2f}] "
              f"vs half {h}; uncovered interior pts {int((~cov).sum())}/20000, uncovered boundary pts {int((~cove).sum())}/{len(edge)}")
