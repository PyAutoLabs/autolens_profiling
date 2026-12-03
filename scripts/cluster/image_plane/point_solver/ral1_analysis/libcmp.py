# Compare the ral1 lattice oracle (library tracer at PyAutoGalaxy 67fcc7fc) with the stored truth:
# accepted roots with |mu| > 0.1 inside the field, matched one-to-one within 1e-6".
import os as _os, sys as _sys, pathlib as _pl  # noqa: E401  (autolens_profiling: paths from _paths.py)

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402

R1 = _os.environ.get(
    "PSR_RAL1_OUT", str(_paths.RESULTS / "ral1")
)  # ral1 output (val/, libtruth/, stabletruth/)
TRUTH, RESULTS = str(_paths.TRUTH), str(_paths.RESULTS)
import json, glob, os, collections
import numpy as np


def roots(p):
    f = p["field"]
    o = f["origin"]
    h = f["size"] / 2
    out = []
    for r in p["roots"]:
        if not r.get("accepted") or abs(r["magnification"]) <= 0.1:
            continue
        y, x = r["position"]
        if abs(y - o[0]) <= h and abs(x - o[1]) <= h:
            out.append((y, x))
    return np.array(out).reshape(-1, 2)


agg = collections.defaultdict(
    lambda: [0, 0, 0, 0, 0, 0.0]
)  # problems, old roots, new roots, missing, extra, max shift
for kind in ("libtruth", "stabletruth"):
    for f in sorted(glob.glob(f"{R1}/{kind}/*.json")):
        new = json.load(open(f))
        s = new.get("ral1", {}).get("set") or os.path.basename(f).split("__")[0]
        old_f = f"{TRUTH}/{s}.json"
        a = agg[(kind, s)]
        old = json.load(open(old_f))["problems"] if os.path.exists(old_f) else {}
        for lab, p in new["problems"].items():
            rn = roots(p)
            a[0] += 1
            a[2] += len(rn)
            if lab not in old:
                continue
            ro = roots(old[lab])
            a[1] += len(ro)
            if len(ro) and len(rn):
                d = np.hypot(*(ro[:, None, :] - rn[None, :, :]).transpose(2, 0, 1))
                a[3] += int((d.min(1) > 1e-6).sum())
                a[4] += int((d.min(0) > 1e-6).sum())
                m = d.min(1)
                m = m[m <= 1e-6]
                a[5] = max(a[5], float(m.max()) if len(m) else 0.0)
            else:
                a[3] += len(ro)
                a[4] += len(rn)
print("kind set problems old_roots new_roots missing_vs_old extra_vs_old max_shift")
for (k, s), a in sorted(agg.items()):
    print(k, s, *a[:5], f"{a[5]:.1e}")
