"""Deflection check: beta from an external code against PyAutoGalaxy at ext_models.check_points.
usage: python external/check_ext.py <code> <case,...> [nfw_model]"""

import json, sys, time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np
import ext_models as E
import time_phase8 as TP8

code, cases = sys.argv[1], sys.argv[2].split(",")
extra = sys.argv[3] if len(sys.argv) > 3 else None
mod = {"lenstool": "ext_lenstool", "glafic": "ext_glafic", "lenstronomy": "ext_lenstronomy"}[code]
X = __import__(mod)
rows = []
for case in cases:
    p = TP8.problems_of(case)[0]
    m = E.model_of(p)
    P = E.check_points(p)
    try:
        b = X.beta(m, p.field, P, extra)[0] if extra else X.beta(m, p.field, P)[0]
    except X.Unsupported as e:
        print(case, "UNSUPPORTED", e, flush=True)
        rows.append({"case": case, "code": code, "unsupported": str(e)})
        continue
    r = E.beta_ref(p, P)
    e = np.hypot(*(b - r).T)
    # distance of each point to the nearest profile centre
    cen = np.array([[c["x"], c["y"]] for c in m["comps"] if c["kind"] != "shear"])
    dc = np.min(np.hypot(P[:, None, 0] - cen[None, :, 0], P[:, None, 1] - cen[None, :, 1]), axis=1)
    far = dc > 0.01
    row = {
        "case": case,
        "code": code,
        "variant": extra,
        "n_points": int(len(P)),
        "max_dbeta": float(e.max()),
        "median_dbeta": float(np.median(e)),
        "max_dbeta_beyond_0.01_of_centre": float(e[far].max()),
        "worst_point": P[e.argmax()].tolist(),
        "worst_point_dist_to_centre": float(dc[e.argmax()]),
        "kinds": E.kinds(m),
    }
    print(json.dumps(row), flush=True)
    rows.append(row)
out = __import__("_paths").RESULTS / "external" / f"check_{code}{'_' + extra if extra else ''}.json"
out.parent.mkdir(parents=True, exist_ok=True)
old = json.loads(out.read_text()) if out.exists() else []
old = [o for o in old if o["case"] not in cases]
out.write_text(json.dumps(old + rows, indent=1))
