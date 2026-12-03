"""glafic2 worker (github.com/oguri/glafic2, built in external/glafic, Python interface): one model per process.

usage: python gl_worker.py job.json out.json

job: {"model": glafic-ready model from ext_glafic.prepare, "field": {...}, "mode": "beta" | "images",
      "points": [[x, y], ...] (beta), "betas": [[x, y], ...] (images), "pix_poi", "maxlev", "repeats"}
"""

import json
import math
import os
import sys
import time

import numpy as np
import glafic

job = json.load(open(sys.argv[1]))
M = job["model"]
f = job["field"]
oy, ox = f["origin"]
h = f["size"] / 2
zl, zs = M["zl"], M["zs"]
COSMO = (0.3, 0.7, -1.0, 0.7)


def init(n_lens, pix_poi=1.0, maxlev=5):
    glafic.init(*COSMO, "glw", ox - h, oy - h, ox + h, oy + h, 0.2, pix_poi, maxlev, verb=0)
    glafic.set_secondary("nfw_users 1", verb=0)
    glafic.startup_setnum(n_lens, 0, 1)


def alpha_kappa(x, y):
    out = glafic.calcimage(zs, x, y)
    return out[0], out[1], out[3]


# 1. sigma conversion: an SIS of 1000 km/s at the origin has alpha = b(1) everywhere.
init(1)
glafic.set_lens(1, "sie", zl, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
glafic.set_point(1, zs, 0.0, 0.0)
glafic.model_init(verb=0)
ax, ay, _ = alpha_kappa(3.0, 4.0)
b1_per_sigma2 = math.hypot(ax, ay) / 1000.0**2
glafic.quit()


# 2. NFW masses (nfw_users 1: p = M [h^-1 Msun], x, y, e, theta_e, rs [arcsec]) by bisection on kappa at u = 1.7.
def nfw_kappa_target(ks, u):
    if abs(u - 1) < 1e-12:
        F = 1.0
    elif u < 1:
        F = math.atanh(math.sqrt(1 - u * u)) / math.sqrt(1 - u * u)
    else:
        F = math.atan(math.sqrt(u * u - 1)) / math.sqrt(u * u - 1)
    return 2 * ks * (1 - F) / (u * u - 1)


masses = {}
for i, c in enumerate(M["comps"]):
    if c["kind"] != "nfw":
        continue
    u = 1.7
    target = nfw_kappa_target(c["kappa_s"], u)
    lo, hi = 8.0, 17.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        init(1)
        glafic.set_lens(1, c.get("model", "nfw"), zl, 10**mid, 0.0, 0.0, 0.0, 0.0, c["rs_g"], 0.0)
        glafic.set_point(1, zs, 0.0, 0.0)
        glafic.model_init(verb=0)
        k = alpha_kappa(u * c["rs_g"], 0.0)[2]
        glafic.quit()
        if k < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13:
            break
    masses[i] = 10 ** (0.5 * (lo + hi))

# 3. the model
init(len(M["comps"]), job.get("pix_poi", 1.0), job.get("maxlev", 5))
for i, c in enumerate(M["comps"]):
    k = c["kind"]
    if k == "jaffe":
        sig = math.sqrt(c["B"] * math.sqrt(c["q"]) / b1_per_sigma2) if c["B"] > 0 else 0.0
        glafic.set_lens(
            i + 1,
            "jaffe",
            zl,
            sig,
            c["x"],
            c["y"],
            1 - c["q"],
            c["theta_e"],
            c["rtrun"],
            c["rcore"],
        )
    elif k == "sie":
        sig = math.sqrt(c["B"] * math.sqrt(c["q"]) / b1_per_sigma2)
        glafic.set_lens(i + 1, "sie", zl, sig, c["x"], c["y"], 1 - c["q"], c["theta_e"], 0.0, 0.0)
    elif k == "nfw":
        glafic.set_lens(
            i + 1,
            c.get("model", "nfw"),
            zl,
            masses[i],
            c["x"],
            c["y"],
            1 - c["q"],
            c["theta_e"],
            c["rs_g"],
            0.0,
        )
    elif k == "pert":
        glafic.set_lens(i + 1, "pert", zl, zs, 0.0, 0.0, c["gamma"], c["theta_g"], 0.0, 0.0)
glafic.set_point(1, zs, 0.0, 0.0)
glafic.model_init(verb=0)

out = {"b1_per_sigma2": b1_per_sigma2, "masses": {str(k): v for k, v in masses.items()}}
if job["mode"] == "beta":
    res = []
    for x, y in job["points"]:
        ax, ay, _ = alpha_kappa(x, y)
        res.append([x - ax, y - ay])
    out["beta"] = res
elif job["mode"] == "images":
    ims, ts = [], []
    for bx, by in job["betas"]:
        r = glafic.point_solve(zs, bx, by)
        ims.append([[im[0], im[1], im[2]] for im in r])
    for _ in range(int(job.get("repeats", 5))):
        t1 = time.perf_counter()
        for bx, by in job["betas"]:
            glafic.point_solve(zs, bx, by)
        ts.append(time.perf_counter() - t1)
    out["images"] = ims
    out["time"] = {"calls_s": ts, "median_s": float(np.median(ts)) if ts else None}
glafic.quit()
json.dump(out, open(sys.argv[2], "w"))
