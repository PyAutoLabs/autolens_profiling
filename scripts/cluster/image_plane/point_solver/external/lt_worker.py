"""Lenstool worker: one model per process (Lenstool keeps its model in C globals).

usage: python lt_worker.py job.json out.json      (cwd = the job directory holding model.par / src.cat)

job keys
  mode     "dlsds"   -> {"dlsds": [D_LS/D_S for each z in job["zs"]]}       (model.par must only load)
           "beta"    -> {"beta": [[x, y], ...]} source positions of job["points"] at job["z"]
           "images"  -> {"images": [[[x, y], ...] per source], "time": {...}}; sources from src.cat
  zl, zs/z, points, repeats (images: timed calls of e_lensing after the first, default 5)
"""

import ctypes
import json
import os
import sys
import time

import numpy as np

job = json.load(open(sys.argv[1]))
import lenstool  # noqa: E402
from lenstool import _lib, structure  # noqa: E402

_lib.dratio.argtypes = [ctypes.c_double, ctypes.c_double]
_lib.dratio.restype = ctypes.c_double
_lib.e_dpl.argtypes = [
    ctypes.POINTER(structure.point),
    ctypes.c_double,
    ctypes.c_double,
    ctypes.POINTER(structure.point),
]
_lib.e_dpl.restype = None
_lib.e_lensing.restype = ctypes.c_int

t0 = time.perf_counter()
lt = lenstool.Lenstool(
    "model.par"
)  # reads, sets up the lenses, grids, and (images mode) lenses the sources once
t_init = time.perf_counter() - t0
out = {"t_init_s": t_init}

if job["mode"] == "dlsds":
    out["dlsds"] = [float(_lib.dratio(job["zl"], z)) for z in job["zs"]]
elif job["mode"] == "beta":
    d = float(_lib.dratio(job["zl"], job["z"]))
    res = []
    gi, gs = structure.point(), structure.point()
    for x, y in job["points"]:
        gi.x, gi.y = x, y
        _lib.e_dpl(ctypes.byref(gi), d, job["z"], ctypes.byref(gs))
        res.append([gs.x, gs.y])
    out["beta"] = res
    out["dlsds"] = d
elif job["mode"] == "images":

    def read():
        im = lt.image
        fams = []
        for f in range(job["n_sources"]):
            pts = []
            for i in range(12):
                g = im[f][i]
                n = g.n.decode() if isinstance(g.n, bytes) else g.n
                if not n:
                    break
                pts.append([g.C.x, g.C.y, g.A if hasattr(g, "A") else float("nan")])
            fams.append(pts)
        return fams

    out["images"] = read()
    ts = []
    for _ in range(int(job.get("repeats", 5))):
        t1 = time.perf_counter()
        _lib.e_lensing(_lib.source, _lib.image)
        ts.append(time.perf_counter() - t1)
    out["time"] = {
        "calls_s": ts,
        "median_s": float(np.median(ts)) if ts else None,
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    if ts:
        out["images_repeat_equal"] = out["images"] == read()
json.dump(out, open(sys.argv[2], "w"))
