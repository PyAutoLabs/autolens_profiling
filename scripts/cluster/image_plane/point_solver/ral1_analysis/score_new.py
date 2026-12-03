# Score the ral1 frozen-setting val rows against the NEW lattice oracle (library tracer, ral1/libtruth) on every set
# libtruth covers: truth roots accepted, |mu| > 0.1, in field; one-to-one within 1e-6" (nearest-neighbour, roots are
# far apart); lost split into unflagged (silent) and flagged; extra = returned image > 1e-6" from every accepted root.
import os as _os, sys as _sys, pathlib as _pl  # noqa: E401  (autolens_profiling: paths from _paths.py)

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402

R1 = _os.environ.get(
    "PSR_RAL1_OUT", str(_paths.RESULTS / "ral1")
)  # ral1 output (val/, libtruth/, stabletruth/)
TRUTH, RESULTS = str(_paths.TRUTH), str(_paths.RESULTS)
import json, glob, os, collections
import numpy as np

F = "K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20"


def flagged(r):
    return bool(
        r["refused"]
        or r.get("domain_refused")
        or r.get("overflow")
        or r.get("search_overflow")
        or r.get("newton_overflow")
        or r.get("cut_overflow")
        or r.get("n_unresolved", 0) > 0
    )


truth = collections.defaultdict(dict)
for f in glob.glob(f"{R1}/libtruth/*.json"):
    d = json.load(open(f))
    s = d.get("ral1", {}).get("set") or os.path.basename(f).split("__")[0]
    truth[s].update(d["problems"])
print("set scored truth_images lost_silent lost_flagged extra(unflagged) extra(flagged)")
T = np.zeros(5, int)
for s in sorted(truth):
    vf = f"{R1}/val/val_{s}__{F}.json"
    if not os.path.exists(vf):
        print(s, "no val file")
        continue
    rows = json.load(open(vf))["rows"]
    n = 0
    a = np.zeros(5, int)
    for lab, p in truth[s].items():
        if lab not in rows:
            continue
        r = rows[lab]
        n += 1
        fl = flagged(r)
        fo = p["field"]["origin"]
        h = p["field"]["size"] / 2
        tr = np.array(
            [
                rt["position"]
                for rt in p["roots"]
                if rt.get("accepted")
                and abs(rt["magnification"]) > 0.1
                and abs(rt["position"][0] - fo[0]) <= h
                and abs(rt["position"][1] - fo[1]) <= h
            ]
        ).reshape(-1, 2)
        allacc = np.array([rt["position"] for rt in p["roots"] if rt.get("accepted")]).reshape(
            -1, 2
        )
        im = np.array(r["images"]).reshape(-1, 2)
        a[0] += len(tr)
        for t in tr:
            if not len(im) or np.hypot(*(im - t).T).min() > 1e-6:
                a[2 if fl else 1] += 1
        for x in im:
            if not len(allacc) or np.hypot(*(allacc - x).T).min() > 1e-6:
                a[4 if fl else 3] += 1
    T += a
    print(s, n, *a)
print("TOTAL", *T)
