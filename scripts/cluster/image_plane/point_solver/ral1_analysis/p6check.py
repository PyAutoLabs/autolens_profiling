import os as _os, sys as _sys, pathlib as _pl  # noqa: E401  (autolens_profiling: paths from _paths.py)

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402

R1 = _os.environ.get(
    "PSR_RAL1_OUT", str(_paths.RESULTS / "ral1")
)  # ral1 output (val/, libtruth/, stabletruth/)
TRUTH, RESULTS = str(_paths.TRUTH), str(_paths.RESULTS)
import json, glob
import numpy as np

F = "K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20"
rows = json.load(open(f"{R1}/val/val_ell_members_p6__{F}.json"))["rows"]
truth = {}
for f in glob.glob(f"{R1}/libtruth/ell_members_p6__*.json"):
    truth.update(json.load(open(f))["problems"])
old = json.load(open(f"{RESULTS}/phase7/ell_members_p6__numpy7.json")) if False else None
for lab, p in truth.items():
    r = rows[lab]
    im = np.array(r["images"]).reshape(-1, 2)
    fo = p["field"]["origin"]
    h = p["field"]["size"] / 2
    for rt in p["roots"]:
        t = np.array(rt["position"])
        if (
            not rt.get("accepted")
            or abs(rt["magnification"]) <= 0.1
            or abs(t[0] - fo[0]) > h
            or abs(t[1] - fo[1]) > h
        ):
            continue
        d = np.hypot(*(im - t).T).min() if len(im) else np.inf
        if d > 1e-6:
            print(
                lab,
                "truth",
                t,
                "mu",
                round(rt["magnification"], 3),
                "res",
                rt["residual"],
                "stable",
                rt.get("stable"),
                "nearest returned",
                d,
            )
            print(
                "   returned",
                im.tolist(),
                "mu",
                r["mu_roots"],
                "certified",
                r["images_certified"],
                "unresolved",
                r["n_unresolved"],
            )
