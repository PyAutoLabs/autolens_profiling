import os as _os, sys as _sys, pathlib as _pl  # noqa: E401  (autolens_profiling: paths from _paths.py)

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402

R1 = _os.environ.get(
    "PSR_RAL1_OUT", str(_paths.RESULTS / "ral1")
)  # ral1 output (val/, libtruth/, stabletruth/)
TRUTH, RESULTS = str(_paths.TRUTH), str(_paths.RESULTS)
import json, glob, os

tot = dict(P=0, F=0, ol=0, os=0, nl=0, ns=0, ne=0, nc=0, fl=0, fs=0, unr=0)
print(
    "set P flagged oracle_lost/silent/spur numpy_cmp lost silent extra | fb_still fb_lost/silent | unc_not_real"
)
for f in sorted(glob.glob(f"{R1}/val/val_*__K128*rp4-4-6-20.json")):
    s = json.load(open(f))
    s = s.get("summary", s)
    o = s.get("oracle") or {}
    n = s.get("vs_numpy") or {}
    fb = s.get("fallback") or {}
    u = s.get("uncertified_check") or {}
    name = os.path.basename(f).split("__")[0][4:]
    unr = (
        (u.get("not_real_other") or 0) + (u.get("not_real_repair") or 0)
        if "not_real_other" in u
        else u.get("not_real")
    )
    print(
        name,
        s["problems"],
        s["flagged"],
        f"{o.get('lost_in_field', '-')}/{o.get('silent_losses', '-')}/{o.get('spurious', '-')}",
        n.get("compared"),
        n.get("lost"),
        n.get("silent"),
        n.get("extra"),
        "|",
        fb.get("still_flagged"),
        f"{fb.get('numpy_lost')}/{fb.get('numpy_silent')}",
        "|",
        unr,
    )
    tot["P"] += s["problems"]
    tot["F"] += s["flagged"]
    tot["ol"] += o.get("lost_in_field") or 0
    tot["os"] += o.get("silent_losses") or 0
    tot["nl"] += n.get("lost") or 0
    tot["ns"] += n.get("silent") or 0
    tot["ne"] += n.get("extra") or 0
    tot["nc"] += n.get("compared") or 0
    tot["fs"] += fb.get("still_flagged") or 0
    tot["fl"] += fb.get("numpy_lost") or 0
    tot["unr"] += unr or 0
print("TOTAL", tot)
