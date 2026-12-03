"""Per-source timing of the external codes on the phase 8 timing cases (time_phase8.problems_of, model m00).

usage (from scripts/): python external/ext_timing.py <code> <case>=<setting>[;<setting>...] [<case>=...] [--repeats 20]
    e.g. python external/ext_timing.py lenstool galaxy=101 pandora=101;301
Appends rows to results/external/timing_external.json (override with $PSR_EXT_TIMING_OUT).

Per (case, setting): S = 1 source and S = all sources of the case, each the median of --repeats calls of the code's
image search on an already-built model (the first call is a warm-up and is not timed), so the numbers compare with
time_phase8's warm per-source solve times. Setup (Lenstool init with its first lensing, glafic model_init incl. the
NFW mass search, lenstronomy LensModel) is reported separately. Every code runs single-threaded (OMP_NUM_THREADS=1);
load before and after is recorded. Cost in deflection evaluations is not available for the C codes.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import _paths  # noqa: E402

import ext_models as E  # noqa: E402

OUT = Path(
    os.environ.get("PSR_EXT_TIMING_OUT", str(_paths.RESULTS / "external" / "timing_external.json"))
)


def run(code, setting, model, field, betas, repeats):
    if code == "lenstool":
        import ext_lenstool as X

        return X.images(model, field, betas, int(setting), repeats=repeats)
    if code == "glafic":
        import ext_glafic as X

        pp, ml = setting.split("/")
        return X.images(model, field, betas, float(pp), int(ml), repeats=repeats)
    if code == "lenstronomy":
        import ext_lenstronomy as X

        return X.images(model, field, betas, float(setting), repeats=repeats)
    raise SystemExit(code)


def main():
    import time_phase8 as TP8

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    repeats = 20
    if "--repeats" in sys.argv:
        repeats = int(sys.argv[sys.argv.index("--repeats") + 1])
        args.remove(str(repeats))
    code, specs = args[0], args[1:]
    rows = []
    for spec in specs:
        case, settings = spec.split("=")
        grp = TP8.problems_of(case)
        for setting in settings.split(";"):
            for S in sorted({1, len(grp)}):
                # one call per source redshift (the translation is normalised to one source plane); times add
                byz = {}
                for p in grp[:S]:
                    byz.setdefault(float(p.lensmap.source_redshift), []).append(p)
                lb = os.getloadavg()[0]
                t0 = time.perf_counter()
                ims, info = [], {"median_s": 0.0, "calls_s": None}
                try:
                    for zs, ps in byz.items():
                        m = E.model_of(ps[0])
                        im, inf = run(
                            code, setting, m, ps[0].field, [p.beta[::-1] for p in ps], repeats
                        )
                        ims += im
                        info["median_s"] += inf["median_s"]
                        c = np.asarray(inf["calls_s"])
                        info["calls_s"] = c if info["calls_s"] is None else info["calls_s"] + c
                        for k in ("t_init_s", "n_profiles", "repeat_equal", "n_source_planes"):
                            if k in inf:
                                info.setdefault(k, []).append(inf[k])
                except ValueError as e:
                    rows.append(
                        {
                            "code": code,
                            "case": case,
                            "setting": setting,
                            "S": S,
                            "unsupported": str(e),
                        }
                    )
                    print(json.dumps(rows[-1]), flush=True)
                    break
                info["calls_s"] = list(info["calls_s"])
                info["n_source_planes"] = len(byz)
                wall = time.perf_counter() - t0
                row = {
                    "code": code,
                    "case": case,
                    "setting": setting,
                    "S": S,
                    "n_components": len(m["comps"]),
                    "kinds": E.kinds(m),
                    "median_ms": 1e3 * info["median_s"],
                    "per_source_ms": 1e3 * info["median_s"] / S,
                    "calls_ms": [1e3 * t for t in info["calls_s"]],
                    "n_images": [len(i) for i in ims],
                    "process_wall_s": wall,
                    "load_before": lb,
                    "load_after": os.getloadavg()[0],
                    "host": os.uname().nodename,
                    "run": time.strftime("%Y-%m-%d %H:%M"),
                }
                for k in ("t_init_s", "n_profiles", "repeat_equal", "n_source_planes"):
                    if k in info:
                        row[k] = info[k]
                rows.append(row)
                print(json.dumps(row), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(OUT.read_text()) if OUT.exists() else []
    OUT.write_text(json.dumps(old + rows, indent=1))


if __name__ == "__main__":
    main()
