"""RAL run "ral1" (2026-12-02): one manifest task = one call of this script. Every output goes under results/ral1/
(override with $PSR_RAL1_OUT); existing results files are only read. Every command skips finished work.

usage (from scripts/):
  python ral1_run.py info                                  print the import / data situation and exit
  python ral1_run.py libtruth <set> [--models A:B]          lattice oracle (truth.compute) on the LIBRARY tracer of the set's
                                                           problems (models A..B-1 in rcj.group_by_model order)
                                                           -> results/ral1/libtruth/<set>[__mAAA-BBB].json
  python ral1_run.py stabletruth <set> [--models A:B]       the same on the project's STABLE kernels (cases_nfwe.stable_problems)
                                                           -> results/ral1/stabletruth/<set>[__mAAA-BBB].json
  python ral1_run.py val <set> [--out val] [--models A:B]   frozen setting with fallback, as phases 7 (run_phase7.val7, with the
                                                           base run) and 8 (run_phase8.val) ran it; ALL problems
                                                           -> results/ral1/<out>/val_<set>__<cfg>.json
                                                           (--models only for the local dry run: a model slice, output tagged)
  python ral1_run.py planted <set> [--models A:B]           planted images as phase 7 (run_phase7.planted, n 300, seed 616) or
                                                           phase 8 (run_phase8.planted, val half, every model) ran them
  python ral1_run.py timing [--cases ...]                   time_phase8 kernel + solve table (no wait for low load)
  python ral1_run.py cache                                  nfwe_cluster validation twice, each in a fresh process, with a JAX
                                                           persistent compilation cache (empty at the start of pass 1)

With PSR_RAL1_AUDIT=1 every file the process opens is recorded; at exit the paths outside the project, the venv and the
Python installation are written to results/ral1/audit/<task>.txt (a home-directory entry there is a remaining local
dependency).
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import _paths  # noqa: E402

HERE = _paths.HERE
PROJECT = _paths.ROOT
RESULTS = _paths.RESULTS
R1 = Path(os.environ.get("PSR_RAL1_OUT", str(RESULTS / "ral1")))

R = "K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7"  # phase 7 rule without the repair (val7 --base)
FROZEN = R + "_rp4-4-6-20"  # the frozen setting (rule + repair)
FALLBACK = "K256_s0.0025_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7B"  # phase 7 RB / phase 8 FALLBACK
NFWE_SETS = (
    "nfwe_cluster",
    "nfwe_merger",
    "nfwe_real_a2744",
    "nfwe_galaxy",
    "nfwe_pure",
    "nfwe_open_fold",
)
PHASE7_PLANTED = (
    "real_a2744_ell",
    "real_a2744_ell_zc",
    "wild_galaxy",
    "wild_pandora",
    "wild_pandora_p4",
)
TIMING_CASES = (
    "nfwe_cluster,nfwe_real_a2744,galaxy,viz_cluster,pandora,ell_cluster_unseen,smacs,a2744"
)

_AUDIT: set = set()


def _audit_hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            _AUDIT.add(os.path.abspath(os.fsdecode(args[0])))
        except Exception:
            pass


def _audit_write(task):
    skip = [sys.prefix, sys.base_prefix, "/usr/lib", "/usr/share", "/proc", "/dev", "/etc", "/sys"]
    rows = sorted(p for p in _AUDIT if not any(p.startswith(s) for s in skip))
    proj = str(PROJECT)
    out = R1 / "audit"
    out.mkdir(parents=True, exist_ok=True)
    home_dir = str(Path.home())
    home = [p for p in rows if p.startswith(home_dir) and not p.startswith(proj)]
    other = [p for p in rows if p not in home]

    # the project itself: directories only (it is the RAL tree)
    def short(p):
        for root in (proj,):
            if p.startswith(root):
                return "PROJECT" + p[len(root) :]
        return p

    (out / f"{task}.txt").write_text(
        f"# files opened by ral1_run.py {task} ({time.strftime('%F %T')}); outside the venv / Python install\n"
        f"# home-directory paths outside the project ({len(home)}):\n"
        + "".join(f"{p}\n" for p in home)
        + f"# other ({len(other)}):\n"
        + "".join(f"{short(p)}\n" for p in other)
    )


def log(msg):
    R1.mkdir(parents=True, exist_ok=True)
    line = f"- {time.strftime('%Y-%m-%d %H:%M')} {msg}"
    print(line, flush=True)
    with open(R1 / "progress_tasks.md", "a") as fh:
        fh.write(line + "\n")


def info():
    import autogalaxy
    import autolens
    import cases as cs
    import cases_elliptical as ce
    import time_certified_jax as T

    d = {
        "python": sys.version.split()[0],
        "autogalaxy": autogalaxy.__file__,
        "autolens": autolens.__file__,
        "PSR_GALAXY_COMMIT": os.environ.get("PSR_GALAXY_COMMIT"),
        "profiling_root": str(cs._PROF_ROOT),
        "A2744_DATASET": str(cs.A2744_DATASET),
        "SMACS": str(ce.SMACS),
        "PANDORA_DIR": str(cs.PANDORA_DIR),
        "GRID_LIB": T.GRID_LIB,
        "SWEEP_JSON": str(cs.SWEEP_JSON),
        "results_out": str(R1),
        "JAX_COMPILATION_CACHE_DIR": os.environ.get("JAX_COMPILATION_CACHE_DIR"),
        "jax_cache_dir_config": None,
    }
    import jax

    d["jax"] = jax.__version__
    d["jax_x64"] = bool(jax.config.jax_enable_x64)
    d["jax_cache_dir_config"] = getattr(jax.config, "jax_compilation_cache_dir", None)
    try:
        import mpmath

        d["mpmath"] = mpmath.__file__
    except ImportError as e:
        d["mpmath"] = f"MISSING: {e}"
    for k in ("A2744_DATASET", "SMACS", "PANDORA_DIR", "GRID_LIB", "profiling_root"):
        d[k + "_exists"] = Path(d[k]).exists()
    print(json.dumps(d, indent=1), flush=True)
    return d


# ----------------------------------------------------------------------------- problem sets
def load_set(name):
    """The set's problems on the LIBRARY tracer (as the runners load them) and the solver start scale."""
    if name in NFWE_SETS:
        import cases_nfwe as C8

        return C8.load(name), C8.SCALE[name]
    import run_phase7 as R7

    return R7.set_problems(name)


def model_slice(probs, spec):
    import run_certified_jax as rcj

    groups = rcj.group_by_model(probs)
    if not spec:
        return probs, "", len(groups)
    a, b = (int(x) for x in spec.split(":"))
    sel = [p for g in groups[a:b] for p in g]
    return sel, f"__m{a:03d}-{min(b, len(groups)):03d}", len(groups)


def oracle(kind, name, spec):
    import truth as tr

    probs, _ = load_set(name)
    sel, suf, n_models = model_slice(probs, spec)
    if kind == "stabletruth":
        import cases_nfwe as C8

        sel = C8.stable_problems(sel)
    tr.TRUTH_DIR = R1 / kind  # after loading: the loaders freeze betas from results/truth
    case = f"{name}{suf}"
    t0 = time.time()
    if not sel:
        log(f"{kind} {case}: no problems in slice {spec} ({n_models} models)")
        return
    data = tr.compute(case, sel, log=lambda *x: print(*x, flush=True))
    data.setdefault("ral1", {}).update(
        {
            "set": name,
            "models": spec,
            "n_models_in_set": n_models,
            "problems": len(sel),
            "tracer": kind,
            "galaxy_commit": os.environ.get("PSR_GALAXY_COMMIT"),
            "finished": time.strftime("%F %T"),
        }
    )
    tr.save_truth(case, data)
    log(f"{kind} {case}: {len(sel)} problems ({time.time() - t0:.0f} s)")


# ----------------------------------------------------------------------------- validation and planted
def _redirect(sub):
    """Point every runner module's OUT / PROG at results/ral1/<sub> (nothing else under results/ is written)."""
    out = R1 / sub
    out.mkdir(parents=True, exist_ok=True)
    prog = R1 / "progress" / f"{sub.replace('/', '_')}.md"
    prog.parent.mkdir(parents=True, exist_ok=True)
    import run_certified_jax as rcj
    import run_phase6 as R6
    import run_phase7 as R7

    R6.OUT = R7.OUT = out
    R6.PROG = R7.PROG = prog
    rcj.PROGRESS = prog
    if "run_phase8" in sys.modules:
        R8 = sys.modules["run_phase8"]
        R8.OUT, R8.PROG = out, prog
    return out


def _seed(src, dst):
    """Copy a stored NumPy-truth cache into the ral1 directory (read-only reuse, as phases 7 and 8 reused them)."""
    if src.exists() and not dst.exists():
        shutil.copyfile(src, dst)


def _slice_patch(spec):
    """Dry run only: restrict a set to a model slice by patching the loaders the runners call."""
    import run_phase7 as R7
    import run_phase6 as R6

    orig7 = R7.set_problems

    def sp7(name):
        probs, scale = orig7(name)
        return model_slice(probs, spec)[0], scale

    R7.set_problems = R6.set_problems = sp7
    if "run_phase8" in sys.modules:
        R8 = sys.modules["run_phase8"]
        orig8 = R8.set_problems

        def sp8(name, half=None):
            probs, scale = orig8(name)
            probs = model_slice(probs, spec)[0]
            if half:
                import cases_nfwe as C8

                probs = [p for p in probs if C8.half_of(p.label) == half]
            return probs, scale

        R8.set_problems = sp8


def val(name, sub="val", spec=None):
    tag = "" if not spec else "__m" + spec.replace(":", "-")
    if name in NFWE_SETS:
        import run_phase8 as R8

        out = _redirect(sub)
        target = out / f"val_{name}__{FROZEN}{tag}.json"
        if target.exists():
            log(f"val {name}{tag}: {target.name} exists, skipped")
            return
        _seed(RESULTS / "phase8" / f"{name}__numpy8.json", out / f"{name}__numpy8.json")
        if spec:
            _slice_patch(spec)
        t0 = time.time()
        s = R8.val(name, FROZEN, FALLBACK, None, tag)
    else:
        import run_phase7 as R7

        out = _redirect(sub)
        target = out / f"val_{name}__{FROZEN}.json"
        if spec:
            target = out / f"val_{name}__{FROZEN}{tag}.json"
        if target.exists():
            log(f"val {name}{tag}: {target.name} exists, skipped")
            return
        _seed(RESULTS / "phase7" / f"{name}__numpy7.json", out / f"{name}__numpy7.json")
        if spec:
            _slice_patch(spec)
        t0 = time.time()
        s = R7.val7(name, FROZEN, FALLBACK, R)
        if spec:  # val7 names its file after the set; tag the slice
            (out / f"val_{name}__{FROZEN}.json").rename(target)
    log(
        f"val {name}{tag}: problems {s.get('problems')}, flagged {s.get('flagged')}, wall {time.time() - t0:.0f} s "
        f"(compile {s.get('compile_s')})"
    )


def planted(name, spec=None):
    tag = "" if not spec else "__m" + spec.replace(":", "-")
    if name.startswith("nfwe_"):
        import run_phase8 as R8

        out = _redirect("planted")
        alias = (
            f"{name}_all" if name == "nfwe_real_a2744" else name
        )  # run_phase8.planted cuts this set to 8 models by
        target = (
            out / f"planted_{alias}_val__{FROZEN}{tag}.json"
        )  # name (phase-8 budget); the alias runs all 16
        if target.exists():
            log(f"planted {alias}{tag}: exists, skipped")
            return
        if spec:
            _slice_patch(spec)
        orig = R8.set_problems
        R8.set_problems = lambda n, half=None: orig(name if n == alias else n, half)
        st = R8.planted(alias, FROZEN, "val", tag=tag)
    else:
        import run_phase7 as R7

        out = _redirect("planted")
        target = out / f"planted_{name}__{FROZEN}{tag}.json"
        if target.exists():
            log(f"planted {name}{tag}: exists, skipped")
            return
        if spec:
            _slice_patch(spec)
        st = R7.planted(name, FROZEN, 300, tag=tag, check_uncert=True)
    log(
        f"planted {name}{tag}: planted {st['planted']}, bright {st['bright_in_field']}, lost {st['lost']}, silent {st['silent']} "
        f"({st['wall_s']:.0f} s)"
    )


# ----------------------------------------------------------------------------- timing and the compile-cache test
def timing(cases):
    import time_phase8 as TP8

    out = R1 / "timing"
    out.mkdir(parents=True, exist_ok=True)
    TP8.OUT = out / "timing_phase8.json"
    have = json.loads(TP8.OUT.read_text()) if TP8.OUT.exists() else []
    done = {b["what"] for b in have}
    if "kernel" not in done:
        TP8.kernel(0)  # max_wait 0: no wait for a quiet machine
    if "solve" not in done:
        TP8.solve(f"rule + repair={FROZEN},rule={R}", cases, 0, 1500, False)
    log(f"timing: {TP8.OUT}")


def cache():
    out = R1 / "cache"
    summ = out / "cache_summary.json"
    if summ.exists():
        log("cache: summary exists, skipped")
        return
    base = Path(
        os.environ.get("PSR_CACHE_ROOT", str(PROJECT / "output" / "point_solver" / "cache"))
    )
    cdir = base / "jax_cc_cache_task"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in (1, 2):
        sub = f"cache/pass{k}"
        shutil.rmtree(R1 / sub, ignore_errors=True)
        env = dict(
            os.environ,
            JAX_COMPILATION_CACHE_DIR=str(cdir),
            JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
            JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="0",
        )
        t0 = time.time()
        cmd = [sys.executable, str(HERE / "ral1_run.py"), "val", "nfwe_cluster", "--out", sub]
        if os.environ.get("PSR_RAL1_CACHE_MODELS"):  # dry run only
            cmd += ["--models", os.environ["PSR_RAL1_CACHE_MODELS"]]
        rc = subprocess.run(cmd, env=env, cwd=str(HERE)).returncode
        wall = time.time() - t0
        f = sorted((R1 / sub).glob("val_nfwe_cluster__*.json"))
        s = json.loads(f[0].read_text())["summary"] if f else {}
        n_files = sum(1 for _ in cdir.rglob("*") if _.is_file())
        size = sum(p.stat().st_size for p in cdir.rglob("*") if p.is_file())
        rows.append(
            {
                "pass": k,
                "exit": rc,
                "process_wall_s": wall,
                "solve_wall_s": s.get("wall_s"),
                "compile_s": s.get("compile_s"),
                "compile_s_total": sum(s.get("compile_s") or []),
                "fallback_wall_s": (s.get("fallback") or {}).get("wall_s"),
                "problems": s.get("problems"),
                "cache_files_after": n_files,
                "cache_bytes_after": size,
            }
        )
        print(json.dumps(rows[-1]), flush=True)
        if rc:
            break
    summ.parent.mkdir(parents=True, exist_ok=True)
    summ.write_text(
        json.dumps(
            {
                "cache_dir": str(cdir),
                "passes": rows,
                "galaxy_commit": os.environ.get("PSR_GALAXY_COMMIT"),
            },
            indent=1,
        )
    )
    log(f"cache: {json.dumps(rows)}")
    if any(r["exit"] for r in rows):
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd", choices=("info", "libtruth", "stabletruth", "val", "planted", "timing", "cache")
    )
    ap.add_argument("set", nargs="?")
    ap.add_argument("--models", default=None, help="A:B model slice (rcj.group_by_model order)")
    ap.add_argument("--out", default="val")
    ap.add_argument("--cases", default=TIMING_CASES)
    a = ap.parse_args()
    task = "_".join(
        x
        for x in (
            a.cmd,
            a.set,
            (a.models or "").replace(":", "-"),
            a.out if a.cmd == "val" and a.out != "val" else "",
        )
        if x
    ).replace("/", "-")
    if os.environ.get("PSR_RAL1_AUDIT"):
        sys.addaudithook(_audit_hook)
        atexit.register(_audit_write, task)
    info()
    if a.cmd in ("libtruth", "stabletruth"):
        oracle(a.cmd, a.set, a.models)
    elif a.cmd == "val":
        val(a.set, a.out, a.models)
    elif a.cmd == "planted":
        planted(a.set, a.models)
    elif a.cmd == "timing":
        timing(a.cases)
    elif a.cmd == "cache":
        cache()


if __name__ == "__main__":
    main()
