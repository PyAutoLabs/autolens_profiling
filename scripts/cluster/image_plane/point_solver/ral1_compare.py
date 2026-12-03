"""ral1 (2026-12-02): compare the RAL run with the stored results; one markdown table per part into
results/ral1/summary_tables.md (and the details into results/ral1/compare_details.json). Reads only; no library import.

(a) libtruth (library tracer at 67fcc7fc) vs the stored truth: results/truth/<set>.json (oracle) where it exists, else the
    stored uncapped NumPy truth. Roots with |mu| > 0.1 inside the problem's field (oracle roots: accepted only); greedy
    one-to-one matching within MATCH_TOL; largest shift; roots present on one side only (a root that matches the other
    side outside the restriction, i.e. a |mu| ~ 0.1 or field-edge case, is counted as "borderline", not unmatched); every
    unmatched root is listed in compare_details.json. NFW sets: oracle magnifications as stored (finite-difference
    Jacobian; wrong within ~1e-4" of an NFW centre, see phase 8).
(b) val: the run's own phase-7/8 scoring (from its summary), and per problem against the stored local run of the same
    set (phase 7: results/phase7/val_<set>[_subN]__<cfg>.json on the common problems; NFW: phase 8's _nf512 files):
    image count, image positions (largest shift after one-to-one matching), certification and flags.
(c) stabletruth vs the ral1 val images and the stored NumPy truth (NFW sets).
(d) planted totals, with the stored run of the same set where there is one.

usage: python ral1_compare.py [--root results/ral1]
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = __import__("_paths").RESULTS
FROZEN = "K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20"
MATCH_TOL = 1e-2  # arcsec: pairing tolerance (shifts above 1e-6" are counted separately)
SHIFT_REPORT = 1e-6
MU = 0.1
FLAG_KEYS = (
    "refused",
    "overflow",
    "search_overflow",
    "newton_overflow",
    "cut_overflow",
    "n_unresolved",
)


def load(p):
    return json.loads(Path(p).read_text())


def one_to_one(A, B, tol):
    """Greedy nearest pairs (i, j, d) with d <= tol."""
    A, B = np.asarray(A, float).reshape(-1, 2), np.asarray(B, float).reshape(-1, 2)
    if not len(A) or not len(B):
        return []
    D = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
    pairs, ua, ub = [], set(), set()
    for k in np.argsort(D, axis=None):
        i, j = divmod(int(k), D.shape[1])
        if D[i, j] > tol:
            break
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        pairs.append((i, j, float(D[i, j])))
    return pairs


def in_field(x, fld):
    o, h = np.asarray(fld["origin"], float), 0.5 * float(fld["size"])
    return bool(np.abs(np.asarray(x, float) - o).max() <= h)


# ----------------------------------------------------------------------------- truth sources
def oracle_roots(rec, restrict=True):
    out = []
    for r in rec["roots"]:
        if not r.get("accepted", True):
            continue
        if restrict and not (
            abs(r["magnification"]) > MU and in_field(r["position"], rec["field"])
        ):
            continue
        out.append((r["position"], r["magnification"]))
    return out


def numpy_files(name):
    c = [
        RES / "phase8" / f"{name}__numpy8.json",
        RES / "phase7" / f"{name}__numpy7.json",
        RES / "phase6" / f"{name}__numpy6.json",
        RES / "phase5" / f"{name}__numpy5.json",
        RES / "elliptical" / f"{name}__numpy.json",
    ]
    have = {}
    for f in c:
        if f.exists():
            for k, v in load(f).items():
                have.setdefault(k, v)
    return have


def numpy_roots(row, fld, restrict=True):
    out = []
    for r in row.get("roots", []):
        if restrict and not (abs(r["mu"]) > MU and in_field(r["position"], fld)):
            continue
        out.append((r["position"], r["mu"]))
    return out


def merged(dirpath, name):
    probs = {}
    files = sorted(
        glob.glob(str(dirpath / f"{name}.json")) + glob.glob(str(dirpath / f"{name}__m*.json"))
    )
    for f in files:
        probs.update(load(f)["problems"])
    return probs, files


# ----------------------------------------------------------------------------- (a)
def part_a(root):
    rows, det = [], {}
    sets = sorted(
        {
            Path(f).name.split("__m")[0].replace(".json", "")
            for f in glob.glob(str(root / "libtruth" / "*.json"))
        }
    )
    for name in sets:
        lib, files = merged(root / "libtruth", name)
        tf = RES / "truth" / f"{name}.json"
        stored = load(tf)["problems"] if tf.exists() else None
        npt = None if stored is not None else numpy_files(name)
        ref_kind = "oracle" if stored is not None else ("numpy" if npt else "none")
        n_cmp = matched = only_lib = only_ref = border = n_shift = 0
        max_shift, where, unmatched = 0.0, None, []
        for key, rec in lib.items():
            if stored is not None:
                if key not in stored:
                    continue
                R_all, R = oracle_roots(stored[key], False), oracle_roots(stored[key])
            elif npt and rec["label"] in npt:
                nrow = npt[rec["label"]]
                if nrow.get("refused"):
                    continue
                R_all, R = numpy_roots(nrow, rec["field"], False), numpy_roots(nrow, rec["field"])
            else:
                continue
            L_all, L = oracle_roots(rec, False), oracle_roots(rec)
            n_cmp += 1
            pr = one_to_one([p for p, _ in L], [p for p, _ in R], MATCH_TOL)
            matched += len(pr)
            for i, j, d in pr:
                n_shift += d > SHIFT_REPORT
                if d > max_shift:
                    max_shift, where = (
                        d,
                        {"label": rec["label"], "lib": L[i][0], "ref": R[j][0], "mu": L[i][1]},
                    )
            mi, mj = {i for i, _, _ in pr}, {j for _, j, _ in pr}
            for side, S, Oall, used in (("lib_only", L, R_all, mi), ("ref_only", R, L_all, mj)):
                for k, (x, mu) in enumerate(S):
                    if k in used:
                        continue
                    near = min(
                        [float(np.hypot(*(np.asarray(x) - np.asarray(y)))) for y, _ in Oall]
                        or [np.inf]
                    )
                    if near <= MATCH_TOL:
                        border += 1
                        continue
                    unmatched.append(
                        {
                            "side": side,
                            "label": rec["label"],
                            "position": x,
                            "mu": mu,
                            "nearest_other": near,
                        }
                    )
                    if side == "lib_only":
                        only_lib += 1
                    else:
                        only_ref += 1
        rows.append(
            {
                "set": name,
                "files": len(files),
                "problems": len(lib),
                "compared": n_cmp,
                "reference": ref_kind,
                "matched": matched,
                "max_shift": max_shift,
                "shifts_gt_1e-6": n_shift,
                "lib_only": only_lib,
                "ref_only": only_ref,
                "borderline": border,
            }
        )
        det[name] = {"worst_shift": where, "unmatched": unmatched}
    return rows, det


# ----------------------------------------------------------------------------- (b)
def stored_val(name):
    if name.startswith("nfwe_"):
        f = RES / "phase8" / f"val_{name}__{FROZEN}_nf512.json"
        return f if f.exists() else None
    for f in [RES / "phase7" / f"val_{name}__{FROZEN}.json"] + sorted(
        RES.glob(f"phase7/val_{name}_sub*__{FROZEN}.json")
    ):
        if f.exists():
            return f
    return None


def row_diff(a, b):
    Ia, Ib = (
        np.asarray(a["images"], float).reshape(-1, 2),
        np.asarray(b["images"], float).reshape(-1, 2),
    )
    pr = one_to_one(Ia, Ib, MATCH_TOL)
    shift = max([d for _, _, d in pr] or [0.0])
    ca = np.asarray(a.get("images_certified", np.ones(len(Ia), bool)), bool)
    cb = np.asarray(b.get("images_certified", np.ones(len(Ib), bool)), bool)
    dcert = any(ca[i] != cb[j] for i, j, _ in pr)
    return {
        "count": len(Ia) != len(Ib),
        "unmatched": len(Ia) + len(Ib) - 2 * len(pr),
        "shift": shift,
        "cert": bool(dcert),
        "flag": any(a.get(k) != b.get(k) for k in FLAG_KEYS),
    }


def flagged(r):
    return bool(r.get("refused") or r.get("overflow") or (r.get("n_unresolved") or 0) > 0)


def part_b(root, sub="val"):
    rows, det = [], {}
    for f in sorted(glob.glob(str(root / sub / f"val_*__{FROZEN}*.json"))):
        d = load(f)
        s, R = d["summary"], d["rows"]
        name = s.get("set") or Path(f).name[4:].split("__")[0]
        o, vn, fb, uc = (
            s.get("oracle") or {},
            s.get("vs_numpy") or {},
            s.get("fallback") or {},
            s.get("uncertified_check") or {},
        )
        row = {
            "set": Path(f).name[4:].split(f"__{FROZEN}")[0]
            + Path(f).name.split(FROZEN)[1].replace(".json", ""),
            "problems": s.get("problems"),
            "refused": s.get("refused"),
            "flagged": s.get("flagged"),
            "unresolved": s.get("unresolved"),
            "overflow s/n/c": f"{s.get('search_overflow')}/{s.get('newton_overflow')}/{s.get('cut_overflow')}",
            "oracle lost/SILENT/spur/dup": (
                f"{o.get('lost_in_field')}/{o.get('silent_losses')}/{o.get('spurious')}/{o.get('duplicates')}"
                if o
                else "-"
            ),
            "numpy cmp: lost/SILENT/extra/dup": (
                f"{vn.get('compared')}: {vn.get('lost')}/{vn.get('silent')}/{vn.get('extra')}/{vn.get('dup')}"
                if vn
                else "-"
            ),
            "fallback flagged->still": f"{fb.get('flagged')}->{fb.get('still_flagged')}"
            if fb
            else "-",
            "uncert checked/not real": (
                f"{uc.get('checked', uc.get('checked_repair', 0) + uc.get('checked_other', 0))}/"
                f"{uc.get('not_real', uc.get('not_real_repair', 0) + uc.get('not_real_other', 0))}"
            ),
            "wall s": round(s.get("wall_s") or 0),
        }
        sv = stored_val(name)
        if sv is not None:
            old = load(sv)["rows"]
            common = [l for l in R if l in old]
            diffs = {l: row_diff(R[l], old[l]) for l in common}
            bad = {
                l: v
                for l, v in diffs.items()
                if v["count"]
                or v["unmatched"]
                or v["cert"]
                or v["flag"]
                or v["shift"] > SHIFT_REPORT
            }
            row.update(
                {
                    "stored": sv.name.replace(FROZEN, "<F>"),
                    "common": len(common),
                    "d count/unmatched/cert/flag": (
                        f"{sum(v['count'] for v in diffs.values())}/{sum(v['unmatched'] > 0 for v in diffs.values())}/"
                        f"{sum(v['cert'] for v in diffs.values())}/{sum(v['flag'] for v in diffs.values())}"
                    ),
                    "max shift": max([v["shift"] for v in diffs.values()] or [0.0]),
                    "flagged stored->ral1": f"{sum(flagged(old[l]) for l in common)}->{sum(flagged(R[l]) for l in common)}",
                }
            )
            det[row["set"]] = {"stored_file": str(sv), "differences": bad}
        else:
            row.update({"stored": "none", "common": 0})
        rows.append(row)
    return rows, det


# ----------------------------------------------------------------------------- (c)
def part_c(root):
    rows, det = [], {}
    sets = sorted(
        {
            Path(f).name.split("__m")[0].replace(".json", "")
            for f in glob.glob(str(root / "stabletruth" / "*.json"))
        }
    )
    for name in sets:
        st, files = merged(root / "stabletruth", name)
        vf = sorted(glob.glob(str(root / "val" / f"val_{name}__{FROZEN}.json")))
        V = load(vf[0])["rows"] if vf else {}
        npt = numpy_files(name)
        r = {
            "set": name,
            "problems": len(st),
            "truth images": 0,
            "val compared": 0,
            "val lost": 0,
            "val SILENT": 0,
            "val extra": 0,
            "numpy compared": 0,
            "numpy lost": 0,
            "numpy extra": 0,
            "max shift numpy": 0.0,
        }
        ex = []
        for key, rec in st.items():
            T = [p for p, _ in oracle_roots(rec)]
            Tall = [p for p, _ in oracle_roots(rec, False)]
            r["truth images"] += len(T)
            lab = rec["label"]
            v = V.get(lab)
            if v is not None and not v.get("refused"):
                I = np.asarray(v["images"], float).reshape(-1, 2)
                pr = one_to_one(T, I, 1e-3)
                lost = len(T) - len(pr)
                mj = {j for _, j, _ in pr}
                extra = sum(
                    1
                    for j in range(len(I))
                    if j not in mj
                    and min([float(np.hypot(*(I[j] - np.asarray(y)))) for y in Tall] or [np.inf])
                    > 1e-3
                )
                r["val compared"] += 1
                r["val lost"] += lost
                r["val extra"] += extra
                r["val SILENT"] += 0 if flagged(v) else lost
                if lost or extra:
                    ex.append({"label": lab, "lost": lost, "extra": extra, "flagged": flagged(v)})
            n = npt.get(lab)
            if n is not None and not n.get("refused"):
                N = [p for p, _ in numpy_roots(n, rec["field"])]
                Nall = [p for p, _ in numpy_roots(n, rec["field"], False)]
                pr = one_to_one(T, N, 1e-3)
                r["numpy compared"] += 1
                r["numpy lost"] += len(T) - len(pr)
                mj = {j for _, j, _ in pr}
                r["numpy extra"] += sum(
                    1
                    for j in range(len(N))
                    if j not in mj
                    and min(
                        [float(np.hypot(*(np.asarray(N[j]) - np.asarray(y)))) for y in Tall]
                        or [np.inf]
                    )
                    > 1e-3
                )
                r["max shift numpy"] = max([r["max shift numpy"]] + [d for _, _, d in pr])
                if len(T) - len(pr):
                    ex.append(
                        {
                            "label": lab,
                            "numpy_missing_truth_roots": len(T) - len(pr),
                            "nall": len(Nall),
                        }
                    )
        rows.append(r)
        det[name] = ex
    return rows, det


# ----------------------------------------------------------------------------- (d)
def part_d(root):
    rows = []
    for f in sorted(glob.glob(str(root / "planted" / "planted_*.json"))):
        s = load(f)
        nm = Path(f).name
        old = None
        if "_val__" in nm:
            base = nm.replace("nfwe_real_a2744_all", "nfwe_real_a2744")
            for c in (RES / "phase8" / base,):
                if c.exists():
                    old = load(c)
        else:
            for c in (
                RES / "phase7" / nm.replace(".json", "_diag.json"),
                RES / "phase7" / nm.replace(".json", "_dup.json"),
            ):
                if c.exists():
                    old = load(c)
                    break
        fmt = lambda d: (
            f"{d['problems']} / {d['planted']} / {d['bright_in_field']} / {d['lost']} / {d['silent']} / "
            f"{d['flagged_solves']} / {d.get('uncert_checked', 0)}:{d.get('uncert_not_real', 0)} / {d.get('dup_images', 0)}"
        )
        rows.append(
            {
                "file": nm.replace(FROZEN, "<F>"),
                "ral1: models|problems / planted / bright / lost / SILENT / flagged / uncert chk:not real / dup": fmt(
                    s
                ),
                "stored (same fields)": fmt(old) if old else "-",
                "wall s": round(s.get("wall_s", 0)),
            }
        )
    return rows


def md_table(rows, cols=None):
    if not rows:
        return "(none)\n"
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    f = lambda v: (
        f"{v:.2e}"
        if isinstance(v, float) and v and (abs(v) < 1e-2 or abs(v) > 1e5)
        else (f"{v:.3g}" if isinstance(v, float) else str(v))
    )
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        out += "| " + " | ".join(f(r.get(c, "")) for c in cols) + " |\n"
    return out


def status(root):
    st = root / "status"
    rows = {}
    for f in sorted(st.glob("*")) if st.exists() else []:
        k, ext = f.stem, f.suffix[1:]
        rows.setdefault(k, {})[ext] = f.read_text().strip().splitlines()[0]
    return [
        {
            "task": k,
            "state": ("done" if "done" in v else "FAILED" if "failed" in v else "started"),
            "detail": v.get("done") or v.get("failed") or v.get("started"),
        }
        for k, v in rows.items()
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(RES / "ral1"))
    a = ap.parse_args()
    root = Path(a.root)
    ra, da = part_a(root)
    rb, db = part_b(root)
    rc, dc = part_c(root)
    rd = part_d(root)
    txt = (
        f"# ral1 comparison tables ({__import__('time').strftime('%F %H:%M')}; root {root})\n\n"
        f'Matching: greedy one-to-one within {MATCH_TOL}" (stabletruth vs val / NumPy: 1e-3"); |mu| > {MU} in the problem\'s field.\n\n'
        "## (a) libtruth (library tracer, PyAutoGalaxy 67fcc7fc) vs stored truth\n\n"
        + md_table(ra)
        + "\n## (b) val (frozen setting + fallback) scored, and vs the stored local run\n\n"
        + md_table(rb)
        + "\n## (c) stabletruth vs ral1 val images and stored NumPy truth\n\n"
        + md_table(rc)
        + "\n## (d) planted\n\n"
        + md_table(rd)
        + "\n## task status\n\n"
        + md_table(status(root))
    )
    (root / "summary_tables.md").write_text(txt)
    (root / "compare_details.json").write_text(
        json.dumps({"libtruth": da, "val": db, "stabletruth": dc}, indent=1, default=float)
    )
    print(txt)


if __name__ == "__main__":
    main()
