"""Markdown tables for results/phase6_summary.md from results/phase6/validation.log and planted_*.json (phase 6)."""

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)
import glob
import json
from pathlib import Path

P = __import__("_paths").RESULTS / "phase6"
FROZEN = "K512_s0.01_ck_kn32_cc256_sr4_cr512_mf0.1_p5_pc_kc_fs512"


def val(log="validation.log"):
    rows = []
    for l in open(P / log):
        if l.startswith("validate"):
            rows.append(json.loads(l.split(": ", 1)[1]))
    out = [
        "| set | problems | in-field images (truth) | lost in field | SILENT | spurious | dup | overflow search / Newton / cut | unresolved | proven-faint (finish) | refused | flagged (rate) | peak kept | fallback: flagged -> still flagged, lost |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    tot = {
        k: 0
        for k in (
            "problems",
            "img",
            "lost",
            "silent",
            "spur",
            "dup",
            "ovf",
            "unres",
            "faint",
            "ref",
            "flag",
        )
    }
    for d in rows:
        o, v = d.get("oracle"), d.get("vs_numpy")
        if o and o.get("problems"):
            img, lost, sil, spur, dup = (
                o["roots_in_field_accepted_problems"],
                o["lost_in_field"],
                o["silent_losses"],
                o["spurious"],
                o["duplicates"],
            )
            src = "oracle"
            if v:
                src += f"; NumPy {v['compared']} pr. / {v['numpy_images']} img: lost {v['lost']}, silent {v['silent']}, extra {v['extra']}"
                lost += v["lost"]
                sil += v["silent"]
        elif v:
            img, lost, sil, spur, dup = v["numpy_images"], v["lost"], v["silent"], v["extra"], "-"
            src = f"NumPy, {v['compared']} problems"
        else:
            img = lost = sil = spur = dup = "-"
            src = ""
        fb = d.get("fallback")
        fbs = (
            "-"
            if not fb
            else (
                f"{fb['flagged']} -> {fb['still_flagged']}, lost {fb.get('oracle_lost', 0) + fb.get('numpy_lost', 0)}"
                f" (silent {fb.get('oracle_silent', 0) + fb.get('numpy_silent', 0)})"
            )
        )
        flag = d["flagged"]
        out.append(
            f"| {d['set']} | {d['problems']} | {img} ({src}) | {lost} | **{sil}** | {spur} | {dup} | {d['search_overflow']} / "
            f"{d['newton_overflow']} / {d['cut_overflow']} | {d['unresolved']} | {d['faint_finish_problems']} | {d['refused']} | "
            f"{flag} ({100 * flag / max(d['problems'], 1):.1f} %) | {d['peak_kept']} | {fbs} |"
        )
        tot["problems"] += d["problems"]
        tot["ovf"] += d["overflow"]
        tot["unres"] += d["unresolved"]
        tot["ref"] += d["refused"]
        tot["flag"] += flag
        if isinstance(lost, int):
            tot["lost"] += lost
            tot["silent"] += sil
        if isinstance(img, int):
            tot["img"] += img
    out.append(
        f"| **total** | {tot['problems']} | {tot['img']} | {tot['lost']} | **{tot['silent']}** | | | {tot['ovf']} | {tot['unres']} | | "
        f"{tot['ref']} | {tot['flag']} | | |"
    )
    return "\n".join(out)


def planted(frozen=FROZEN):
    out = [
        "| set | problems | planted | |mu| > 0.1 in field | of which |mu| in (0.1, 0.3] | lost | SILENT | by kind (bright / lost / silent) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in sorted(glob.glob(str(P / f"planted_*__{frozen}.json"))):
        d = json.loads(Path(f).read_text())
        bk = "; ".join(
            f"{k} {v['bright']}/{v['lost']}/{v['silent']}" for k, v in d["by_kind"].items()
        )
        out.append(
            f"| {d['set']} | {d['problems']} | {d['planted']} | {d['bright_in_field']} | {d['mu_0.1_0.3']} | {d['lost']} | **{d['silent']}** | {bk} |"
        )
    return "\n".join(out)


if __name__ == "__main__":
    print(val())
    print()
    print(planted())
