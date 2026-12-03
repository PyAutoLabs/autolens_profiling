"""Phase 8 tables (markdown) from results/phase8/val_*.json and planted_*.json. usage: python phase8_tables.py"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import glob
import json
from pathlib import Path

R = __import__("_paths").RESULTS / "phase8"
FROZEN = "K128_s0.01_ck_sr4_mf0.1_p5_pc_kc_fc_co_slR7_rp4-4-6-20"
SETS = (
    "nfwe_cluster",
    "nfwe_merger",
    "nfwe_real_a2744",
    "nfwe_galaxy",
    "nfwe_pure",
    "nfwe_open_fold",
)


def val_row(s, label):
    v = s["vs_numpy"]
    o = s.get("oracle")
    fb = s.get("fallback")
    ch = s["uncertified_check"]
    nfc = sum(n for c, n in s["flag_causes"].items() if "nfw_centre" in c)
    truth = f"{v['numpy_images']} (NumPy, {v['compared']})" + (
        f"; oracle {o['roots_in_field_accepted_problems']} ({o['problems']})" if o else ""
    )
    lost = v["lost"] + (o["lost_in_field"] if o else 0)
    silent = v["silent"] + (o["silent_losses"] if o else 0)
    spur = f"{v['extra']}" + (f" / {o['spurious']}" if o else "")
    dup = f"{v['dup']}" + (f" / {o['duplicates']}" if o else "")
    fbs = f"{fb['flagged']} -> {fb['still_flagged']}, lost {fb['numpy_lost']}" if fb else "-"
    return (
        f"| {label} | {s['problems']} | {'/'.join(str(k) for k in s['slots_K'])} | {truth} | {lost} | **{silent}** | {spur} | {dup} | "
        f"{s['search_overflow']} / {s['newton_overflow']} / {s['cut_overflow']} | {s['unresolved']} | {s['refused']} | "
        f"{s['flagged'] - s['refused']} ({(s['flagged'] - s['refused']) / max(s['problems'], 1):.1%}) | {nfc} | "
        f"{s['peak_kept']} ({s['peak_kept_median']:g} / {s['peak_kept_p90']:g}) | {fbs} | {ch['checked']}; {ch['not_real']} | "
        f"{s['wall_s']:.0f} ({s['load']:.1f}) |"
    )


def main():
    print(
        "| set | problems | slots | in-field images (truth: NumPy (problems); oracle (problems)) | lost in field | SILENT | spurious NumPy / oracle | dup NumPy / oracle | overflow search / Newton / cut | unresolved | refused | flagged, not refused (rate) | of which NFW-centre | peak kept (median / p90) | fallback: flagged -> still flagged, lost | uncertified returned: checked; not real | wall s (load) |"
    )
    print("|" + "---|" * 17)
    for name in SETS:
        f = R / f"val_{name}__{FROZEN}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())["summary"]
        print(val_row(s, name))
        for h, sh in s["halves"].items():
            v = sh["vs_numpy"]
            print(
                f"| {name}, {h} half | {sh['problems']} | | {v['numpy_images']} (NumPy) | {v['lost']} | **{v['silent']}** | {v['extra']} | {v['dup']} | "
                f"{sh['search_overflow']} / {sh['newton_overflow']} / {sh['cut_overflow']} | {sh['unresolved']} | {sh['refused']} | "
                f"{sh['flagged'] - sh['refused']} ({(sh['flagged'] - sh['refused']) / max(sh['problems'], 1):.1%}) | | {sh['peak_kept']} "
                f"({sh['peak_kept_median']:g} / {sh['peak_kept_p90']:g}) | | | |"
            )
    print()
    print("Flag causes (frozen setting):")
    for name in SETS:
        f = R / f"val_{name}__{FROZEN}.json"
        if f.exists():
            s = json.loads(f.read_text())["summary"]
            print(
                f"- {name}: {json.dumps(s['flag_causes'])}; after the fallback still flagged: "
                f"{json.dumps(s.get('fallback', {}).get('still_flagged_causes', {}))}"
            )
    print()
    for f in sorted(glob.glob(str(R / "val_*__K512*.json"))):
        s = json.loads(Path(f).read_text())["summary"]
        print(
            f"second freeze {Path(f).name}: "
            + val_row(s, s["set"] + (f" ({s['half']})" if s.get("half") else ""))
        )
    print()
    print(
        "| set (validation half, one solve per model) | models | planted | bright in field | lost | SILENT | in flagged solves | returned uncertified: checked; not real | duplicates | by kind (bright, lost, silent, flagged) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name in SETS:
        f = R / f"planted_{name}_val__{FROZEN}.json"
        if f.exists():
            st = json.loads(f.read_text())
            bk = "; ".join(
                f"{k} {v['bright']}/{v['lost']}/{v['silent']}/{v['flagged']}"
                for k, v in st["by_kind"].items()
            )
            print(
                f"| {name} | {st['problems']} | {st['planted']} | {st['bright_in_field']} | {st['lost']} | **{st['silent']}** | {st['flagged_solves']} | "
                f"{st['uncert_checked']}; {st['uncert_not_real']} | {st['dup_images']} | {bk} |"
            )


if __name__ == "__main__":
    main()
