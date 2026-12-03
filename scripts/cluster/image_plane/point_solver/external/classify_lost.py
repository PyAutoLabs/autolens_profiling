"""Classify the images the external codes lose (2026-12-03): |mu| bin and distance to the nearest profile centre.
usage (from scripts/): python external/classify_lost.py  -> results/external/lost_classified.json, prints a table"""

import json, sys
from pathlib import Path

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np
import ext_models as E, ext_score as S

OUT = S.OUT
files = sorted(OUT.glob("score_*.json"))
cent = {}


def centres(setname):
    if setname not in cent:
        d = {}
        for p in S.load_set(setname):
            m = E.model_of(p)
            d[p.label] = np.array([[c["x"], c["y"]] for c in m["comps"] if c["kind"] != "shear"])
        cent[setname] = d
    return cent[setname]


rows = []
for f in files:
    code, setname = f.stem.split("_", 2)[1], f.stem.split("_", 2)[2].split("__m")[0]
    data = json.loads(f.read_text())
    C = centres(setname)
    for setting, blk in data.items():
        s = blk["summary"]
        if not blk["rows"]:
            continue
        lost = [(r["label"], l) for r in blk["rows"] for l in r["lost_detail"]]
        cls = {"mu<0.3": 0, "0.3-3": 0, "3-30": 0, ">30": 0}
        near = {'<0.1"': 0, '0.1-1"': 0, '>1"': 0}
        detail = []
        for lab, l in lost:
            a = abs(l["mu"])
            x, y = l["pos"]
            cls["mu<0.3" if a < 0.3 else "0.3-3" if a < 3 else "3-30" if a < 30 else ">30"] += 1
            c = C[lab]
            dc = float(np.min(np.hypot(c[:, 0] - x, c[:, 1] - y)))
            near['<0.1"' if dc < 0.1 else '0.1-1"' if dc < 1 else '>1"'] += 1
            detail.append({"label": lab, "pos": l["pos"], "mu": l["mu"], "dist_centre": dc})
        row = {
            "code": code,
            "set": setname,
            "subset": "__m" in f.stem,
            "setting": setting,
            "n_problems": s["n_problems"],
            "n_truth": s.get("n_truth"),
            "lost@0.01": s.get("lost@0.01"),
            "lost@0.05": s.get("lost@0.05"),
            "n_extra": s.get("n_extra"),
            "mu_bins": cls,
            "dist_centre_bins": near,
            "lost": detail,
        }
        rows.append(row)
        print(
            f"{code:11s} {setname:18s} {setting:6s}{'*' if row['subset'] else ' '} lost {s.get('lost@0.01'):>3}/{s.get('n_truth'):<4} loose {s.get('lost@0.05'):>3}  extra {s.get('n_extra'):>2}  mu {cls}  centre {near}",
            flush=True,
        )
(OUT / "lost_classified.json").write_text(json.dumps(rows, indent=1))
