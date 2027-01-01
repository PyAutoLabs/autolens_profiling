import json
import glob
import sys

for p in sorted(sum((glob.glob(x) for x in (sys.argv[1:] or ["scan2_*.json"])), [])):
    for o in json.load(open(p)):
        print(
            p[6:-5],
            "line",
            o["line"],
            "range %.1f" % (max(o["Y"]) - min(o["Y"])),
            "cand",
            o["candidates"],
            "largest %.1e" % o["largest"],
            "jumps>1e-4:",
            ["%.1e@%.5f" % (j["jump"], j["t"]) for j in o["jumps"] if abs(j["jump"]) > 1e-4][:6],
            "nan",
            o["nan"],
        )
