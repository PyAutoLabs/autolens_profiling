"""The stored best model of a result file, evaluated with the installed code."""

import sys
from dcommon import *

runs = [r for p in sys.argv[1:] for r in json.load(open(p))["runs"]]
b = max(runs, key=lambda r: r["lp"])
z = np.array(b["z"])
u = 1 / (1 + np.exp(-z))
v = float(dbuild("DelaunayNN", True)[0](jnp.asarray(u))) - float(
    (np.logaddexp(0, -z) + np.logaddexp(0, z)).sum()
)
print("DelaunayNN" + LABEL, "stored %.3f" % b["lp"], "now %.3f" % v)
