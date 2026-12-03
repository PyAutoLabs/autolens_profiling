"""Oracle truth for the elliptical sets (cases_elliptical.py) into results/truth/<case>.json (truth.compute, same
format and oracle as truth.py). usage: python truth_elliptical.py <case> [<case> ...]"""

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)
import sys
import time

import cases_elliptical as ce
import truth as tr
import run_elliptical as re_

WILD_ORACLE_MODELS = 20

if __name__ == "__main__":
    for case in sys.argv[1:]:
        t0 = time.time()
        probs = ce.get_elliptical(case)
        if (
            case == "ell_wild_smacs"
        ):  # laptop budget: oracle on the first WILD_ORACLE_MODELS models only
            probs = [p for p in probs if int(p.meta["draw"][1:]) < WILD_ORACLE_MODELS]
        tr.compute(case, probs, log=lambda *x: print(*x, flush=True))
        re_.progress(f"truth {case}: oracle on {len(probs)} problems ({time.time() - t0:.0f} s)")
