"""Chains go on where they were stopped, so at the end what still runs is stopped and put back in jobs.txt. Runs the lines of jobs.txt: the first one which fits in memory, not only the top one. python sched.py <minutes to go on starting jobs>
A job with SUB=4, LENS=3, POINTS=1250 or RAYS=adapt is big: it needs 8 GB while it compiles, so nothing starts in the 5 minutes after it, and at most two run at once, and one with POINTS=1250. With DENSE=1 (no sparse operator) none is big: 3 GB each. Three jobs in all."""

import subprocess
import sys
import time
import os

end = time.time() + 60 * float(sys.argv[1])
R = []
big = lambda l: (
    "DENSE=1" not in l and any(k in l for k in ("SUB=4", "LENS=3", "POINTS=1250", "RAYS=adapt"))
)
free = lambda: (
    int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) // 1024
)
out = open("runq.out", "a")
last = lastbig = 0
while True:
    for l, p in list(R):
        if p.poll() is not None:
            R.remove((l, p))
            open("runq.log", "a").write(
                time.strftime("%T ")
                + ("end: " if p.returncode == 0 else "FAILED %d: " % p.returncode)
                + l
                + "\n"
            )
            if p.returncode in (
                -9,
                137,
            ):  # killed for lack of memory: it goes on from its state file later
                rest = open("jobs.txt").read()
                open("jobs.txt", "w").write(l + "\n" + rest)
                last = lastbig = time.time()
    if time.time() > end + 300 and R:  # stop, and put the lines back
        for l, p in R:
            subprocess.run(["pkill", "-P", str(p.pid)])
            p.terminate()
            p.wait()
        rest = [
            l for l in open("jobs.txt").read().splitlines() if l.strip()
        ]  # read before the file is opened for writing, which empties it
        open("jobs.txt", "w").write("\n".join([l for l, _ in R] + rest) + "\n")
        open("runq.log", "a").write(time.strftime("%T stopped and put back: ") + "%d\n" % len(R))
        break
    L = [l for l in open("jobs.txt").read().splitlines() if l.strip()]
    if (not L or time.time() > end) and not R:
        break
    if L and time.time() < end and time.time() - last > 75:
        nb = sum(big(l) for l, _ in R)
        heavy = any("POINTS=1250" in l and "DENSE=1" not in l for l, _ in R)
        for l in L:
            if heavy and "POINTS=1250" in l and "DENSE=1" not in l:
                continue  # two of these together ran out of memory
            if any("LENS=3" in x and " RTU " in x for x, _ in R):
                break  # RTU on lens 3 needs the whole machine
            if "LENS=3" in l and any("LENS=3" in x for x, _ in R):
                continue  # two of lens 3 together ran out of memory
            ok = (
                len(R) < 3
                and time.time() - lastbig > 300
                and (
                    nb < 2 and free() > 10500
                    if big(l)
                    else free()
                    > (13500 if "LENS=3" in l and " RTU " in l else 9000 if "LENS=3" in l else 5000)
                )
            )
            if ok:
                L.remove(l)
                open("jobs.txt", "w").write("\n".join(L) + "\n")
                open("runq.log", "a").write(time.strftime("%T start: ") + l + "\n")
                R.append(
                    (
                        l,
                        subprocess.Popen(
                            ["bash", "-c", ". ./env.sh; " + l], stdout=out, stderr=out
                        ),
                    )
                )
                last = time.time()
                lastbig = last if big(l) else lastbig
                break
            if big(l) and nb < 2:
                break  # wait for room for it, so that small jobs further down do not keep it out
    time.sleep(5)
