"""Chains go on where they were stopped, so at the end what still runs is stopped and put back in jobs.txt. Runs the lines of jobs.txt: the first one which fits in memory, not only the top one. python sched.py <minutes to go on starting jobs>
A job with SUB=4, LENS=3, POINTS=1250 or RAYS=adapt is big: one at a time, with at most one other. Without a big one, three."""
import subprocess, sys, time, os
end = time.time() + 60 * float(sys.argv[1]); R = []; big = lambda l: any(k in l for k in ('SUB=4', 'LENS=3', 'POINTS=1250', 'RAYS=adapt'))
free = lambda: int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) // 1024
out = open('runq.out', 'a'); last = 0
while True:
    for l, p in list(R):
        if p.poll() is not None:
            R.remove((l, p)); open('runq.log', 'a').write(time.strftime('%T ') + ('end: ' if p.returncode == 0 else 'FAILED %d: ' % p.returncode) + l + '\n')
    if time.time() > end + 300 and R:       # stop, and put the lines back
        for l, p in R: subprocess.run(['pkill', '-P', str(p.pid)]); p.terminate(); p.wait()
        rest = [l for l in open('jobs.txt').read().splitlines() if l.strip()]      # read before the file is opened for writing, which empties it
        open('jobs.txt', 'w').write('\n'.join([l for l, _ in R] + rest) + '\n'); open('runq.log', 'a').write(time.strftime('%T stopped and put back: ') + '%d\n' % len(R)); break
    L = [l for l in open('jobs.txt').read().splitlines() if l.strip()]
    if (not L or time.time() > end) and not R: break
    if L and time.time() < end and time.time() - last > 75:
        nb = sum(big(l) for l, _ in R)
        for l in L:
            ok = (nb == 0 and len(R) < 2 and free() > 9500) if big(l) else (len(R) < (2 if nb else 3) and free() > 4500)
            if ok:
                L.remove(l); open('jobs.txt', 'w').write('\n'.join(L) + '\n'); open('runq.log', 'a').write(time.strftime('%T start: ') + l + '\n'); R.append((l, subprocess.Popen(['bash', '-c', '. ./env.sh; ' + l], stdout=out, stderr=out))); last = time.time(); break
            if big(l) and nb == 0: break        # wait for room for it, so that small jobs further down do not keep it out
    time.sleep(5)
