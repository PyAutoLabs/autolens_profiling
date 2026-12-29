# stops starting jobs after $1 minutes (75), so that the last ones finish within two hours
# runs the lines of jobs.txt, each on a free core, with at most 4 of these scripts at once and 4.5 GB to spare
cd "$(dirname "$0")"; . ./env.sh; ok=0; end=$((SECONDS+${1:-75}*60))
n(){ pgrep -fc '^python (scan2|rest|dopt|dhmc|dcont|metric2|metric|chain)\.py'; }
# gradients take about 3.6 GB each: at most 3 of those at once (4 were too many on 2026-12-28)
m(){ pgrep -fc '^python (dopt|dhmc|dcont|metric2|metric|chain)\.py'; }
big(){ pgrep -f "^python (dopt|chain)\.py" | while read p; do tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -qE "^(SUB=4|LENS=3)$" && echo $p; done | wc -l; }
fits(){ case "$line" in *SUB=4*|*LENS=3*) [ "$(big)" -lt 1 ] && [ "$(m)" -lt 2 ] && [ "$(free -m | awk "NR==2{print \$7}")" -gt 9500 ];; *scan2.py*) :;; *) [ "$(m)" -lt 3 ] && { [ "$(big)" -lt 1 ] || [ "$(m)" -lt 2 ]; };; esac; }
while :; do
  line=$(head -1 jobs.txt); [ -z "$line" ] && break; [ $SECONDS -gt $end ] && break
  if [ -n "$line" ] && [ "$(n)" -lt 4 ] && fits && [ "$(free -m | awk 'NR==2{print $7}')" -gt 4500 ]; then ok=$((ok+1)); else ok=0; fi
  if [ $ok -ge 2 ]; then sed -i 1d jobs.txt; echo "$(date +%T) start: $line" >> runq.log; ( eval "$line" ) >> runq.out 2>&1 & ok=0; sleep 45; fi
  sleep 8
done; wait
