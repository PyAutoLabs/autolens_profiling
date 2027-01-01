cd "$(dirname "$0")"; . ./env.sh; export LENS=3; V='{"split_areas":"voronoi","outside_hull":"edge"}'
while pgrep -f '^python chain.py' >/dev/null; do sleep 3; done
( python knobs.py k=6 k=20 scale=0.05 scale=0.2; python quality.py DelaunayNN; MESH_OPTIONS=$V VARIANT='{"reg":"matern","scale":0.1}' python quality.py DelaunayNN
MESH_OPTIONS='{"split_areas":"distance","outside_hull":"edge"}' VARIANT='{"ring":1.1}' python quality.py DelaunayNN ) 2>&1 | grep --line-buffered -E 'KNOB|UP|QUAL|Error|Killed'
