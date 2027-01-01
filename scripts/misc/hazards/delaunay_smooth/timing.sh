cd "$(dirname "$0")"; . ./env.sh; export LENS=$1; V='{"split_areas":"voronoi","outside_hull":"edge"}'
( python time1.py RTU; python time1.py DelaunayNN
MESH_OPTIONS='{"radius_scale":1.0}' VARIANT='{"reg":"matern","scale":0.1}' python time1.py KNearestNeighbor
MESH_OPTIONS=$V VARIANT='{"ring":1.1}' python time1.py DelaunayNN
MESH_OPTIONS=$V VARIANT='{"reg":"matern","scale":0.1}' python time1.py DelaunayNN ) 2>&1 | grep --line-buffered -E 'TIME|Error|Killed'
