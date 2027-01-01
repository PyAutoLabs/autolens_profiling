. ./env.sh
P="DENSE=1 RAYS=adapt IMAGE_MESH=snr"; O='{"split_areas":"distance","outside_hull":"edge"}'
for L in 1 4; do
env LENS=$L DENSE=1 RAYS=adapt POINTS=784 python time1.py RTU
env LENS=$L $P POINTS=1250 python time1.py DelaunayNN
env LENS=$L $P POINTS=1250 MESH_OPTIONS="$O" python time1.py DelaunayNN
env LENS=$L $P POINTS=1250 MESH_OPTIONS="$O" VARIANT='{"signal":"image"}' python time1.py DelaunayNN
env LENS=$L $P POINTS=1250 MESH_OPTIONS="$O" VARIANT='{"ring":1.1,"signal":"image"}' python time1.py DelaunayNN
done 2>&1 | grep --line-buffered -E '^TIME|Error' | tee -a times_1250.log
