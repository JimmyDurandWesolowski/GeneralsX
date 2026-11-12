#!/usr/bin/env bash
# Rebuild ModelAO.big (ambient occlusion on every model, 4 parallel shards), then ModelAOGeo.big.
set -e
cd ~/GeneralsX/tools/w3dviewer
B=~/GeneralsX/Mods/build
rm -rf $B/ao
for i in 0 1 2 3; do .venv/bin/python aobake.py --out $B/ao --shard $i/4 > $B/ao.$i.log 2>&1 & done
wait
tail -n 1 $B/ao.*.log
.venv/bin/python ../bigtools/bigpack.py $B/ao ~/GeneralsX/Mods/enhanced/ModelAO.big
~/GeneralsX/tools/modbuild/build_geo.sh
