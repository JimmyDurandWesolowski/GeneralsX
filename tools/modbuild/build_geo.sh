#!/usr/bin/env bash
# Rebuild ModelAOGeo.big: pilot vehicles get full geometry (round parts, bevels, tracks, wheels),
# all other vehicle models get rounded tracks + wheels, tanks/turreted vehicles get smoothbake
# (round + curved parts, local refinement); everything is then AO-baked.
set -e
cd ~/GeneralsX/tools/w3dviewer
B=~/GeneralsX/Mods/build
PILOT='^(avleopard|uvlitetank|avcrusader|avpaladin|avtomahawk|avambulance|avhummer|avlasertnk|avsupplytk|avconstdoz|nvbtmstr|nvovrlrd|nvgatttank|nvinferno|nvthowtzr|nvdragon|nvtcrawler|nvsupplytk|uvscudlchr|uvscorpion|uvmarauder|uvquadcann|uvrockbug|uvtechtrck|uvbuggy|uvtoxintrk)'
REST=$(.venv/bin/python - "$PILOT" <<'PY'
import sys, re; sys.path.insert(0, '.')
import unitdb
pilot = re.compile(sys.argv[1])
us = unitdb.load_units()
ms = {s.model.lower() for u in us.values() if u.category == 'VEHICLE' for d in u.draws for s in d.states if s.model}
print('^(' + '|'.join(sorted(re.escape(m) for m in ms if not pilot.match(m))) + r')\.w3d$')
PY
)
rm -rf $B/geo $B/geo-ao $B/aogeo
.venv/bin/python geobake.py --out $B/geo --filter "$PILOT" --level 4 --bevel 0.012 --tracks
.venv/bin/python geobake.py --out $B/geo --filter "$REST" --level 4 --tracks --wheels-only
# tanks and turreted vehicles (smooth_models.txt, from the smoothing survey): local refinement of
# round and curved parts (smoothbake.py), overwrites the geobake output of those models
SMOOTH="^($(paste -sd'|' ~/GeneralsX/tools/modbuild/smooth_models.txt))\.w3d$"
.venv/bin/python smoothbake.py --out $B/geo --filter "$SMOOTH" --bevel 0.012 --tracks
.venv/bin/python - <<'PY'
import os, glob, moderngl, aobake
B = os.path.expanduser('~/GeneralsX/Mods/build')
baker = aobake.Baker(moderngl.create_standalone_context(), 96, 512)
n = 0
for f in glob.glob(B + '/geo/Art/W3D/*'):
    data = open(f, 'rb').read()
    new, msg = aobake.bake_file(baker, data, 0.85, 1.3)
    dst = f.replace('/geo/', '/geo-ao/'); os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, 'wb').write(new or data); n += 1
print('ao baked', n)
PY
cp -r $B/ao $B/aogeo
for f in $B/geo-ao/Art/W3D/*; do
  b=$(basename "$f"); old=$(find $B/aogeo/Art/W3D -maxdepth 1 -iname "$b" | head -1)
  [ -n "$old" ] && rm "$old"; cp "$f" $B/aogeo/Art/W3D/
done
.venv/bin/python ../bigtools/bigpack.py $B/aogeo ~/GeneralsX/Mods/enhanced/ModelAOGeo.big
echo BUILD DONE
