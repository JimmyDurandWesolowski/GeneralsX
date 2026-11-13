#!/usr/bin/env bash
# Build Clouds.big: a softer, larger cloud shadow texture (replaces TSCloudMed, see cloudtex.py).
# The engine projects it on the terrain and (GeneralsX object cloud pass) on units and buildings.
set -e
cd ~/GeneralsX/tools/w3dviewer
B=~/GeneralsX/Mods/build/clouds
rm -rf $B; mkdir -p $B/Art/Textures
.venv/bin/python cloudtex.py $B/Art/Textures/TSCloudMed.dds "$@"
.venv/bin/python ../bigtools/bigpack.py $B ~/GeneralsX/Mods/enhanced/Clouds.big
