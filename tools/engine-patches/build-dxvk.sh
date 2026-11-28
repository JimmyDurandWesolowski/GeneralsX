#!/usr/bin/env bash
# Build DXVK 2.6 (native Linux, SDL3 WSI) with dxvk-d3d8-sm3.patch, which lets the Direct3D 8 device accept the ps_3_0
# updated-water shader, and install it into ~/GeneralsX/GeneralsZH (stock copies are kept in dxvk-stock-2.6/).
# Needs meson, ninja, glslangValidator, and a configured GeneralsX build tree (for the SDL3 headers/library).
set -euo pipefail
ENGINE="${ENGINE:-$HOME/Projects/C&C - Generals/fbraz3-GeneralsGameCode}"
WORK="${WORK:-$HOME/.cache/generalsx-dxvk}"
GAME="$HOME/GeneralsX/GeneralsZH"
PATCH="$(dirname "$(readlink -f "$0")")/dxvk-d3d8-sm3.patch"
DEPS="$ENGINE/build/linux64-deploy/_deps"
mkdir -p "$WORK/pc"
[ -d "$WORK/src" ] || git clone --depth 1 --branch v2.6 https://github.com/doitsujin/dxvk.git "$WORK/src"
git -C "$WORK/src" submodule update --init --depth 1
git -C "$WORK/src" apply --check "$PATCH" 2>/dev/null && git -C "$WORK/src" apply "$PATCH"
# meson cannot cope with the spaces and '&' in the engine path: reach SDL3 through symlinks
ln -sfn "$DEPS/sdl3-src/include" "$WORK/pc/sdl3-include"; ln -sfn "$DEPS/sdl3-build" "$WORK/pc/sdl3-lib"
printf 'Name: SDL3\nDescription: SDL3 from the GeneralsX build tree\nVersion: 3.4.2\nCflags: -I%s\nLibs: -L%s -lSDL3\n' \
    "$WORK/pc/sdl3-include" "$WORK/pc/sdl3-lib" > "$WORK/pc/SDL3.pc"
[ -d "$WORK/build" ] || PKG_CONFIG_PATH="$WORK/pc" meson setup "$WORK/build" "$WORK/src" --buildtype=release \
    -Denable_d3d10=false -Denable_d3d11=false -Denable_dxgi=false
ninja -C "$WORK/build"
mkdir -p "$GAME/dxvk-stock-2.6"
for l in d3d8 d3d9; do
    [ -f "$GAME/dxvk-stock-2.6/libdxvk_$l.so.0.20600" ] || cp "$GAME/libdxvk_$l.so.0.20600" "$GAME/dxvk-stock-2.6/"
    for n in libdxvk_$l.so libdxvk_$l.so.0 libdxvk_$l.so.0.20600; do cp -f "$WORK/build/src/$l/libdxvk_$l.so.0.20600" "$GAME/$n"; done
done
echo "installed patched DXVK into $GAME"
