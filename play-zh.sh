#!/usr/bin/env bash
# Launch GeneralsX Zero Hour (native Linux) with the Steam game data.
# Usage: ./play-zh.sh [game args]     e.g. ./play-zh.sh -win
#
# Visual mods (files in ~/GeneralsX/Mods/enhanced/, nothing in the Steam folder is modified):
#   GX_MODS="ao mips"  (default) baked ambient occlusion on models + sharper texture mipmaps
#   GX_MODS="ao"       only the model occlusion       GX_MODS="mips"  only the texture mipmaps
#   GX_MODS="geo mips" pilot: model occlusion + extra polygons (round Crusader barrel so far)
#   GX_MODS=none       stock game data
# Set NO_VKBASALT=1 to launch without vkBasalt post-processing.
# Note: mods change game files, so use GX_MODS=none for online games with unmodded players.
set -e
GAME_DIR="$HOME/GeneralsX/GeneralsZH"
MOD_SRC="$HOME/GeneralsX/Mods/enhanced"
MOD_ACTIVE="$HOME/GeneralsX/Mods/active"
export CNC_GENERALS_ZH_PATH="$HOME/.local/share/Steam/steamapps/common/Command & Conquer Generals - Zero Hour"
export LD_LIBRARY_PATH="$GAME_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DXVK_WSI_DRIVER=SDL3
export DXVK_CONFIG_FILE="$GAME_DIR/dxvk.conf"
[ "${NO_VKBASALT:-0}" = 1 ] || export ENABLE_VKBASALT=1

declare -A MOD_FILES=([ao]=ModelAO.big [mips]=SharpMips.big [geo]=ModelAOGeo.big)
rm -rf "$MOD_ACTIVE"; mkdir -p "$MOD_ACTIVE"
used=()
sel=" ${GX_MODS-ao mips} "
# geo already contains the occlusion bake (both archives hold the same model files): never load both
[[ "$sel" == *" geo "* ]] && sel="${sel// ao / }"
for m in $sel; do
    [ "$m" = none ] && continue
    f="${MOD_FILES[$m]:-}"
    if [ -z "$f" ]; then echo "unknown mod '$m' (known: ${!MOD_FILES[*]})" >&2; exit 1; fi
    if [ -f "$MOD_SRC/$f" ]; then ln "$MOD_SRC/$f" "$MOD_ACTIVE/$f" 2>/dev/null || cp "$MOD_SRC/$f" "$MOD_ACTIVE/$f"; used+=("$m"); fi
done
MOD_ARGS=()
if [ ${#used[@]} -gt 0 ]; then MOD_ARGS=(-mod "$MOD_ACTIVE"); echo "visual mods: ${used[*]}"; else echo "visual mods: none"; fi

cd "$GAME_DIR"
exec ./GeneralsXZH "${MOD_ARGS[@]}" "$@"
