#!/usr/bin/env bash
# Launch GeneralsX Zero Hour (native Linux) with the Steam game data.
# Usage: ./play-zh.sh [game args]     e.g. ./play-zh.sh -win
#
# Visual mods (files in ~/GeneralsX/Mods/enhanced/, nothing in the Steam folder is modified):
#   GX_MODS="ao mips clouds factions"  (default) baked ambient occlusion on models + sharper texture mipmaps
#                      + softer, separate cloud shadows + three extra generals (Special Forces, Warlord, Artillery)
#   GX_MODS="ao"       only the model occlusion       GX_MODS="mips"  only the texture mipmaps
#   GX_MODS="geo mips clouds"  occlusion + extra polygons (round wheels/tracks, bevels, smoothed tanks)
#   GX_MODS=none       stock game data
#   GX_MODS="ao mips clouds cce"  C&C Europe (third-party mod in ~/GeneralsX/Mods/cce/, adds the European
#                      Rapid Reaction Force) plus our crash fix (tools/cce/fix) and skirmish AI for its
#                      factions (CCE_Final1_AI.big: tools/factions/factiongen.py --designs none --ai cce_ai)
#   GX_MODS="ao mips clouds cce factions"  C&C Europe plus the three extra generals, built on top of it
#                      (CCE_Final1_Factions.big: factiongen.py --base .../CCE_Final1.big --ai cce_ai)
# Cloud shadows (Options > Cloud Shadows must be ticked; not shown at night):
#   GX_CLOUD_OBJECTS=0 clouds on the terrain only (stock); default: units and buildings get them too
#   GX_CLOUD_SIZE=2    size of the cloud pattern (default 2 = twice stock, 1 = stock)
#   GX_CLOUD_SPEED=1   drift speed (default 1 = stock wind speed, 0 = still)
# Set NO_VKBASALT=1 to launch without vkBasalt post-processing.
# Intro videos are skipped (-nologo); GX_INTRO=1 plays them.
# Effects ported from ModernGeneralsZH (engine patch shockwaves-and-water.patch):
#   GX_SHOCKWAVES=0   no screen ripple from big explosions
#   GX_WATER=0        classic water instead of the updated shader (which needs the patched DXVK: tools/engine-patches/build-dxvk.sh)
# Note: mods change game files, so use GX_MODS=none (or leave out factions) for online games with
# unmodded players; everyone in a game needs the same Factions.big.
set -e
GAME_DIR="$HOME/GeneralsX/GeneralsZH"
MOD_SRC="$HOME/GeneralsX/Mods/enhanced"
MOD_ACTIVE="$HOME/GeneralsX/Mods/active"
export CNC_GENERALS_ZH_PATH="$HOME/.local/share/Steam/steamapps/common/Command & Conquer Generals - Zero Hour"
export LD_LIBRARY_PATH="$GAME_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DXVK_WSI_DRIVER=SDL3
export DXVK_CONFIG_FILE="$GAME_DIR/dxvk.conf"
[ "${NO_VKBASALT:-0}" = 1 ] || export ENABLE_VKBASALT=1

declare -A MOD_FILES=([ao]=ModelAO.big [mips]=SharpMips.big [geo]=ModelAOGeo.big [clouds]=Clouds.big [factions]=Factions.big [cce]="../cce/CCE_Final1.big ../cce/CCE_LocalFix.big ../cce/CCE_Final1_AI.big" [cce_factions]=../cce/CCE_Final1_Factions.big)
export GX_CLOUD_SIZE="${GX_CLOUD_SIZE:-2}" GX_CLOUD_SPEED="${GX_CLOUD_SPEED:-1}"
rm -rf "$MOD_ACTIVE"; mkdir -p "$MOD_ACTIVE"
used=()
sel=" ${GX_MODS-ao mips clouds factions} "
# geo already contains the occlusion bake (both archives hold the same model files): never load both
[[ "$sel" == *" geo "* ]] && sel="${sel// ao / }"
# C&C Europe replaces the files the extra generals extend: with both, use the generals built on top of it
[[ "$sel" == *" cce "* && "$sel" == *" factions "* ]] && sel="${sel// factions / cce_factions }"
for m in $sel; do
    [ "$m" = none ] && continue
    f="${MOD_FILES[$m]:-}"
    if [ -z "$f" ]; then echo "unknown mod '$m' (known: ${!MOD_FILES[*]})" >&2; exit 1; fi
    ok=0
    for g in $f; do   # a mod can be several archives
        if [ -f "$MOD_SRC/$g" ]; then b=$(basename "$g"); ln "$MOD_SRC/$g" "$MOD_ACTIVE/$b" 2>/dev/null || cp "$MOD_SRC/$g" "$MOD_ACTIVE/$b"; ok=1; fi
    done
    [ $ok = 1 ] && used+=("$m")
done
MOD_ARGS=()
if [ ${#used[@]} -gt 0 ]; then MOD_ARGS=(-mod "$MOD_ACTIVE"); echo "mods: ${used[*]}"; else echo "mods: none"; fi

cd "$GAME_DIR"
INTRO_ARGS=(); [ "${GX_INTRO:-0}" = 1 ] || INTRO_ARGS=(-nologo)
exec ./GeneralsXZH "${MOD_ARGS[@]}" "${INTRO_ARGS[@]}" "$@"
