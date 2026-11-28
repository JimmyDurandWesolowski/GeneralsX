#!/usr/bin/env bash
# Launch Zero Hour with C&C Europe (Mods/cce/) plus the three extra generals and skirmish AI for all factions.
# Usage: ./play-cce.sh [game args]     Without the extra generals: GX_CCE_ONLY=1 ./play-cce.sh
if [ "${GX_CCE_ONLY:-0}" = 1 ]; then m="ao mips clouds cce"; else m="ao mips clouds cce factions"; fi
GX_MODS="$m" exec "$(dirname "$(readlink -f "$0")")/play-zh.sh" "$@"
