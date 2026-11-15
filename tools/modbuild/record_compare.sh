#!/usr/bin/env bash
# Record the game's introduction (main menu 3D scene) twice at the same time, stock vs all GeneralsX
# visual changes, and put the two side by side in one video.
#   left : stock game data, clouds on the terrain only at stock size, no vkBasalt, no alpha-to-coverage
#   (both sides use the MSAA level of Options.ini)
#   right: geo (AO + round wheels/tracks + bevels) + sharp mips + clouds (on objects too) + vkBasalt
# Usage: record_compare.sh [seconds=70] [out.mp4]
set -e
DUR="${1:-70}"
OUT="${2:-$HOME/GeneralsX/Mods/viewer-output/intro-compare.mp4}"
W=960; H=600
GAME_DIR="$HOME/GeneralsX/GeneralsZH"
MODS="$HOME/GeneralsX/Mods"
TMP="$MODS/build/compare"; rm -rf "$TMP"; mkdir -p "$TMP/all" "$(dirname "$OUT")"
for f in ModelAOGeo.big SharpMips.big Clouds.big; do ln "$MODS/enhanced/$f" "$TMP/all/$f"; done

export CNC_GENERALS_ZH_PATH="$HOME/.local/share/Steam/steamapps/common/Command & Conquer Generals - Zero Hour"
export LD_LIBRARY_PATH="$GAME_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DXVK_WSI_DRIVER=SDL3 DXVK_CONFIG_FILE="$GAME_DIR/dxvk.conf"
ARGS=(-win -xres $W -yres $H -nologo -noaudio)

cd "$GAME_DIR"
env GX_CLOUD_OBJECTS=0 GX_CLOUD_SIZE=1 GX_CLOUD_SPEED=1 GX_ATOC=0 \
    ./GeneralsXZH "${ARGS[@]}" > "$TMP/stock.log" 2>&1 & P1=$!
env ENABLE_VKBASALT=1 GX_CLOUD_SIZE=${GX_CLOUD_SIZE:-2} GX_CLOUD_SPEED=${GX_CLOUD_SPEED:-1} \
    ./GeneralsXZH "${ARGS[@]}" -mod "$TMP/all" > "$TMP/all.log" 2>&1 & P2=$!
trap 'kill $P1 $P2 2>/dev/null || true' EXIT

win_of() {  # window id of a pid (waits for it)
    for _ in $(seq 100); do
        id=$(wmctrl -lp | awk -v p="$1" '$3==p {print $1; exit}')
        [ -n "$id" ] && { echo "$id"; return; }
        sleep 0.3
    done
    echo "no window for pid $1" >&2; exit 1
}
W1=$(win_of $P1); W2=$(win_of $P2)
wmctrl -i -r "$W1" -e 0,0,40,$W,$H; wmctrl -i -r "$W2" -e 0,$W,40,$W,$H
wmctrl -i -a "$W1"; wmctrl -i -a "$W2"
sleep 1
rec() { ffmpeg -loglevel error -y -f x11grab -draw_mouse 0 -framerate 30 -window_id "$1" -i "$DISPLAY" \
        -t "$((DUR + 6))" -c:v libx264 -preset ultrafast -qp 0 "$2"; }
rec "$W1" "$TMP/stock.mkv" & R1=$!
rec "$W2" "$TMP/all.mkv" & R2=$!
wait $R1 $R2
kill $P1 $P2 2>/dev/null || true

# the two instances finish loading at slightly different times: align on the scene itself
read OFS SCORE < <("$HOME/GeneralsX/tools/w3dviewer/.venv/bin/python" "$(dirname "$0")/align_videos.py" "$TMP/stock.mkv" "$TMP/all.mkv")
echo "offset ${OFS}s (match $SCORE)"
SS1=$(python3 -c "print(max(0.0, -$OFS) + 3)"); SS2=$(python3 -c "print(max(0.0, $OFS) + 3)")
FONT=$(fc-match -f '%{file}' 'DejaVu Sans:bold')
label() { echo "drawtext=fontfile=$FONT:text='$1':x=16:y=h-44:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8"; }
ffmpeg -loglevel error -y -ss "$SS1" -i "$TMP/stock.mkv" -ss "$SS2" -i "$TMP/all.mkv" -t "$DUR" -filter_complex \
  "[0:v]scale=$W:$H,setsar=1,$(label 'Stock')[a];[1:v]scale=$W:$H,setsar=1,$(label 'GeneralsX visual mods')[b];[a][b]hstack=inputs=2[v]" \
  -map '[v]' -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart "$OUT"
echo "$OUT"
