#!/usr/bin/env bash
# M3 rendering: play a .tsr with the genuine gl33 renderer (Mesa llvmpipe) under Xvfb and capture it.
#
# Usage (run inside xvfb-run -a -s "-screen 0 1280x960x24"):
#   m3_render.sh TAISEI_EXE SDL_X11_LIBDIR RESOURCES TSR OUT_PREFIX MAX_SECONDS
# The game exe is the patched build from my_test/sim_rebuild/build_rebuilt_sim.sh. Its SDL3 was built
# headless (SDL_X11=OFF), so playback loads an X11-enabled build of the same SDL tag via
# LD_LIBRARY_PATH (SDL_X11_LIBDIR). Writes OUT_PREFIX.mp4, .game.log, .glinfo.txt, .ffmpeg.log.
set -u
EXE=$1; SDLLIB=$2; RES=$3; TSR=$4; OUT=$5; MAX=$6
STORAGE="$(mktemp -d)"
export LD_LIBRARY_PATH="$SDLLIB" SDL_VIDEODRIVER=x11 SDL_AUDIODRIVER=dummy
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LANG=C.UTF-8
export TAISEI_RES_PATH="$RES" TAISEI_STORAGE_PATH="$STORAGE" TAISEI_SIM_SKIP_DIALOG_WAITS=1
glxinfo -B > "$OUT.glinfo.txt" 2>&1
ffmpeg -loglevel error -y -f x11grab -framerate 30 -video_size 1280x960 -i "$DISPLAY" -t "$MAX" \
  -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p "$OUT.mp4" > "$OUT.ffmpeg.log" 2>&1 &
FF=$!
sleep 1
start=$(date +%s)
timeout "$MAX" "$EXE" --replay "$TSR" --width 800 --height 600 > "$OUT.game.log" 2>&1
game_rc=$?
end=$(date +%s)
sleep 2
kill -INT $FF 2>/dev/null; wait $FF; ff_rc=$?
echo "{\"game_rc\": $game_rc, \"ffmpeg_rc\": $ff_rc, \"game_wall_seconds\": $((end-start))}"
