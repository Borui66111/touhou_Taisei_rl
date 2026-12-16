#!/usr/bin/env bash
# M161: build a SEPARATE libtaisei_sim that has one more call, taisei_sim_next_stage (patch 0003), for whole games on one credit.
# The pinned library (build_rebuilt_sim.sh, patch 0001) is not touched: this script needs its own checkout directory.
#
# Usage: build_whole_game_sim.sh CHECKOUT_DIR [SOURCE_CHECKOUT]
#   SOURCE_CHECKOUT (optional): a finished build_rebuilt_sim.sh checkout whose sources are copied instead of cloned again.
# Requirements and outputs as build_rebuilt_sim.sh (outputs in <CHECKOUT_DIR>/rebuilt_sim.env).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PATCH="$SCRIPT_DIR/0003-sim-next-stage.patch"
PATCH_SHA256=e974121d865ab077b1711aa70c4cc1894fa2ee5f25f810b90f5b41ec96d64df9
die() { echo "ERROR: $*" >&2; exit 1; }
[[ $# -ge 1 ]] || die "usage: $0 CHECKOUT_DIR [SOURCE_CHECKOUT]"
ROOT="$(realpath -m -- "$1")"
[[ ! -e "$ROOT" ]] || die "$ROOT exists; refusing to overwrite"
[[ "$(sha256sum "$PATCH" | cut -d' ' -f1)" == "$PATCH_SHA256" ]] || die "patch 0003 sha256 mismatch"
if [[ -n "${2:-}" ]]; then
  [[ -f "$2/rebuilt_sim.env" ]] || die "$2 is not a finished build_rebuilt_sim.sh checkout"
  mkdir -p -- "$ROOT"
  tar -C "$2" --exclude=./build --exclude=./install --exclude=./rebuilt_sim.env -cf - . | tar -C "$ROOT" -xf -
fi
bash "$SCRIPT_DIR/build_rebuilt_sim.sh" "$ROOT" > "$ROOT.base.log" 2>&1 || { tail -20 "$ROOT.base.log" >&2; die "base build failed"; }
BASE="$(sha256sum "$(find "$ROOT/install" -type f -name libtaisei_sim.so | head -n1)" | cut -d' ' -f1)"
git -C "$ROOT" apply --check "$PATCH"
git -C "$ROOT" apply "$PATCH"
cd "$ROOT"
meson compile -C build
rm -rf -- "$ROOT/install"
DESTDIR="$ROOT/install" meson install -C build --no-rebuild >/dev/null
LIB="$(find "$ROOT/install" -type f -name 'libtaisei_sim.so' | head -n1)"
RES="$(dirname "$(find "$ROOT/install" -type f -name '00-taisei.zip' | head -n1)")"
[[ -f "$LIB" && -d "$RES" ]] || die "build did not produce libtaisei_sim.so and resources"
[[ "$(sha256sum "$LIB" | cut -d' ' -f1)" != "$BASE" ]] || die "patch 0003 did not change the library"
printf 'TAISEI_SIM_LIBRARY=%s\nTAISEI_SIM_RESOURCES=%s\n' "$LIB" "$RES" | tee "$ROOT/rebuilt_sim.env"
