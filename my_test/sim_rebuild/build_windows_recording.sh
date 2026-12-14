#!/usr/bin/env bash
# H2 (brief 2026-11-29-h): build the Windows recording package of the SAME game source the simulator
# uses (public Taisei 5668c41b + the reconstruction patch, verified exactly as build_rebuilt_sim.sh
# does), as a native Windows game (MSYS2 UCRT64, run from .github/workflows/rsi-windows-recording.yml).
#
# Differences from build_rebuilt_sim.sh, all outside game logic: -Dsim=false (no libtaisei_sim DLL;
# the patch's hooks in sim_hooks.c / main.c / dialog.c / stage.c are compiled into the game either
# way), relocatable install, docs and shader transpiler off (gl33 renderer for play, null renderer and
# null audio kept for headless --verify-replay, as in the Linux build).
#
# Usage: build_windows_recording.sh CHECKOUT_DIR PACKAGE_DIR
# Output: PACKAGE_DIR/taisei-rsi-recording/ (taisei.exe, DLLs, data, record.bat, BUILD_INFO.txt)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
LOCK_FILE="$SCRIPT_DIR/UPSTREAM_PUBLIC.lock"
ROOT="$(realpath -m -- "$1")"
PKG_ROOT="$(realpath -m -- "$2")"
PKG="$PKG_ROOT/taisei-rsi-recording"

die() { echo "ERROR: $*" >&2; exit 1; }
lock() { grep -E "^$1=" "$LOCK_FILE" | head -n1 | cut -d= -f2- | tr -d '\r'; }

REPO_URL="$(lock REPO_URL)"; COMMIT="$(lock COMMIT)"
PATCH="$SCRIPT_DIR/$(lock PATCH)"; PATCH_SHA256="$(lock PATCH_SHA256)"
[[ "$REPO_URL" == "https://github.com/taisei-project/taisei.git" ]] || die "unexpected REPO_URL $REPO_URL"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || die "malformed COMMIT"
[[ "$(sha256sum "$PATCH" | cut -d' ' -f1)" == "$PATCH_SHA256" ]] || die "patch sha256 mismatch (CRLF checkout?)"
[[ ! -e "$ROOT" ]] || die "$ROOT exists; this script only builds from a fresh clone"
[[ ! -e "$PKG" ]] || die "$PKG exists"

git -c core.autocrlf=false clone --no-checkout "$REPO_URL" "$ROOT"
git -C "$ROOT" -c core.autocrlf=false checkout --detach "$COMMIT"
git -C "$ROOT" -c core.autocrlf=false submodule update --init --recursive
while IFS= read -r line; do
  line="${line%$'\r'}"; path="${line%%=*}"; path="${path#SUBMODULE_}"; want="${line#*=}"
  have="$(git -C "$ROOT" ls-tree HEAD "$path" | awk '{print $3}')"
  [[ "$have" == "$want" ]] || die "submodule $path at $have, expected $want"
done < <(grep -E '^SUBMODULE_' "$LOCK_FILE")
[[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=all)" ]] || die "fresh checkout is not clean"
git -C "$ROOT" apply --check "$PATCH"
git -C "$ROOT" apply "$PATCH"
printf 'Verified public Taisei %s @ %s + %s\n' "$REPO_URL" "$COMMIT" "$(basename "$PATCH")"

# Git on Windows checks symlinks out as small text files holding the link target. Taisei's
# subprojects/{openlibm,koishi,basis_universal} are symlinks into external/; materialise them as copies
# of their (verified) submodule targets so meson finds the vendored openlibm (replay portability).
git -C "$ROOT" ls-files -s | awk '$1=="120000"{print $4}' | while read -r link; do
  [[ "$link" == subprojects/* ]] || continue
  [[ -d "$ROOT/$link" ]] && continue
  target="$(git -C "$ROOT" cat-file -p "HEAD:$link")"
  src="$(dirname "$ROOT/$link")/$target"
  [[ -d "$src" ]] || die "symlink $link -> $target: target directory missing"
  rm -f -- "$ROOT/$link"
  cp -r -- "$src" "$ROOT/$link"
  echo "materialised $link -> $target"
done

PREFIX_W="$(cygpath -m "$PKG")"
cd "$ROOT"
meson setup build-win --buildtype=debugoptimized --prefix="$PREFIX_W" \
  -Dr_null=enabled -Da_null=enabled -Dsim=false -Dinstall_relocatable=enabled \
  -Ddocs=disabled -Dshader_transpiler=disabled -Dr_gles30=disabled -Dr_sdlgpu=disabled -Dtests=disabled
meson compile -C build-win
meson install -C build-win --no-rebuild
EXE="$(find "$PKG" -maxdepth 2 -iname 'taisei.exe' | head -n1)"
[[ -f "$EXE" ]] || die "no taisei.exe under $PKG"
EXE_DIR="$(dirname "$EXE")"

# Runtime DLLs from the MSYS2 prefix (ldd prints /ucrt64/bin/<dll> for non-system dependencies).
for _ in 1 2 3; do
  for bin in "$EXE_DIR"/*.exe "$EXE_DIR"/*.dll; do
    [[ -f "$bin" ]] || continue
    { ldd "$bin" || true; } | awk '{print $3}' | { grep -i '^/ucrt64/' || true; } | while read -r dll; do
      [[ -f "$EXE_DIR/$(basename "$dll")" ]] || cp -v "$dll" "$EXE_DIR/"
    done
  done
done

cat > "$EXE_DIR/record.bat" <<'BAT'
@echo off
rem Taisei RSI recording build: dialogue waits are skipped exactly as in the simulator.
rem Play Easy / Reimu / shot A, keyboard only; save the replay when asked (see HUMAN_DEMO_RECORDING.md).
set TAISEI_SIM_SKIP_DIALOG_WAITS=1
cd /d "%~dp0"
start "" "%~dp0taisei.exe" %*
BAT
sed -i 's/$/\r/' "$EXE_DIR/record.bat"
{
  echo "upstream=$REPO_URL"; echo "commit=$COMMIT"
  echo "patch=$(basename "$PATCH") sha256=$PATCH_SHA256"
  echo "msystem=${MSYSTEM:-unknown}"; echo "cc=$(cc --version | head -n1)"
  echo "meson=$(meson --version)"; echo "options=-Dsim=false -Dinstall_relocatable=enabled -Dr_null/-Da_null enabled"
  echo "taisei.exe sha256=$(sha256sum "$EXE" | cut -d' ' -f1)"
} > "$EXE_DIR/BUILD_INFO.txt"
echo "PACKAGE_EXE=$EXE"
find "$PKG" -maxdepth 2 | sort
