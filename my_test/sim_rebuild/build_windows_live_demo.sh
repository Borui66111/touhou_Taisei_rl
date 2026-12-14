#!/usr/bin/env bash
# Live demo package for Windows: the research simulator library (public Taisei 5668c41b + the pinned reconstruction
# patch, exactly as build_rebuilt_sim.sh verifies it) plus 0002-sim-render-mode.patch, built as libtaisei_sim.dll with
# the gl33 renderer, packaged with the TSKILL3 runner (my_test/scripts/live_tskill3_demo.py + my_test/native_rl) and the
# HN-107 checkpoints (release/demo-hn107-20261212). Run from .github/workflows/rsi-live-demo-windows.yml (MSYS2 UCRT64).
#
# 0002 changes nothing in game logic: with TAISEI_SIM_RENDER unset the library is the research simulator; with
# TAISEI_SIM_RENDER=1 it keeps a real window + gl33 renderer and draws every logic frame after it has run, and filters
# out real keyboard / mouse / pad input. The workflow checks both claims by digest (see the workflow).
#
# Usage: build_windows_live_demo.sh CHECKOUT_DIR PACKAGE_DIR
# Output: PACKAGE_DIR/taisei-hn107-live-demo/ (game/, runner/, models/, run_demo.bat, README.txt, BUILD_INFO.txt)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(cd -- "$SCRIPT_DIR/../.." && pwd -P)"
LOCK_FILE="$SCRIPT_DIR/UPSTREAM_PUBLIC.lock"
RENDER_PATCH="$SCRIPT_DIR/0002-sim-render-mode.patch"
RENDER_PATCH_SHA256="33ed66930e277293090d57c44ed4e4b23e528d2ed2cbddef71dee380b905ada0"
RELEASE="$REPO/release/demo-hn107-20261212"
ROOT="$(realpath -m -- "$1")"
PKG_ROOT="$(realpath -m -- "$2")"
PKG="$PKG_ROOT/taisei-hn107-live-demo"

die() { echo "ERROR: $*" >&2; exit 1; }
lock() { grep -E "^$1=" "$LOCK_FILE" | head -n1 | cut -d= -f2- | tr -d '\r'; }

REPO_URL="$(lock REPO_URL)"; COMMIT="$(lock COMMIT)"
PATCH="$SCRIPT_DIR/$(lock PATCH)"; PATCH_SHA256="$(lock PATCH_SHA256)"
[[ "$REPO_URL" == "https://github.com/taisei-project/taisei.git" ]] || die "unexpected REPO_URL $REPO_URL"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || die "malformed COMMIT"
[[ "$(sha256sum "$PATCH" | cut -d' ' -f1)" == "$PATCH_SHA256" ]] || die "patch sha256 mismatch (CRLF checkout?)"
[[ "$(sha256sum "$RENDER_PATCH" | cut -d' ' -f1)" == "$RENDER_PATCH_SHA256" ]] || die "render patch sha256 mismatch"
(cd "$RELEASE" && sha256sum -c SHA256SUMS) || die "release checkpoints do not match SHA256SUMS"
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
git -C "$ROOT" apply --check "$RENDER_PATCH"
git -C "$ROOT" apply "$RENDER_PATCH"
printf 'Verified public Taisei %s @ %s + %s + %s\n' "$REPO_URL" "$COMMIT" "$(basename "$PATCH")" "$(basename "$RENDER_PATCH")"

# Git on Windows checks symlinks out as small text files; materialise Taisei's subprojects symlinks (as the
# recording build does) so meson finds the vendored openlibm (replay / cross-platform determinism).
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

GAME="$PKG/game"
PREFIX_W="$(cygpath -m "$GAME")"
cd "$ROOT"
meson setup build-win --buildtype=debugoptimized --prefix="$PREFIX_W" \
  -Dr_null=enabled -Da_null=enabled -Dsim=true -Dinstall_relocatable=enabled \
  -Ddocs=disabled -Dshader_transpiler=disabled -Dr_gles30=disabled -Dr_sdlgpu=disabled -Dtests=disabled
meson compile -C build-win
meson install -C build-win --no-rebuild
DLL="$(find "$GAME" -iname 'libtaisei_sim*.dll' | head -n1)"
[[ -f "$DLL" ]] || die "no libtaisei_sim DLL under $GAME"
BIN_DIR="$(dirname "$DLL")"
RES="$(dirname "$(find "$GAME" -iname '00-taisei.zip' | head -n1)")"
[[ -d "$RES" ]] || die "no 00-taisei.zip under $GAME"

# Runtime DLLs from the MSYS2 prefix next to the simulator DLL (ldd prints /ucrt64/bin/<dll> for non-system deps).
for _ in 1 2 3; do
  for bin in "$BIN_DIR"/*.exe "$BIN_DIR"/*.dll; do
    [[ -f "$bin" ]] || continue
    { ldd "$bin" || true; } | awk '{print $3}' | { grep -i '^/ucrt64/' || true; } | while read -r dll; do
      [[ -f "$BIN_DIR/$(basename "$dll")" ]] || cp -v "$dll" "$BIN_DIR/"
    done
  done
done

mkdir -p "$PKG/runner/my_test/native_rl" "$PKG/runner/my_test/scripts" "$PKG/runner/research/rsi" "$PKG/models"
cp "$REPO"/my_test/native_rl/*.py "$PKG/runner/my_test/native_rl/"
# env.py imports the E2 risk model for its reward shaping (report only; never used for the action).
cp "$REPO/research/rsi/risk_aware_teacher.py" "$PKG/runner/research/rsi/"
cp "$REPO/my_test/scripts/live_tskill3_demo.py" "$PKG/runner/my_test/scripts/"
cp "$RELEASE"/hn107_lineage*.pt "$RELEASE/SHA256SUMS" "$RELEASE/manifest.json" "$PKG/models/"

DLL_REL="game${DLL#$GAME}"; RES_REL="game${RES#$GAME}"
DLL_REL="${DLL_REL//\//\\}"; RES_REL="${RES_REL//\//\\}"
cat > "$PKG/run_demo.bat" <<BAT
@echo off
rem HN-107 live demo: the learned policy plays Taisei in a real window, one decision per frame.
rem Usage: run_demo.bat [STAGE 1-6] [DIFFICULTY 1 Easy,2 Normal,3 Hard,4 Lunatic] [SEED] [MODEL]
rem Default: Stage 1 Hard, dev seed 42152, models\\hn107_lineage48600.pt (a verified clear with 0 deaths).
rem Needs Python 3.10+ with: pip install torch==2.9.1 numpy
setlocal
cd /d "%~dp0"
set STAGE=%~1
if "%STAGE%"=="" set STAGE=1
set DIFF=%~2
if "%DIFF%"=="" set DIFF=3
set SEED=%~3
if "%SEED%"=="" set SEED=42152
set MODEL=%~4
if "%MODEL%"=="" set MODEL=models\\hn107_lineage48600.pt
set TAISEI_SIM_RENDER=1
python runner\\my_test\\scripts\\live_tskill3_demo.py --library "$DLL_REL" --resource-path "$RES_REL" --model "%MODEL%" --stage %STAGE% --difficulty %DIFF% --seed %SEED% --fps 60 --save-replay "last_run.tsr" --report "last_run.json"
endlocal
BAT
sed -i 's/$/\r/' "$PKG/run_demo.bat"

cat > "$PKG/README.txt" <<TXT
Taisei HN-107 live demo (Taisei RSI project, research/rsi-automation-v1)

What this is
  The learned policy HN-107 (experiment M110; release/demo-hn107-20261212) playing Taisei by itself in a real game
  window: no shield, no Bomb rule, no lookahead; it picks its own Bombs. Every frame the runner reads the game state,
  builds the 612 TSKILL3 inputs with the research code, and sends the policy's move + skill to the game.
  The game is the research simulator library (public Taisei 5668c41b + the reconstruction patch) with
  0002-sim-render-mode.patch, which only adds drawing to a window; gameplay is identical to the evaluations.

Run
  1. Install Python 3.10+ and:  pip install torch==2.9.1 numpy
  2. Double-click run_demo.bat  (Stage 1 Hard, seed 42152), or e.g.:
       run_demo.bat 1 2 42153      Stage 1 Normal, seed 42153
       run_demo.bat 3 1 42157      Stage 3 Easy, seed 42157
  Keyboard and mouse input are ignored on purpose (the policy is the only player). Close the window to stop.
  last_run.json reports frames, deaths, cleared and the game digest; last_run.tsr is a replay of the run.

Matches the research numbers
  A run on a dev seed (42152-42167) reproduces the committed evaluation episode exactly (same game digest); the
  GitHub workflow that built this package checked that on Windows. Example: Stage 1 Hard seed 42152, lineage 48600
  -> cleared, 0 deaths, 12,967 frames, digest 4971575196514335556.
  Sealed seeds 43000-43099 are refused.

Files
  game\\     libtaisei_sim.dll + runtime DLLs + game data
  runner\\   live_tskill3_demo.py and the research feature code (my_test/native_rl)
  models\\   hn107_lineage48500/48600/48700.pt + SHA256SUMS + manifest.json
TXT
sed -i 's/$/\r/' "$PKG/README.txt"

{
  echo "upstream=$REPO_URL"; echo "commit=$COMMIT"
  echo "patch=$(basename "$PATCH") sha256=$PATCH_SHA256"
  echo "render_patch=$(basename "$RENDER_PATCH") sha256=$RENDER_PATCH_SHA256"
  echo "msystem=${MSYSTEM:-unknown}"; echo "cc=$(cc --version | head -n1)"
  echo "meson=$(meson --version)"; echo "options=-Dsim=true -Dinstall_relocatable=enabled -Dr_null/-Da_null enabled (gl33 default)"
  echo "libtaisei_sim.dll=$DLL_REL sha256=$(sha256sum "$DLL" | cut -d' ' -f1)"
  echo "resources=$RES_REL"
  echo "runner sha256=$(sha256sum "$PKG/runner/my_test/scripts/live_tskill3_demo.py" | cut -d' ' -f1)"
} > "$PKG/BUILD_INFO.txt"
echo "PACKAGE_DLL=$DLL"
echo "PACKAGE_RES=$RES"
find "$PKG" -maxdepth 2 | sort
