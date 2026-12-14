#!/usr/bin/env bash
# Build the normal Windows game with the optional HN-107 stage controller.
set -euo pipefail
[[ "${MSYSTEM:-}" == UCRT64 ]] || { echo "Run with MSYS2 UCRT64" >&2; exit 1; }
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SIM="$HERE/../sim_rebuild"
SRC="$(realpath -m -- "$1")"
DEST="$(realpath -m -- "$2")"
[[ ! -e "$SRC" && ! -e "$DEST" ]] || { echo "Source and install paths must be new" >&2; exit 1; }
get() { grep -E "^$1=" "$SIM/UPSTREAM_PUBLIC.lock" | cut -d= -f2- | tr -d '\r'; }
URL="$(get REPO_URL)"
PIN="$(get COMMIT)"
PATCH="$SIM/$(get PATCH)"
[[ "$URL" == https://github.com/taisei-project/taisei.git && "$PIN" =~ ^[a-f0-9]{40}$ ]]
printf '%s  %s\n' "$(get PATCH_SHA256)" "$PATCH" | sha256sum -c -
git -c core.autocrlf=false init -q "$SRC"
git -C "$SRC" fetch --depth 1 "$URL" "$PIN"
git -C "$SRC" -c core.autocrlf=false checkout --detach "$PIN"
git -C "$SRC" -c core.autocrlf=false submodule update --init --recursive
while IFS='=' read -r key want; do
  [[ "$key" == SUBMODULE_* ]] || continue
  path="${key#SUBMODULE_}"
  [[ "$(git -C "$SRC/$path" rev-parse HEAD)" == "${want%$'\r'}" ]]
done < "$SIM/UPSTREAM_PUBLIC.lock"
git -C "$SRC" apply --check "$PATCH"
git -C "$SRC" apply "$PATCH"
# Git on Windows can materialize these symlinks as text.
git -C "$SRC" ls-files -s | awk '$1=="120000"{print $4}' | while read -r link; do
  [[ "$link" == subprojects/* && ! -d "$SRC/$link" ]] || continue
  target="$(git -C "$SRC" cat-file -p "HEAD:$link")"
  resolved="$(dirname "$SRC/$link")/$target"
  [[ -d "$resolved" ]]
  rm -f -- "$SRC/$link"
  cp -r -- "$resolved" "$SRC/$link"
done
python "$HERE/patch_stage.py" "$SRC"
cd "$SRC"
meson setup build --buildtype=debugoptimized --prefix="$(cygpath -m "$DEST")" \
  -Dsim=false -Ddeveloper=false -Dinstall_relocatable=enabled -Ddocs=disabled \
  -Dshader_transpiler=disabled -Dr_gles30=disabled -Dr_sdlgpu=disabled -Dtests=disabled
meson compile -C build
meson install -C build --no-rebuild
test -f "$DEST/taisei.exe"
test -n "$(find "$DEST" -name 00-taisei.zip -print -quit)"
for _ in 1 2 3; do
  for bin in "$DEST"/*.exe "$DEST"/*.dll; do
    [[ -f "$bin" ]] || continue
    { ldd "$bin" || true; } | awk '{print $3}' | { grep -i '^/ucrt64/' || true; } | while read -r dll; do
      [[ -f "$DEST/$(basename "$dll")" ]] || cp -- "$dll" "$DEST/"
    done
  done
done
printf 'Full game: %s\n' "$DEST/taisei.exe"
