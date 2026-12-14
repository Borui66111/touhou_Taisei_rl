#!/usr/bin/env python3
"""Build and launch the normal Windows Taisei game with optional HN-107."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from windows_live_demo import NORMAL_MODEL, MODEL_SHA, call, digest, ensure_python

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--msys-root", type=Path, default=Path(r"C:\msys64"))
    p.add_argument("--game-dir", type=Path, help="Use the extracted Windows full-game build instead of compiling")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--human-only", action="store_true", help="Keep the game unassisted for the whole session")
    a = p.parse_args()
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64") or sys.version_info[:2] != (3, 13):
        p.error("Use x64 Windows and Python 3.13.")
    if not a.human_only and digest(NORMAL_MODEL) != MODEL_SHA:
        p.error("Checkpoint hash mismatch.")
    cache = Path(os.environ["LOCALAPPDATA"]) / "TaiseiRLDemo"
    cache.mkdir(parents=True, exist_ok=True)
    stamp = hashlib.sha256()
    sources = sorted(HERE.glob("*.c")) + sorted(HERE.glob("*.h")) + [HERE / "patch_stage.py", HERE / "build_full_windows.sh",
               HERE.parent / "sim_rebuild" / "UPSTREAM_PUBLIC.lock"]
    for f in sources:
        stamp.update(f.read_bytes())
    game = a.game_dir.resolve() if a.game_dir else cache / ("full-game-" + stamp.hexdigest()[:12])
    if a.game_dir and not (game / "taisei.exe").is_file():
        p.error("--game-dir must contain the full-game taisei.exe.")
    if not game.exists():
        bash = a.msys_root / "usr/bin/bash.exe"
        if not bash.is_file():
            p.error("First build requires MSYS2 UCRT64 and its build packages; see FULL_GAME.md.")
        with tempfile.TemporaryDirectory(prefix="full-build-", dir=cache, ignore_cleanup_errors=True) as td:
            build = Path(td)
            args = [HERE / "build_full_windows.sh", build / "src", build / "game"]
            shell = "bash " + " ".join(shlex.quote(f.as_posix()) for f in args)
            call(bash, "-lc", shell, env=dict(os.environ, MSYSTEM="UCRT64", CHERE_INVOKING="1"))
            (build / "game").rename(game)
    print(f"Full game: {game / 'taisei.exe'}", flush=True)
    if a.build_only:
        return
    env = dict(os.environ)
    for key in ("TAISEI_SIM_RENDER", "TAISEI_HN107_PYTHON", "TAISEI_HN107_WORKER", "TAISEI_HN107_MODEL"):
        env.pop(key, None)
    if not a.human_only:
        python = ensure_python(cache)
        env.update(TAISEI_HN107_PYTHON=str(python), TAISEI_HN107_WORKER=str(HERE / "hn107_worker.py"),
                   TAISEI_HN107_MODEL=str(NORMAL_MODEL), ATEN_CPU_CAPABILITY="default",
                   MKL_CBWR="COMPAT", ONEDNN_MAX_CPU_ISA="SSE41")
    profile = cache / "full-game-profile"
    profile.mkdir(exist_ok=True)
    try:
        with (profile / "config").open("x", encoding="utf-8") as f:
            f.write("fullscreen = 0\nfocus_loss_pause = 1\n")
    except FileExistsError:
        pass
    env["TAISEI_STORAGE_PATH"] = str(profile)
    call(game / "taisei.exe", cwd=game, env=env)

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
        sys.exit(f"Full game stopped: {e}. See FULL_GAME.md.")
