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
from windows_live_demo import NORMAL_MODEL, MODEL_SHA, call, ensure_python

PREFLIGHT = """
import ctypes, io, platform, sys
sys.path.insert(0, sys.argv[1])
from hn107_worker import State, API_VERSION, HEADER, MAGIC, policy, serve
import numpy, torch
if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64'):
    raise RuntimeError('Policy interpreter must be x64 Windows Python')
st = State()
st.struct_size = ctypes.sizeof(State)
st.api_version = API_VERSION
st.stage_id = 1
st.player.position.x, st.player.position.y = 240, 480
st.player.previous_position.x, st.player.previous_position.y = 240, 480
st.player.alive = 1
st.player.bombs = 3
payload = bytes(st)
reader = io.BytesIO(HEADER.pack(MAGIC, len(payload)) + payload)
writer = io.BytesIO()
serve(reader, writer, policy(sys.argv[2]))
reply = writer.getvalue()
if len(reply) != 3 or reply[:2] != bytes((0xA1, 0xA2)):
    raise RuntimeError('Policy protocol smoke test failed')
print('HN-107 preflight passed: Python', sys.version.split()[0], 'PyTorch', torch.__version__, 'NumPy', numpy.__version__)
"""


def model_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_policy(python, env):
    print(f"Checking HN-107 with {python}", flush=True)
    result = subprocess.run([str(python), "-c", PREFLIGHT, str(HERE), str(NORMAL_MODEL)],
                            env=env, capture_output=True, text=True, errors="replace", timeout=90)
    if result.returncode != 0:
        raise RuntimeError(f"HN-107 preflight failed with {python}:\n{result.stdout}\n{result.stderr}")
    print(result.stdout.strip(), flush=True)


def choose_python(args, cache, env):
    if args.pinned_env:
        if sys.version_info[:2] != (3, 13):
            raise RuntimeError("Only --pinned-env needs Python 3.13; use your own Python without that flag.")
        candidates = [ensure_python(cache)]
    elif args.python:
        candidates = [args.python.expanduser().resolve()]
    else:
        candidates = [Path(sys.executable)]
        cached = cache / f"venv-{sys.version_info.major}{sys.version_info.minor}" / "Scripts/python.exe"
        if cached.is_file() and cached.resolve() != candidates[0].resolve():
            candidates.append(cached)
    failures = []
    for python in candidates:
        try:
            probe_policy(python, env)
            return python
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            failures.append(str(e))
    raise RuntimeError("\n".join(failures) + "\nUse an x64 Windows Python with working torch and numpy, "
                       "or pass --python PATH_TO_PYTHON_EXE. To install the reference environment, "
                       "run py -3.13 with --pinned-env. Human-only play does not need PyTorch.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--msys-root", type=Path, default=Path(r"C:\msys64"))
    p.add_argument("--game-dir", type=Path, help="Use the extracted Windows full-game build instead of compiling")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--build-only", action="store_true")
    mode.add_argument("--human-only", action="store_true", help="Keep the game unassisted for the whole session")
    mode.add_argument("--check-only", action="store_true", help="Test policy loading and inference without building or launching")
    interpreter = p.add_mutually_exclusive_group()
    interpreter.add_argument("--python", type=Path, help="Existing Python interpreter for HN-107 (torch and numpy installed)")
    interpreter.add_argument("--pinned-env", action="store_true", help="Optional original Python 3.13 reference environment")
    a = p.parse_args()
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        p.error("Use x64 Windows.")
    if sys.version_info < (3, 10):
        p.error("Use Python 3.10 or newer for this launcher.")
    if (a.human_only or a.build_only) and (a.python or a.pinned_env):
        p.error("Policy interpreter options are not used with --human-only or --build-only.")
    cache = Path(os.environ["LOCALAPPDATA"]) / "TaiseiRLDemo"
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ("TAISEI_SIM_RENDER", "TAISEI_HN107_PYTHON", "TAISEI_HN107_WORKER", "TAISEI_HN107_MODEL"):
        env.pop(key, None)
    if not (a.human_only or a.build_only):
        if not NORMAL_MODEL.is_file() or model_digest(NORMAL_MODEL) != MODEL_SHA:
            p.error("Checkpoint missing or hash mismatch.")
        env.update(ATEN_CPU_CAPABILITY="default", MKL_CBWR="COMPAT", ONEDNN_MAX_CPU_ISA="SSE41")
        python = choose_python(a, cache, env)
        if a.check_only:
            return
        env.update(TAISEI_HN107_PYTHON=str(python), TAISEI_HN107_WORKER=str(HERE / "hn107_worker.py"),
                   TAISEI_HN107_MODEL=str(NORMAL_MODEL))
        print("RL enabled: start a Reimu A stage and use Tab to switch control.", flush=True)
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
    if not (game / "taisei.exe").is_file():
        p.error(f"Full-game executable is missing from {game}.")
    print(f"Full game: {game / 'taisei.exe'}", flush=True)
    if a.build_only:
        return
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
