#!/usr/bin/env python3
"""Bootstrap the Windows HN-107 demo from a repository checkout (no chat files)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
REPO = "Borui66111/touhou_Taisei_rl"
RUN_ID = "49046227537"
ARTIFACT = "taisei-hn107-live-demo-win64-" + RUN_ID
ZIP_NAME = "taisei-hn107-live-demo-win64.zip"
ZIP_SHA = "e6ea92d389e59bfa0a3bf587a27303883fc5096a37da3d974b8121d9b12d25cb"
MODEL_SHA = "37059edd9eeddd192f11fc9cdf14d666dbbf50a0c5f166af23723b4a31262370"
NORMAL_MODEL = ROOT / "release/demo-hn107-20261212/hn107_lineage48600.pt"
RUNNER = ROOT / "my_test/scripts/live_tskill3_demo.py"
PACKAGE = "taisei-hn107-live-demo"


def call(*args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def artifact_package(target):
    gh = shutil.which("gh")
    if not gh:
        raise RuntimeError("GitHub CLI (gh) not found")
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        staging = Path(td)
        call(gh, "run", "download", RUN_ID, "--repo", REPO, "--name", ARTIFACT, "--dir", staging)
        archive = staging / ZIP_NAME
        if not archive.is_file() or digest(archive) != ZIP_SHA:
            raise ValueError("Pinned Windows package SHA-256 mismatch; refusing to extract")
        with zipfile.ZipFile(archive) as z:
            z.extractall(staging / "extracted")  # Only after the archive hash is verified.
        pkg = staging / "extracted" / PACKAGE
        game_files(pkg)
        pkg.rename(target)


def game_files(package):
    libraries = sorted((package / "game").rglob("libtaisei_sim*.dll"))
    assets = sorted((package / "game").rglob("00-taisei.zip"))
    if len(libraries) != 1 or len(assets) != 1:
        raise ValueError(f"Expected exactly one game DLL and one asset archive in {package}")
    return libraries[0], assets[0].parent


def build_package(target, msys):
    bash = msys / "usr/bin/bash.exe"
    if not bash.is_file():
        raise RuntimeError("MSYS2 not installed; see WINDOWS_LIVE_DEMO.md for the rebuild prerequisites")
    env = dict(os.environ, MSYSTEM="UCRT64", CHERE_INVOKING="1")
    with tempfile.TemporaryDirectory(prefix="build-", dir=target.parent, ignore_cleanup_errors=True) as td:
        build = Path(td)
        script = ROOT / "my_test/sim_rebuild/build_windows_live_demo.sh"
        args = [script.as_posix(), (build / "source").as_posix(), (build / "output").as_posix()]
        call(bash, "-lc", "set -e; bash " + " ".join(map(shlex.quote, args)), env=env)
        pkg = build / "output" / PACKAGE
        game_files(pkg)
        pkg.rename(target)


def ensure_package(cache, build, msys):
    target = cache / ("game-local-5441df8" if build else "game-49046227537")
    if target.exists():
        game_files(target)
        return target
    if build:
        build_package(target, msys)
    else:
        try:
            artifact_package(target)
        except (subprocess.CalledProcessError, RuntimeError) as e:
            print(f"Artifact unavailable ({e}); trying the installed MSYS2 source-build tools.", flush=True)
            return ensure_package(cache, True, msys)
    return target


def ensure_python(cache):
    venv = cache / f"venv-{sys.version_info.major}{sys.version_info.minor}"
    python = venv / "Scripts/python.exe"
    if not python.is_file():
        call(sys.executable, "-m", "venv", venv)
    probe = "import torch,numpy; assert torch.__version__.split('+')[0]=='2.9.1' and numpy.__version__=='2.5.5'"
    if subprocess.run([str(python), "-c", probe], capture_output=True).returncode:
        call(python, "-m", "pip", "install", "numpy==2.5.5")
        call(python, "-m", "pip", "install", "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.9.1")
        call(python, "-c", probe)
    return python


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Full deterministic headless Stage 1 Hard parity")
    mode.add_argument("--smoke", action="store_true", help="15-second rendered Windows window check")
    p.add_argument("--stage", type=int, default=1, choices=range(1, 7))
    p.add_argument("--difficulty", type=int, default=2, choices=range(1, 5))
    p.add_argument("--seed", type=int, default=91261214)
    p.add_argument("--build", action="store_true", help="Build the native game locally instead of downloading it")
    p.add_argument("--msys-root", type=Path, default=Path(r"C:\msys64"))
    a = p.parse_args(argv)
    if sys.platform != "win32" or platform.machine().lower() not in {"amd64", "x86_64"}:
        p.error("Run on an x64 Windows desktop, not WSL or a headless runner.")
    if sys.version_info[:2] != (3, 13):
        p.error("Use Python 3.13 (py -3.13) to match the tested Windows dependency set.")
    if not NORMAL_MODEL.is_file() or digest(NORMAL_MODEL) != MODEL_SHA:
        p.error("HN-107 checkpoint missing or checksum mismatch. Pull the canonical research branch.")
    if a.seed in range(43000, 43100):
        p.error("The sealed evaluation seeds are not available to demos.")

    cache = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "TaiseiRLDemo"
    cache.mkdir(parents=True, exist_ok=True)
    python = ensure_python(cache)
    dll, resources = game_files(ensure_package(cache, a.build, a.msys_root))
    run_root = cache / "runs"
    run_root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="verify-" if a.verify else "smoke-" if a.smoke else "demo-", dir=run_root))
    argv = [python, RUNNER, "--library", dll, "--resource-path", resources, "--model", NORMAL_MODEL,
            "--report", out / "run.json"]
    env = dict(os.environ, ATEN_CPU_CAPABILITY="default", MKL_CBWR="COMPAT", ONEDNN_MAX_CPU_ISA="SSE41")
    env.pop("TAISEI_SIM_RENDER", None)
    if a.verify:
        argv += ["--stage", "1", "--difficulty", "3", "--seed", "42152", "--expect-digest", "4971575196514335556"]
    else:
        argv += ["--stage", str(a.stage), "--difficulty", str(a.difficulty), "--seed", str(a.seed), "--fps", "60"]
        env["TAISEI_SIM_RENDER"] = "1"
        if a.smoke:
            argv += ["--max-frames", "900"]
        else:
            argv += ["--keyboard-takeover", "--save-replay", out / "run.tsr"]
    print(f"Run output: {out}", flush=True)
    call(*argv, env=env, timeout=120 if a.smoke else 1200)
    result = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if a.verify and not (result["digest_equal"] and result["cleared"] and result["deaths"] == 0):
        raise RuntimeError("Headless verification did not match the reference clear.")
    if a.smoke and not (result["rendered"] and result["steps"] >= 900):
        raise RuntimeError("Rendered test did not reach the 900-frame mark.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as e:
        sys.exit(f"Demo stopped: {e}. See WINDOWS_LIVE_DEMO.md.")

