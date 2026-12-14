# Windows HN-107 live demo

**Local worker assignment:** Start from this GitHub checkout, set up the pinned Windows demo, verify it, and run it in the laptop's interactive desktop. Keep the user out of the setup loop. Do not start training, pick a new champion, or use sealed seeds. No chat attachment or old Windows controller is needed.

## 1. Get the current checkout

On x64 Windows, use Git, Python 3.13 (the Windows `py` launcher), and the GitHub CLI authenticated to this repo (`gh auth status`). Use the existing authorized login; if sign-in is needed, use `gh auth login`, not a token pasted into chat. If a tool is missing, install it from its official distribution, or use Winget packages `Git.Git`, `Python.Python.3.13`, and `GitHub.cli`. Reopen PowerShell after an install. No GPU or global Python packages are required.

For a fresh clone (avoid downloading the full research evidence tree):

```powershell
git -c core.longpaths=true clone --single-branch --branch main --filter=blob:none --sparse https://github.com/Borui66111/touhou_Taisei_rl.git
cd touhou_Taisei_rl
git sparse-checkout set --no-cone '/README.md' '/WINDOWS_LIVE_DEMO.md' '/my_test/scripts/' '/my_test/native_rl/' '/my_test/sim_rebuild/' '/release/demo-hn107-20261212/' '/research/rsi/risk_aware_teacher.py'
```

For an existing clean demo checkout on `main`, use `git pull --ff-only origin main`. If it is on an old branch, switch to `main` first. Never reset a dirty or divergent checkout. Research jobs stay on `research/rsi-automation-v1`; the demo does not require changing any research worker settings.

## 2. Verify and run

Run these from the repository root, on the interactive Windows desktop:

```powershell
py -3.13 my_test/scripts/windows_live_demo.py --verify
py -3.13 my_test/scripts/windows_live_demo.py --smoke
py -3.13 my_test/scripts/windows_live_demo.py
```

The first command creates a private virtual environment with CPU PyTorch 2.9.1 and NumPy 2.5.5, downloads and checks the pinned game package, checks the repo's checkpoint, and verifies a known Stage 1 Hard evaluation. A pass is a zero-death clear with matching digest `4971575196514335556`.

The second command opens a real game window for 900 frames. The worker should **see** the player moving and shooting, not just see a process running. The original Windows CI matched the headless reference but its advisory window test timed out. Treat the local window check as a separate required gate. Do not claim a Windows live demo if only headless verification passes.

The last command runs HN-107 lineage 48600 on **Stage 1 Normal**, seed **91261214** (the full recorded demo seed), in the rendered game. It is live policy inference, not replay playback, and has no simulator shield or Bomb rule. Change the run explicitly with `--stage`, `--difficulty` (1 Easy, 2 Normal, 3 Hard, 4 Lunatic), and `--seed`.

- Default: RL plays. **Tap Tab** in the window to switch to human control; tap again to switch back. Losing focus returns control to RL.
- Human mode: arrows move, Shift focuses, X bombs, C triggers Special. Shooting stays automatic.
- Save the path printed by the launcher. Per-run `run.json` and `run.tsr` go under `%LOCALAPPDATA%\TaiseiRLDemo\runs`. The JSON separates human and RL frames. Do not cite a mixed run as a model-only benchmark.
- The worker's completion check is a visible Windows window, a completed run report and replay, and a quick Tab-on / arrows / Tab-off check. For parity, use the separate headless command without takeover. Report the exact error if the window or keyboard check fails.

## If the GitHub Actions download has expired

The fast path is pinned to [artifact 16647412859](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/49046227537/artifacts/16647412859), expiring January 12, 2027. The launcher keeps verified extracted files locally. If there is no cached package and the download is unavailable, it falls back to building the pinned public Taisei source using MSYS2 UCRT64. You can explicitly select that path with `--build`. This does not require Actions access or a release.

Install [MSYS2](https://www.msys2.org/) to `C:\msys64` (or pass `--msys-root`). In its **UCRT64** shell, update MSYS2 per its installer and install the same build dependencies as CI:

```bash
pacman -S --needed git zip unzip mingw-w64-ucrt-x86_64-{gcc,meson,ninja,pkgconf,cmake,python,python-pip,sdl3,freetype,libwebp,zstd,zlib,libpng,openssl,opusfile,mesa}
for p in cglm libunibreak gettext-tools; do
  pacman -S --needed --noconfirm "mingw-w64-ucrt-x86_64-$p" || echo "Optional $p unavailable; builder will use its fallback if needed"
done
python -c "import compression.zstd" || python -m pip install --break-system-packages backports.zstd
```

Then return to PowerShell and add `--build` to the verify, smoke, and demo commands so all three select the same locally built package. The builder verifies the upstream commit, submodules, patches and model checksums before compiling. Do not bypass those checks or substitute a legacy executable.
