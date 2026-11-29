# H2: Windows recording build and verify-replay check

Brief 2026-11-29-h, task H2 (lane B; tooling only). Ledger event T-20261128-104.

## What was built

The workflow `.github/workflows/rsi-windows-recording.yml` runs on GitHub-hosted `windows-latest` with MSYS2 UCRT64. It triggers on manual dispatch, or on a push that changes one of its own three files.

`my_test/sim_rebuild/build_windows_recording.sh` builds the game:

- It starts from a fresh clone of public Taisei `5668c41b`, checks the pinned submodules, checks the patch sha256, and applies `0001-libtaisei_sim-taisei-sim-ABI-v1-reconstruction.patch`. These are the same checks as `build_rebuilt_sim.sh`.
- Git on Windows checks symlinks out as text files, so it copies `subprojects/{openlibm,koishi,basis_universal}` in place of the symlinks. Taisei's vendored openlibm is what keeps replays portable.
- It builds with `-Dsim=false`. The patch's hooks are compiled into the game either way.
- Renderers: gl33 for play; null renderer and null audio for headless verification, as in the Linux build.
- It makes a relocatable install, copies the MSYS2 runtime DLLs, and adds `record.bat`, which sets `TAISEI_SIM_SKIP_DIALOG_WAITS=1` and starts `taisei.exe`.

## Accepted run

Workflow run **46273134839**, job 141378334306, commit 62f9b2d: **success**. It took 3 min, of which the build was 1 min 41 s.

| Item | Value |
|---|---|
| Artifact | `taisei-rsi-recording-win64-46273134839`, id 15315296514, 217,490,777 B, kept 90 days |
| Artifact digest (GitHub) | `sha256:cd8afbb7ba542ad232fa7180357e237582a27c2406d238fa698b1727fb292ad2` |
| Package `taisei-rsi-recording-win64.zip` sha256 | `a1a8c0ada12f78f7f9d5e80cb9fff903cd8afe014ed0c6436ff3876d10cd943f` |
| `taisei.exe` sha256 | `2937aab2132fe257d008fd4f469a2255b8b7d51fab072b28a0e9b8ce698b7875` |
| Python | 3.14.10 (`compression.zstd`) |

## Verify-replay result

The packaged exe ran `--verify-replay` headless, with `TAISEI_SIM_SKIP_DIALOG_WAITS=1` and dummy SDL video/audio, via `research/rsi/h2_windows_verify.py` → `m3_replay_gate.py verify`. The result is in `windows_verify.json`, extracted verbatim from the job log.

| Case | Expected | Windows | Linux reference |
|---|---|---|---|
| teacher `e2_risk_teacher.tsr` (M3) | rc 0, no desync | **rc 0** | rc 0 |
| `e7_dagger_seed48700.tsr` (M3) | rc 0, no desync | **rc 0** | rc 0 |
| `e7_tampered_event.tsr` (M3 control) | rc ≠ 0 | **rc 1**, desync at frame 1200, `0x5cb1 != 0x5823` | rc 1, same frame and values |
| one-key tamper of the teacher (sha 66020129…) | rc ≠ 0 | **rc 1**, desync at frame 1200, `0xa6f2 != 0x3b3f` | rc 1, same frame and values |

The Linux reference is `linux_reference_verify.json`, run with this session's Linux build of the same source.

The Windows exe plays back replays recorded by the Linux simulator with no desync. On the tampered copies it reports the same desync frame and the same checksum values as the Linux build. So the Windows game and the simulator agree at the replay-checksum level on these files.

## Limits

- **Not tested:** an interactive Windows session. There is no display or GPU in CI, so the gl33 window, keyboard input, the replay save dialog and the replay folder path were not exercised. The `%APPDATA%\taisei\replays` location in the guide follows Taisei's default storage path and is unverified. The first human `.tsr` file is the real test, and `human_demo_convert.py` refuses any file whose re-recording differs.
- **Artifact not re-downloaded:** this session has no artifact-download API. The package hashes above come from the CI log and from GitHub's artifact digest; they were not re-hashed here.
- **Partial job log:** `windows_job_141378334306.log.gz` holds the last 3,000 lines of the job log. The full log is on the run page.
- **Runner time:** runs 46271142035 (failed: openlibm symlink), 46272185630 (failed: DLL-copy pipefail) and 46273134839 (green) used about 10 Windows runner-minutes in total. Each push also triggered `rsi-rebuilt-sim` (Linux, about 6 min) because its path filter covers `my_test/sim_rebuild/`. The total is far below the 2 runner-hour budget.
