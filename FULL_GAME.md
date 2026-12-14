# Full Taisei app with optional HN-107

This is the normal Taisei executable and input loop, not the lightweight simulator window. Keep [the lightweight Windows demo](WINDOWS_LIVE_DEMO.md) for deterministic verification, one-command stage runs, and the existing prebuilt DLL. The two paths use the same pinned HN-107 lineage 48600 checkpoint.

## Local Windows worker

Use the `main` checkout on x64 Windows. If using the sparse checkout in the lightweight guide, include this path before building:

```powershell
git sparse-checkout add '/my_test/full_game/'
py -3.13 my_test/full_game/start_full_game.py
```

This target needs the **MSYS2 UCRT64** toolchain and packages listed in the [source-build prerequisites](WINDOWS_LIVE_DEMO.md#if-the-github-actions-download-has-expired). The launcher builds once from the pinned Taisei source and caches a separate full executable in `%LOCALAPPDATA%\TaiseiRLDemo`. It does not replace the lightweight demo or an existing Taisei installation. Use `--build-only` for a compile check, or `--human-only` to run without a policy process. For a custom MSYS2 install pass `--msys-root`.

If a Windows build artifact is available from the **Full Taisei game (Windows)** GitHub workflow, extract its `full-game` folder, then pass it to the same launcher as `--game-dir PATH\TO\full-game`. The checkout supplies the policy code and checkpoint. Use only the build from this project's GitHub Actions run.

## Play

- Use Taisei's normal menus, audio, graphics options, pause, and replay UI. The first run starts windowed with pause on focus loss. The dedicated full-game profile remembers changes.
- Start a story game or normal stage practice as **Reimu A**. You control the game initially. Once the policy is ready, **tap Tab** to switch to HN-107 and tap again to resume normal human controls. Native pause still works. Policy play is suspended during pause, dialogs, and replay playback. Advance dialog normally.
- This is not an evaluation harness. Full-game menu choices, stage state, campaign carry-over, or human intervention can change the result. Do not compare a full-game run directly with a headless research digest.
- If the policy process fails or stops answering, the game returns control to you. You can still play the game without the model using `--human-only`.

## Acceptance

Linux native rendering and synthetic Tab handover were checked against the pinned source. This is a source-build entry point; it does not claim a verified Windows binary. On the laptop the worker should verify: main menu opens; a Reimu A stage starts; Escape opens the original pause menu; switching windows and returning is safe; Tab changes who controls the ship both ways. No research jobs, experimental checkpoints, or sealed evaluation runs are involved.
