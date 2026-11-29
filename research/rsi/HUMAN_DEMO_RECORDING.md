# Recording human demonstrations for Taisei RSI (one page)

Your recorded games (`.tsr` replays) become the highest-quality training data we have (strategy §8). The converter
`research/rsi/human_demo_convert.py` replays each file in the simulator. It keeps a file only if the simulator
re-records exactly the same inputs and reaches the same end frame, so a file recorded under the wrong settings is
rejected and can't corrupt the data. Please follow these settings.

## 1. Use the matching game build

- **Build:** Taisei from public commit `5668c41b` plus the project patch (`my_test/sim_rebuild/`), i.e. the same
  source as the simulator. Either:
  - **Linux/WSL2:** `bash my_test/sim_rebuild/build_rebuilt_sim.sh`, then run `build/src/taisei` from that checkout
    (WSLg provides the window);
  - **Windows (recommended, nothing to build):** download the ready package `taisei-rsi-recording-win64.zip`
    from the GitHub Actions workflow **"RSI Windows recording build"** (`.github/workflows/rsi-windows-recording.yml`,
    branch `research/rsi-automation-v1`; run → *Artifacts* → `taisei-rsi-recording-win64-<run id>`; artifacts are
    kept 90 days, and the workflow can be re-run to make a fresh one). Check the zip's sha256 against the
    `.zip.sha256` file next to it, unzip it anywhere, and start the game by double-clicking **`record.bat`** (it sets
    `TAISEI_SIM_SKIP_DIALOG_WAITS=1` and starts `taisei.exe`). Built by CI from the same commit and patch as the
    simulator (MSYS2 UCRT64; vendored openlibm, which keeps replays portable). In CI, the packaged exe plays back
    agent replays recorded by the Linux simulator with no desync, and rejects one-key-tampered copies at the same
    frame and checksum as the Linux build (`evidence/h2_windows_recording_20261129/`).
  - **Windows, alternative:** WSL2 with the Linux build above (WSLg provides the window), or a native build of the
    same commit with the same patch (`my_test/sim_rebuild/build_windows_recording.sh` in an MSYS2 UCRT64 shell).
  - An official release of another version may record compatible files but can play differently. The converter
    detects that and refuses the file.
- **Before starting the game, set** `TAISEI_SIM_SKIP_DIALOG_WAITS=1` (the Windows package's `record.bat` does this for you). The simulator skips dialogue waits, so the
  game must too, or every frame after the first dialogue is shifted.
  - PowerShell: `$env:TAISEI_SIM_SKIP_DIALOG_WAITS=1; .\taisei.exe`
  - bash: `TAISEI_SIM_SKIP_DIALOG_WAITS=1 ./taisei`

## 2. What to play

- **Easy, Reimu, shot type A** (the agent's setting).
- Either **Stage Practice → Stage 1**, or **Start Game** from the main menu.
  - A Start Game run can continue past Stage 1, but v1 converts only its first stage: later stages carry lives
    and power over, and the simulator can't start there yet.
- **Keyboard only.** Unplug or disable gamepads; analog-stick input is refused.
- Arrows = move, Shift = focus, Z = shoot, X = Bomb, C = Special. Bombs and Specials are welcome: when to use
  them is something we want to learn from you.
- **Don't:** use continues or cheat keys (refused); pause unless you must (pausing is handled, but avoid it if you can).
- Dying and game overs are fine. Play naturally: we want good dodging, not perfect runs. **10–20 Stage 1 runs**
  are a useful first batch; more is better.

## 3. Save and hand over

- When the game asks **"Save replay?"** at the end, say yes. Replays are listed in the game's *Replays* menu. On
  disk they are `.tsr` files in Taisei's storage folder under `replays/` (on Windows: `%APPDATA%\taisei\replays\`;
  paste `%APPDATA%\taisei` into the Explorer address bar; if it is not there, look for a `taisei` folder under
  `%APPDATA%` or `%LOCALAPPDATA%`).
- Copy the `.tsr` files into one folder and share it (attach it, or connect the folder in the Claude desktop app).
- The agent runs `python research/rsi/human_demo_convert.py convert <file.tsr> --out-prefix <name> --library
  <libtaisei_sim.so>` per file, then builds a `DATASET_CARD.json`.

## Seeds (nothing to do)

The game picks a random 64-bit RNG seed for each run and stores it in the replay; you can't choose it, and you
don't need to.

- The converter **refuses** replays whose seed is an evaluation seed (**42152–42167**) or a sealed final seed
  (**43000–43099**). With random seeds the chance of hitting one is about 10⁻¹⁷.
- The experiments' own training seeds (PPO 47000–47999; DAgger blocks within 50500–55730) don't conflict with
  human data either.

## What the converter checks (for the curious)

The converter was validated on 35 of the agent's own committed replays (M3 and M7; Stages 1 and 3) plus a scripted
replay with Bombs, Specials and released shot (`evidence/h1_human_demo_convert_20261129/`). On every file:

- the actions extracted from the replay equal the logged actions on every game frame;
- positions, alive flags and death frames equal the committed traces;
- re-recording reproduces the input events exactly.

A human replay gets the same round-trip test before it is used.
