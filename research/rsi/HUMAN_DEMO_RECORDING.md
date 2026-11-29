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
  - **Windows:** a native build of the same commit with the same patch (see `my_test/README_WINDOWS.md`).
  - An official release of another version may record compatible files but can play differently. The converter
    detects that and refuses the file.
- **Before starting the game, set** `TAISEI_SIM_SKIP_DIALOG_WAITS=1`. The simulator skips dialogue waits, so the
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
  disk they are `.tsr` files in Taisei's storage folder under `replays/` (on Windows, under your user
  `AppData\Roaming` Taisei folder).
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
