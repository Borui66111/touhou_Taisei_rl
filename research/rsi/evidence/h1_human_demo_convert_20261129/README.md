# H1 — human-demonstration converter (tooling; lane A)

Brief: `claude/taisei-rsi-worker-brief-20261129-f.md` task H1, carried unchanged into -g; strategy §8. This is tooling only: no experiment and no hypothesis.
- Code: `research/rsi/human_demo_convert.py`. Tests: `research/rsi/test_human_demo_convert.py`.
- Recording guide for the user: `research/rsi/HUMAN_DEMO_RECORDING.md`.

## What the converter does

It parses a TSR v14 replay (header, stage metadata with checksum, zstd event stream) and resets the rebuilt simulator with the replay's own seed, stage, difficulty, character and shot mode. It then steps one logic frame at a time. Each frame's input is rebuilt from the replay events with the game's own input-flag model (src/player.c):
- press/release set and clear the flags;
- EV_INFLAGS replaces them;
- the movement flags are cleared when a death is realised;
- Bomb/Special presses become one-frame presses.

Per step it writes:
- the 546-feature observation of the pre-step state;
- the 18-way action;
- the skill, shot held, alive/hit/death/Bomb flags, position and logical frame.

It accepts the conversion only if:
- the simulator's re-recorded replay contains exactly the same gameplay events as the input;
- it ends on the replay's EV_OVER frame;
- it reproduces the input's starting conditions (stage metadata).

It refuses evaluation and sealed seeds as training data, gamepad analog input, continues and cheats.

## Acceptance test (brief: "every extracted action must equal the logged action, frame for frame, and every extracted state must match the committed trace")

`validation.json`: **36/36 PASS**.
- 35 of the agent's own committed replays:
  - M3 E7-48700 and the E2 teacher (Stage 1);
  - M7 S1/S2 and the ride-along (Stages 3 and 1);
  - 30 M7 Stage 3 evaluation episodes: teacher, heuristic, E8 children 48600/48700.
- One scripted self-check on training seed 47950 (`selfcheck/skills.*`): 2 Bombs, 2 Specials, focus, shot released on 442 frames.

Over all 92,494 steps (91,969 game frames):
- **0 action mismatches** on game frames;
- 0 position, alive, deaths or logical-frame mismatches;
- all 107 hits at the same step;
- the re-recorded gameplay events are identical for every replay.

The 525 steps after the final frame of a game over don't advance the logical frame. The game processes no input there, so a replay cannot contain those commands; they are reported, not compared. On 30 of them the agent's logged command differed (it is not in the replay).

A stage-practice self-check (`selfcheck/practice.tsr`, seed 47951, 8 lives / 400 power) also converts with an identical round trip and matching starting conditions.

`DATASET_CARD.json` shows the card format (strategy §6) on the validation set. **The validation set is agent data on dev seeds, never training data.**

## Limits (v1)

- One stage per conversion. Later stages of a story run carry resources over, and the simulator can't reproduce their starting conditions yet, so they are refused (the check is automatic).
- Keyboard only.
- No real human replay has been converted yet, so the build and timing compatibility of a human recording (with `TAISEI_SIM_SKIP_DIALOG_WAITS=1`, see the guide) is designed in but untested. The round-trip check is what catches a mismatch.
- The oracle-fatal label rate is not computed by the converter. Run the M16 oracle audit on ≥ 100 states before any training use.
- Only two npz samples are kept (`m3__e7_dagger_seed48700.npz`, `selfcheck__skills_47950.npz`). The others were deleted for size; `validate` regenerates them.

Decisions:
- final validation 92,494; practice self-check 600;
- development runs ≈ 283,700: three earlier full validation passes (89,994 each) while fixing the comparison rule, one first conversion (4,997), the scripted recording and two conversions (7,501), and the practice recording and conversion (1,200);
- total ≈ 376,800 simulator frames. They are replays of committed agent episodes or training seeds 47950/47951; there was no training and no policy evaluation.
- Library sha256 d875a7e4… (same build as E12).
- Reproduce: `python research/rsi/human_demo_convert.py validate --out-dir <dir> --library <lib> --resource-path <res> --extra selfcheck/skills_47950 <E>/selfcheck/skills.tsr <E>/selfcheck/skills.trace.jsonl.gz`.
