# M47: re-render of the first Stage 1 clear with a swap-indexed capture (brief 2026-11-30-f, task M47)

Preregistration: ledger `T-20261128-150` (commit 2c36a34). Result: the next ledger event citing M47.
Driver: `research/rsi/m47_clear_swap_render.py` (pure tests: `test_m47_clear_swap_render.py`, CI-registered).
Probe: `research/rsi/m5_frame_probe.c` gained an **opt-in** swap mode (`M5_CAPTURE_SWAPS`, `M5_SWAP_TAIL`,
`M5_SWAP_MAX`, `M5_SWAP_EXIT`; off unless `M5_CAPTURE_SWAPS` is set). The frame-keyed `M5_CAPTURE` path, its
file names and its log records are unchanged.
Episode, build and protocol as M46: the committed `m37_teacher_policy_20261130/eval/s1_m3/42160.tsr`
(sha256 `3f8da957…`), the **v3-m3 teacher policy** (handcrafted, not a learned agent), Stage 1 Easy, Reimu A,
dev seed 42160; committed report 0 deaths, won = cleared = true, 12,575 frames.

## Acceptance: **PASS** — outcome **CLEAR_SCREEN_NOT_DRAWN**

In the brief's words: **clear confirmed by the boss-defeat frame + the sim's WON status; results screen not drawn
in replay mode.** The final post-boss screen the game draws is now captured: a 15-swap fade to black of the last
stage frame.

| check (preregistered in T-150) | result |
|---|---|
| (1) Pipeline identity (re-sim through M37's unchanged episode child) | **PASS**: trace and report = committed (12,575/12,575 decisions, 0 action / 0 row mismatches); trace and observer rows byte-identical (decompressed) to M46's resim files |
| (2) `taisei --verify-replay` on the committed `.tsr` | **PASS**: rc 0, no desync line |
| (3) One-key tamper (EV_PRESS at frame 1006) | **PASS**: rc 1, `Frame 1200: replay desync detected! 0x7f01 != 0xf6d3` (same as M46) |
| (4) Mapping: unique sim→game offset 0, positions / projectiles / lasers on every logged frame, B and D logged | **PASS**: offset **0**; **12,561/12,561** stage-active game frames match (≤ 1e-3 px, projectile count, lasers 0 = 0); B = 7441 and D = 12451 logged. C = 12576 not logged (reported, not required): the game's counter stops at 12561 |
| (5) Swap capture from D: ≥ 5 swaps with frames ≥ D, contiguous, end covered, every swap after the last counter change captured | **PASS**: 125 swap captures (swaps 12452–12576, contiguous, all with global.frames ≥ 12451); the last swap the probe logged (12576) is captured; the counter last changed at swap 12562 and all 15 swaps from there to the end are captured; tail (180) not exhausted, cap (600) not hit |
| (6) Frame-keyed regression vs M46 | **PASS**: the same 597 frame-keyed captures as M46's committed list (set identical). Pixel identity 0/597 (report only): the HUD prints a live fps counter (`… fps` bottom-left / bottom-right), so pixels differ between sessions |

## What the final swaps show (decoded back-buffer frames, gl33 / Mesa llvmpipe)

- `render/swap_0012452_f012451.png` … `swap_0012561_f012560.png`: normal stage play after the boss defeat
  (items being collected, HUD score 706,808, 2 lives, Easy).
- `render/swap_0012562_f012561.png`: the first swap whose counter is frozen; normal play, no clear overlay.
- `render/swap_0012563…12576_f012561.png` and `render/frozen_tail_contact_sheet.png`: the same last frame
  fading **linearly to black** (mean pixel value 99.1 → 92.0 → … → 7.1 → 0.0 in 14 equal steps).
  `swap_0012576` is fully black. Then playback ends (game rc 0, 724 s wall).
- No "Stage Clear!" table, bonus table or results screen appears in any captured swap.
- `render/swap_tail_clip.mp4`: all 125 swap captures at 60 fps (2.1 s). Overlays (`overlay_swap_*`) put the
  traced player position (green) on the Reimu sprite for the stage-active swaps.

## Why the clear screen is not drawn (source, Taisei 5668c41b + the sim patch)

- In replay playback, `stage.c:1043-1053` ends the stage when `global.frames == last_event.frame - FADE_TIME`
  (`FADE_TIME = 15`, `menu/menu.h:21`) with `stage_finish(GAMEOVER_DEFEAT)`, which sets
  `GAMEOVER_TRANSITIONING` and starts a `TransFadeBlack` transition (`stage.c:843-846`). While transitioning,
  `global.frames` no longer advances (`stage.c:1024`). This is the 15-swap fade observed here (12576 − 15 = 12561).
- The sim declares the episode WON on the first frame of `GAMEOVER_SCORESCREEN` and stops recording there
  (patch: `status_from_gameover`, "the score screen is purely cosmetic"). The game draws the clear screen only
  `GAMEOVER_SCORE_DELAY = 60` frames after that (`stage.c:1056-1062`, `stage_display_clear_screen`).
- So a sim-recorded replay ends before the clear screen exists, and replay playback cuts the last 15 recorded
  frames as well. The clear rests on the simulator's WON status, the verified replay, and the rendered
  "Spell Card captured!" boss-defeat frame (M46, `m46_clear_render_20261130/render/frame_012451_defeat+0.png`).
  Showing the results screen would need a live (non-replay) playback or a replay that runs ≥ 60 frames past the
  score-screen start; neither is done here, and no input was faked.

## Budget

Simulator decisions: **12,575** (one re-simulation; cap 50k). The `.tsr` was played 3 times in the game
executable (2 verifies, 1 render of 724 s). Engineering check before the preregistration (not evidence): the
probe's swap mode on the committed M3 teacher `.tsr` (5 swap captures, then exit). validate_rebuilt_sim on this
build: 5/5 checks PASS (`validate_rebuilt_sim.log`). Library sha256 `28ff1709…`, patched `build/src/taisei`
sha256 `e0fe6b66…`, X11 SDL3 taisei-3.4.12 built locally, probe `.so` sha256 `524ff92e…`
(`render/render_meta.json`).

## Files

`resim/` (re-sim trace, report, observer frames, lasercount, re-recorded `.tsr`, compare.json; `SHA256SUMS.prereg`),
`verify/` (verify logs/JSON, tamper.json, tampered `.tsr`), `render/` (125 swap PPMs are not committed (1.4 MB
each); their sha256 in `swap_ppm_sha256.txt`, the 597 frame-keyed PPM hashes in `captured_ppm_sha256.txt`;
30 swap PNGs + overlays, contact sheet, clip, `probe.jsonl.gz`, render_meta.json, render_check.json, game.log),
`result.json`, `validate_rebuilt_sim.log`, `SHA256SUMS`.
`python research/rsi/m47_clear_swap_render.py recompute research/rsi/evidence/m47_clear_swap_render_20261130`
re-derives the events, the mapping, the swap-capture analysis, the frame-keyed regression and the acceptance
from committed files (pure; also run in CI).

## Limits

- One episode on one seed (the brief's design); a replay/render gate, not a competence claim; the policy is the teacher.
- Stage 1 has no lasers (T-75): the laser part of the mapping is 0 = 0.
- The outcome (what the final swaps show) is visual inspection plus the mean-pixel series, not an automated detector.
- The source explanation is a reading of the pinned Taisei source and the patch, consistent with the observed
  15-swap fade; it was not tested by a live (non-replay) playback.
