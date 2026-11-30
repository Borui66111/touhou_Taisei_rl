# M53: replay + render gate of the first learned-agent Stage 1 clear (brief 2026-12-01, carried in 2026-12-01-b)

Preregistration: ledger `T-20261128-170` (this commit). Result: the next ledger event citing M53.
Driver: `research/rsi/m53_learned_clear_render.py` (pure tests: `test_m53_learned_clear_render.py`, CI-registered).

## Episode (fixed by the brief's rule; checked by a test against the committed M51 reports)

E23 candidate with the most M51 mask-on clears = **e23_48500** (11/16), lowest-numbered cleared seed = **42154**:
`m51_stage1_clears_20261201/maskon/e23_48500/eval_42154.tsr` (sha256 `631c087f…`).
A **learned student** (E23: anchored PPO, TSKILL3 v1 inputs, v3-m3 aux labels), wall mask on, deterministic argmax,
skills NONE, Stage 1 Easy, Reimu A. Committed M51 report: won = cleared = true, 2 deaths, 0 Bombs, 13,311 frames,
boss_damage 153,000.

## Before this preregistration: pipeline identity PASS (`resim/`, `SHA256SUMS.prereg`)

Re-simulation through M51's unchanged episode child (with M46's read-only per-frame observer underneath it):
trace = committed (13,311/13,311 decisions, 0 action / 0 row mismatches), report identical, M51 observer rows identical.
Events (m46.events, unchanged): **B = 7441** (stage-boss phase start), **D = 13187** (boss defeat),
**C = 13312** (WON). The student's two hits (report only): frame 8148 (boss phase 0) and 10985 (boss phase 2).
The re-recorded .tsr is not byte-identical to the committed one (report only, as in M46/M47; the committed .tsr is
the one verified and rendered).

## Protocol and acceptance (preregistered; M47's protocol)

1. pipeline identity (above);
2. `taisei --verify-replay` on the committed .tsr: rc 0, no desync line;
3. one-key EV_PRESS tamper (m3_replay_gate.tamper, min frame 1000): verify must desync;
4. mapping (M47 rule): unique sim->game frame offset = 0, every logged stage-active game frame reproduces the sim's
   player position (<= 1e-3 px), projectile count and laser count, >= 100 frames, B and D logged (C reported only);
5. swap capture from D (M47 rule): >= 5 swaps with global.frames >= D, contiguous, end of playback covered, every
   swap after the last global.frames change captured, cap (600) not hit;
6. frame-keyed captures (replaces M47's regression against M46's capture set, which belongs to a different
   episode): every requested frame-keyed capture frame (743 requested by the m46.capture_frames rule) that the
   game logged was written, >= 5 boss-start and >= 5 defeat stills decoded, boss-defeat clip 0 < length <= 20 s.

Then, by visual inspection of the committed PNGs (README, no OCR), the outcome is named CLEAR_SCREEN_SHOWN or
CLEAR_SCREEN_NOT_DRAWN (= the brief's "clear confirmed by the decoded boss-defeat frame + the sim's WON + the
verified replay; the results screen is not expected"). Any failure of 1–6 → NOT_MET with the exact failure.

Budget: <= 50,000 simulator decisions (13,311 used by the re-simulation), <= 60 min. Game playbacks are not
simulator decisions. Library sha256 `a7a1a63a…`, game exe `e3adb5a9…` (local rebuild of public Taisei 5668c41b +
patch), torch 2.9.1+cu128 CPU.

## Result: acceptance **PASS** — outcome **CLEAR_SCREEN_NOT_DRAWN**

In the brief's words: **the clear is confirmed by the decoded boss-defeat frame + the sim's WON + the verified
replay; the results screen is not expected** (and, as in M47, is not drawn).

| check (preregistered in T-20261128-170) | result |
|---|---|
| (1) Pipeline identity (M51's unchanged episode child) | **PASS**: 13,311/13,311 decisions, 0 action / 0 row mismatches, report identical, M51 observer rows identical |
| (2) `taisei --verify-replay` on the committed `.tsr` | **PASS**: rc 0, no desync line |
| (3) One-key tamper (EV_PRESS #932 at frame 1031, key 2 → 0) | **PASS**: rc 1, `Frame 1200: replay desync detected! 0xaa6e != 0xba78` |
| (4) Mapping | **PASS**: unique offset **0**; **13,297/13,297** stage-active game frames match position (≤ 1e-3 px), projectile count, lasers 0 = 0; B = 7441 and D = 13187 logged; C = 13312 not logged (reported only; the counter stops at 13297, as in M47) |
| (5) Swap capture from D | **PASS**: 125 swap captures (swaps 13188–13312, contiguous, all with global.frames ≥ 13187); the counter last changed at swap 13298; all 15 swaps from there to the last logged swap 13312 captured; tail not exhausted, cap not hit |
| (6) Frame-keyed captures | **PASS**: every requested frame the game logged was written (boss start 6/6, defeat 6/6, clip 591/591, clear 2/2 logged); boss-defeat clip 591 frames = 9.85 s (D−480 … 13297; the game stops logging before D+239) |

## What the decoded frames show (gl33 / Mesa llvmpipe; `render/key_frames_contact_sheet.png`)

- `frame_007441_boss_start+0.png`: the stage-boss fight begins; Reimu (the learned student) at the bottom, 2 lives in the HUD.
- `overlay_013177_defeat-10.png` and `frame_013187_defeat+0.png`: **"Spell Card captured!"** with the spell bonus
  table (clear bonus 269,945, total 260,721) and, at D, the boss's defeat burst. Green circle = the traced player
  position, on the Reimu sprite.
- After D: post-boss item collection; HUD score 686,413 → **686,463 = the committed M51 report score**. The Lives row
  is empty (2 deaths, both in the boss fight).
- `swap_0013298_f013297.png` … `swap_0013312_f013297.png`: the first frozen swap, then the last stage frame fading
  **linearly to black** (mean pixel 105.5 → 98.4 → … → 7.0 → 0.0 in 14 steps); swap 13312 is fully black and
  playback ends (game rc 0, 623 s wall). No Stage Clear / results screen in any captured swap: the same 15-swap
  fade M47 explained from the source (a sim-recorded replay ends before the results screen exists).
- `boss_defeat_clip.mp4` (9.85 s of frame-keyed back-buffer frames up to the end of stage play) and
  `swap_tail_clip.mp4` (2.1 s, the 125 swap captures).

Report only: the student's two hits (frames 8148, boss attack phase 0, and 10985, phase 2) are both in the logged
game frames at offset 0, with positions matching the trace.

## Budget

Simulator decisions: **13,311** (one re-simulation; cap 50k). The `.tsr` was played 3 times in the game executable
(2 verifies, 1 render). validate_rebuilt_sim on this build: 5/5 checks PASS (`validate_rebuilt_sim.log`).
Library sha256 `a7a1a63a…`, game exe `e3adb5a9…`, probe `.so` `15b82192…` (`render/render_meta.json`), X11 SDL3
taisei-3.4.12 built locally, torch 2.9.1+cu128 CPU.

## Files

`resim/` (re-sim trace, report, M51 observer rows, per-frame observer rows, re-recorded `.tsr`, compare.json;
`SHA256SUMS.prereg`), `verify/` (verify logs/JSON, tamper.json, tampered `.tsr`), `render/` (PPMs are not committed;
their sha256 in `captured_ppm_sha256.txt` (frame-keyed) and `swap_ppm_sha256.txt`; 14 stills + 14 overlays, 30 swap
PNGs, contact sheet, 2 clips, `probe.jsonl.gz`, render_meta.json, render_check.json, game.log), `result.json`,
`validate_rebuilt_sim.log`, `SHA256SUMS`.
`python research/rsi/m53_learned_clear_render.py recompute research/rsi/evidence/m53_learned_clear_render_20261201`
re-derives the pipeline identity, events, mapping, swap analysis, frame-keyed completeness and acceptance from
committed files (pure; also run in CI).

## Limits

- One episode on one seed (the brief's design); a replay/render gate, not a competence claim. It shows the M51
  clear is a genuine game replay, not that the student clears reliably (M51: 11/16 for this candidate).
- Stage 1 has no lasers (T-75): laser mapping 0 = 0.
- The outcome is visual inspection plus the mean-pixel series, not an automated detector.
- Engineering fix after the preregistration, before any check was read: `cmd_check` resolves the render dir to an
  absolute path, because ffmpeg resolves concat-list entries relative to the list file (the first `check` run
  wrote the clips with rc 254; no acceptance input depends on the clips).
