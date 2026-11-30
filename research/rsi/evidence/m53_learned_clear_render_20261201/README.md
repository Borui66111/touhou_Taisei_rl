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
