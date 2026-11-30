# M46: replay + render gate for the first Stage 1 clear (brief 2026-11-30-e, task M46)

Preregistration: ledger `T-20261128-148` (commit 30e42de). Result: the next ledger event citing M46.
Driver: `research/rsi/m46_clear_render.py` (pure tests: `test_m46_clear_render.py`, CI-registered).
Episode (fixed by the brief): the committed `m37_teacher_policy_20261130/eval/s1_m3/42160.tsr`
(sha256 `3f8da957…`, 30,139 B): the **v3-m3 teacher policy** (handcrafted, not a learned agent), Stage 1 Easy,
Reimu A, dev seed 42160. The committed M37 report says 0 deaths, won = cleared = true, 12,575 frames.

## Acceptance: **NOT MET** (preregistered rules)

| check | result |
|---|---|
| Pipeline identity (re-sim through M37's unchanged episode child) | **PASS**: trace and report byte-identical to the committed files (12,575/12,575 decisions, 0 action and 0 row mismatches, digest identical); laser-count log identical. The re-recorded `.tsr` is *not* byte-identical (30,003 vs 30,139 B; report only); it also verifies rc 0. |
| `taisei --verify-replay` on the committed `.tsr` | **PASS**: rc 0, no desync line |
| One-key tamper (EV_PRESS at frame 1006, key 2 → 0) | **PASS**: rc 1, `Frame 1200: replay desync detected! 0x7f01 != 0xf6d3` |
| Render mapping: unique sim→game offset, positions, projectiles, lasers | **PASS**: offset **0**; **12,561 / 12,561** logged game frames reproduce the sim's player position (≤ 1e-3 px) and projectile count; lasers 0 = 0 |
| B (boss-phase start, 7441) and D (boss defeat, 12451) logged; ≥ 5 stills at each | **PASS**: 6 stills + 6 overlays at each |
| C (stage clear, sim frame 12576) logged by the game | **FAIL** — see below |
| Stage-clear screen visible in a decoded frame | **NOT SHOWN**: no captured frame shows a clear screen; no visual claim is made |

So the composite render check preregistered in T-148 (item 3) fails on C, and item 4 fails.

**Why (the exact failure).** The game's own stage frame counter (`global.frames`, the probe's key) stops at **12561**. The last 15 presented frames (swaps 12562–12576) all carry `frames = 12561`, and then replay playback ends. The simulator's logical frame keeps counting through those 15 frames and reaches WON at 12576. M32 saw the same 15-frame tail and recorded it as frames the game did not log. The preregistered capture rule keys every capture to `global.frames`, and the probe captures each counter value once. So of the clear-screen requests only C−60 (12516) and C−30 (12546) were captured; C and C+30k were never reached. The clip got 591 of 720 frames (12.0 s requested, 9.85 s captured: sim frames 11971–12561). `frame_012561` is the last captured frame (the first swap carrying 12561). It shows normal stage play with items being collected and no clear overlay. Whatever the game draws in the 15 frozen swaps was not captured.

**Fix for a follow-up (not done here; it would be a change after seeing the result):** let `m5_frame_probe.c` also capture by swap index (e.g. `M5_CAPTURE_SWAPS`) and capture every swap from the last counter change to the end of playback. The game exits playback right after those 15 swaps, so the clear screen, if drawn, is in that window.

## What the frames show (decoded back-buffer frames, gl33 / Mesa llvmpipe)

- `boss_start` (7411–7501): at 7441 (B) the stage background and Reimu at the traced position (green marker on the sprite), the boss not yet on screen. At +60 (7501) Cirno is on screen with her name tag, spell circle and attack timer.
- `defeat` (12421–12511): at D = 12451 the game draws **"Spell Card captured!"** with Clear bonus 268,775, Time bonus 66,185, Diff. multiplier ×0.80, Total 267,968. Score 706,808 matches the committed report (706,808). HUD shows 2 lives, Easy.
- The traced player position sits on the Reimu sprite in every overlay (offset 0 at every logged frame).
- `boss_defeat_clip.mp4`: 591 genuine back-buffer frames (sim 11971–12561) at 60 fps, 9.85 s, covering the end of the final spell and the capture.

## Event definitions (fixed before the render, from the sim observer rows)

Boss segments (boss.active runs): midboss [2700, 4463], stage boss [7440, 12450] (attacks 0–3). B = first frame of the last segment with phase_index ≥ 0 and max_hp > 0 = 7441; D = first frame after it = 12451; C = first frame with stage_clear / WON = 12576. Capture rule and offsets: module docstring (743 requested frames).

## Budget

Simulator decisions: **12,575** (one re-simulation; cap 50k). The `.tsr` was also played 4 times in the game executable (3 verifies, 1 render; the render took 617 s at ~20 fps). validate_rebuilt_sim on this build: all checks PASS (`validate_rebuilt_sim.log`). Library sha256 `cc98e165…`, patched `build/src/taisei` sha256 in `render/render_meta.json`, X11 SDL3 taisei-3.4.12 built locally, probe `.so` sha256 `1feef2a8…`. Wall time ≈ 45 min.

## Files

`resim/` (re-sim trace, report, frames with boss fields, lasercount, `.tsr`, compare.json; `SHA256SUMS.prereg`), `verify/` (logs and JSON of the 3 verifies, tamper.json, tampered `.tsr`), `render/` (stills, overlays, clip, `probe.jsonl.gz`, render_meta.json, render_check.json, sha256 list of the 597 captured PPMs (not committed, 1.4 MB each), game.log), `result.json`, `SHA256SUMS`.
`python research/rsi/m46_clear_render.py recompute research/rsi/evidence/m46_clear_render_20261130` re-derives the pipeline identity, the events and the render mapping check from committed files (pure; also run in CI).

## Limits

- One episode on one seed (the brief's design). This is a replay/render gate, not a competence claim, and the policy is the teacher.
- The clear itself rests on the simulator (status WON, `cleared` true) and on the verified replay. The rendered frames show the final spell captured, but not the clear screen.
- Stage 1 has no lasers (T-75): the laser part of the mapping is 0 = 0.
- `finalize` (aggregation only) was written after the preregistration and before the render outputs existed. Its report-only `render_check_components` decomposition was added after the result was known; the acceptance keys are as preregistered.
