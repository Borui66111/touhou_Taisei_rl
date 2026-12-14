# VID-3 — milestone-3 video (governance G4)

**Task:** brief `claude/taisei-rsi-worker-brief-20261213.md` lane A §2 (= brief 20261212-f "SEALED-3 + VID-3"; supervisor
Cycle 82), lane A. **Driver:** `research/rsi/vid3_milestone_video.py` (tests `research/rsi/test_vid3_milestone_video.py`),
which reuses VID-1's render / check / encode code (`vid1_milestone_video.py`, M46 / M47) unchanged with VID-3 names,
and the SEALED-3 agent child (`sealed3_eval._agent_episode` = M85's COMBO path, Stage 3 Easy, M56 / stage / M97
observers). **Agent:** COMBO-48700 = M75 `m75_arm_of_48700/cp3_model_phase107.pt` (sha256 `29329b3d…bebfb`) + M81
shield h* = 30, no Bombs. **Seed:** dev **42158**, Stage 3 **Easy**, the lowest-numbered dev seed it clears (M85 CP2:
won, 2 deaths; 42152–42157 not cleared). No sealed seed is used.

**Acceptance (VID-1's fixed G4 rules, reused unchanged):** pipeline identity (digest-equal re-simulation; here also a
genuine clear under the M97 observer), verify-replay rc 0, one-key tamper desyncs, M47 mapping offset 0, every captured
frame a simulated frame with the sim's player position, render and ffmpeg rc 0, full MP4 ≤ 30 MB, highlight 60–90 s.
Highlight rule (VID-1): end = D + 60, start = max(B − 60, end − 5,400); a death in the boss fight before that start
moves the window to start 60 frames before it. Budget ≤ 0.05M decisions.

## Result — 2026-12-13: **all acceptance items PASS**

| Item | Result |
|---|---|
| Pipeline identity | PASS: digest equal to M85 CP2's committed `42158`; report, M85-format trace (17,299 rows), shield rows, overrides identical; difficulty [1], stage 3 at all 17,299 steps; **genuine clear** (M97: status won, stage_clear, no game over, before the cap, not practice, no continues, 0 Bombs, 0 unexplained invulnerable frames). Won, 2 deaths (frames 9,843 and 13,492, both in the boss fight), 0 Bombs, 17,157 alive frames |
| verify-replay | rc 0, no desync (re-recorded .tsr sha256 `f24c839e…d863`, 36,186 bytes) |
| tamper | event 508 (frame 1,052, 3 → 0) desyncs at frame 1,200, rc 1 |
| Render | game rc 0, ffmpeg rc 0, 1,554.5 s wall (~11 fps llvmpipe, 2 cores); 17,299 swaps captured and streamed once into the CRF-16 master (not committed; sha256 `d3a2e24c…bef1`, 17,299 frames) |
| Mapping (M47 rule) | offset **0**; 17,285 frames compared, 0 position / projectile / laser-count mismatches; B and D logged |
| Captured frames | all 17,299 captured swaps show a simulated frame with the sim's player position (0 mismatches; 17,285 distinct; frozen end frames repeated) |
| Full MP4 | `videos/G2-3_combo48700_s3e/combo48700_s3e_42158_full.mp4`: 26,512,780 bytes (≤ 30 MB; 480×360 CRF 30), 60 fps, 17,299 frames = 288.3 s. sha256 `d55c2ccf…25ff` |
| Highlight | `videos/G2-3_combo48700_s3e/combo48700_s3e_42158_boss_highlight.mp4`: sim frames 9,783–15,183 = 5,401 frames = **90.0 s**, 640×480, CRF 23, 33,787,104 bytes. sha256 `93b5916a…a799` |

Stills (decoded from captured PPMs, `videos/G2-3_combo48700_s3e/`): boss appearance (7,935) and +60; the first death
(last alive frame 9,842, during Wriggle's "Firefly Sign 'Moonlight Rocket'", Easy badge) and +30; **"Spell Card
captured!"** at D − 10 (17,165) and D (17,175) with the Easy badge. Viewed by eye (no OCR).

Environment: game exe (unstripped build tree `build/src/taisei`, symbol `global` needed by the probe; the installed exe
is stripped and was used for verify-replay) sha256 `d80a1f53…4a54`, probe `.so` `524ff92e…b856`, X11 SDL3
taisei-3.4.12 built locally with OpenGL/GLX (`libSDL3.so.0.4.12` `0725ad61…ea92`), library `b26f261c…ffb8`, torch 2.9.1
CPU, Intel Xeon @ 2.30 GHz, pinned math env. Decisions: 17,299 (re-simulation). `vid3_milestone_video.py recompute`
→ identical. The ffmpeg master log printed one benign "Invalid maxval: 0" probe message (×8) at stream start; the
master decodes to all 17,299 frames. Files: `SHA256SUMS` (this dir), `videos/G2-3_combo48700_s3e/SHA256SUMS`.
