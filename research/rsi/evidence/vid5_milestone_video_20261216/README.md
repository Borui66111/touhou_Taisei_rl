# VID-5 — milestone-5 video (governance G4)

**Task:** brief `claude/taisei-rsi-worker-brief-20261216.md` lane A §3 (supervisor Cycle 104; audit run 28 PASS, M139 counted).
**Driver:** `research/rsi/vid5_milestone_video.py` (tests `test_vid5_milestone_video.py`): VID-4's driver with VID-5 names, M139's own pinned
episode child (`m139_hard_eval.py` 3d64f190…) for the re-simulation, and a 30,000,000-byte limit. **Agent** (pre-chosen by the
supervisor, Cycle 104): **LATEH-125 lineage 48500 in the M121 ARM stack** (sha256 `0fadac91…227cc`). **Seed:** dev **42152**, Stage 3
**Hard**, 20k cap, Bombs allowed: the lowest-numbered dev seed this lineage clears. No sealed seed is used.

## Result — 2026-12-16: all acceptance items PASS

| Item | Result |
|---|---|
| Pipeline identity | PASS: equal to the committed M139 CP2 episode on every compared field (report incl. digest, trace, shield rows, Bomb / learned / comb / M97 / stage records); **genuine clear**; difficulty [3]. Won, 1 death (frame 9,668, in the boss fight), 6 Bombs (5 learned head, 1 rule; frames 1,492, 4,076, 5,504, 10,015, 12,776, 13,954), 15,885 frames |
| verify-replay | rc 0, no desync (`.tsr` sha256 `579f73da…eae6`, 25,783 bytes) |
| tamper | event 421 (frame 1,013, 1 → 0) desyncs at frame 1,200, rc 1 |
| Render | game rc 0, ffmpeg rc 0, 1,621 s wall; 15,885 swaps captured once each into the CRF-16 master (not committed; sha256 `55133280…1a1c`; 15,885 decoded frames counted). ffmpeg printed "Invalid maxval: 0" (×8) while probing its input, as in VID-3; no frame was lost |
| Mapping (M47 rule) | offset **0**; 15,871 frames compared, 0 position / projectile / laser-count mismatches |
| Captured frames | all 15,885 captured swaps show a simulated frame with the sim's player position |
| Full MP4 | `lateh125_48500_s3h_42152_full.mp4`: 28,958,419 bytes (limit 30,000,000), 480×360 CRF 30, 60 fps, 264.8 s. sha256 `c92c3fb0…5df9` |
| Highlight | `lateh125_48500_s3h_42152_boss_highlight.mp4`: sim frames 9,608–15,008 = 5,401 frames = 90.0 s, 640×480 CRF 23, 39,967,823 bytes. sha256 `1482718c…c973`. By VID-1's fixed rule the window starts at the death, so it ends 753 frames before the defeat |

Stills and frames decoded from the MP4s were viewed by eye: the Hard badge, boss Wriggle EX, the death during "Moonlight Rocket" and
"Spell Card captured!" at the defeat.

Environment: game exe (unstripped build tree; the probe needs the `global` symbol) sha256 `621c9821…2fbc`; verify-replay used the installed
exe; probe `.so` `caf7cb77…6238`; X11 SDL3 taisei-3.4.12 with OpenGL/GLX (`0725ad61…ea92`); library `4b82130e…dce9`
(validate_rebuilt_sim PASS); torch 2.9.1 CPU; pinned math env. Decisions: 15,885. `recompute` → identical.
