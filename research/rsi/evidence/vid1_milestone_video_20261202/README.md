# VID-1 — milestone-1 video (governance G4)

**Task:** brief 2026-12-01-d rank 2. **Driver:** `research/rsi/vid1_milestone_video.py` (tests
`research/rsi/test_vid1_milestone_video.py`). **Agent:** the SEALED-1 milestone agent E24
`research/rsi/evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_48500/model.pt` (sha256 `c41c68ca…2fe8`).
**Seed:** dev **42152**, the lowest-numbered dev seed it clears (M54: won, 1 death). Never fake or reconstruct
footage: every video frame is a back buffer presented by the genuine gl33 renderer (Mesa llvmpipe, Xvfb, X11 SDL3
taisei-3.4.12) while the patched game plays the replay, read by the `m5_frame_probe.c` probe in M47's swap-indexed mode.

## Plan and acceptance (committed before the render)

1. **Re-simulation (done before this commit):** the SEALED-1 agent child (M54 Stage 1 path) with M46's read-only
   per-frame observer. PASS: trace 12,590/12,590 rows, report, observer rows, laser log and fatal.json identical to
   M54's committed `s1_42152` files. Won, 1 death (hit at logical frame 10,111, boss fight), 12,519 alive frames.
   Events: boss start B = 7,441, boss defeat D = 12,466, clear C = 12,591. The re-recorded .tsr is not byte-identical
   to M54's committed one (report-only; same inputs, verified below).
2. **verify / tamper (done):** `taisei --verify-replay` of the re-recorded .tsr rc 0, no desync; one-key EV_PRESS
   tamper (event 979, frame 1,019, key 3 → 0) desyncs at frame 1,200 (rc 1).
3. **Render:** play the re-recorded .tsr; capture every presented swap from the first stage frame (M5_CAPTURE_SWAPS = 1,
   SWAP_MAX 40,000, tail 180); stream the PPMs in swap order into an ffmpeg master (60 fps, libx264 CRF 16,
   veryfast; not committed), keeping only still frames. sha256 of every streamed PPM in `render/swap_ppm_sha256.txt`.
4. **Check (pure):** M47 mapping rule — unique sim→game offset **0**, position / projectile / laser count equal on
   every logged frame, ≥ 100 frames, B and D logged; and every captured stage swap's `global.frames` is a simulated
   frame with the sim's player position (offset 0 on every captured frame).
5. **Encode:** full-episode MP4 **≤ 30 MB** (from the master: 640×480 CRF 26, else 640×480 CRF 30, 480×360 CRF 30,
   480×360 CRF 34 — the first that fits), and a highlight by the fixed rule: end = D + 60, start = max(B − 60,
   end − 5,400), death inside the boss fight kept → frames **7,381–12,526 (85.75 s)**, which contains the death at
   10,111 and the defeat. Stills: first death (last alive frame, +30), boss appearance (B, B + 60), defeat (D − 10, D).
Acceptance: 1–4 PASS, render and ffmpeg rc 0, full MP4 ≤ 30 MB, highlight 60–90 s. Budget ≤ 0.05M decisions
(re-simulation 12,590).

## Result — 2026-12-02 09:05–09:26 SGT: **all acceptance items PASS**

| Item | Result |
|---|---|
| Pipeline identity | PASS (trace 12,590/12,590, report, observer, laser log, fatal.json = M54 `s1_42152`) |
| verify-replay | rc 0, no desync (re-recorded .tsr sha256 `77670e52…`, 37,808 bytes) |
| tamper | desync at frame 1,200, rc 1 |
| Render | game rc 0, ffmpeg rc 0, 662 s wall (~19 fps llvmpipe); 12,590 swaps captured (swaps 2–12,591, contiguous, cap not hit), all streamed once into the master (12,590 decoded frames; spot check: master frames 7,440 and 12,465 vs the kept PPMs PSNR 36.0 / 33.9 dB, i.e. aligned) |
| Mapping (M47 rule) | offset **0**; 12,576 frames compared, 0 position / projectile / laser-count mismatches; B and D logged (C not logged, as in M53: the game stops advancing at frame 12,577 while the sim runs to 12,591) |
| Captured frames | every one of the 12,590 captured swaps shows a simulated frame with the sim's player position (0 mismatches; 12,576 distinct frames; the last 14 swaps are the frozen end) |
| Full MP4 | `videos/G2-1_e24_48500/e24_48500_s1_42152_full.mp4`: 29,804,729 bytes (≤ 30 MB), 640×480, 60 fps, 12,590 frames = 209.8 s; master → `scale=640:480:flags=lanczos`, libx264 `-preset veryfast -crf 26`, yuv420p, faststart. sha256 `110470ec…514b` |
| Highlight | `videos/G2-1_e24_48500/e24_48500_s1_42152_boss_highlight.mp4`: sim frames 7,381–12,526 = 5,146 frames = **85.77 s** (boss start − 1 s → defeat + 1 s; includes the one death at frame 10,111), 640×480, CRF 23, 24,204,307 bytes. sha256 `ac14880e…4508` |

Stills (decoded from captured PPMs, `videos/G2-1_e24_48500/`): boss-phase start (frame 7,441) and +60; the death
(last alive frame 10,110, Cirno's spell card, lives 2 → 1) and +30; **"Spell Card captured!"** at D − 10 (12,456) and
at the defeat frame D (12,466). Viewed by eye (no OCR).

Environment: game exe sha256 `17a35b1d…`, probe `.so` `15b82192…` (= M53's), X11 SDL3 taisei-3.4.12 built locally
with OpenGL/GLX (`libSDL3.so.0.4.12` `d89e9498…`), Mesa llvmpipe under Xvfb 1280×960. The CRF-16 master (sha256
`7e7a9092…`, ~130 MB) and the per-swap PPMs are not committed; every PPM's sha256 is in `render/swap_ppm_sha256.txt`.
Driver fix during the run (before the accepted render): the first render attempt failed (SDL built without
OpenGL: `SDL_GL_LoadLibrary() failed`, game rc 139); the second was stopped at swap ~10,100 because the streamer
re-fed kept still frames (duplicate frames in the master); the fixed streamer feeds each PPM exactly once, ordered
by the probe's capture records. Only the third render is used.
Decisions: 12,590 (one re-simulation; ≤ 50,000). `python3 research/rsi/vid1_milestone_video.py recompute
research/rsi/evidence/vid1_milestone_video_20261202` → recompute_identical.
