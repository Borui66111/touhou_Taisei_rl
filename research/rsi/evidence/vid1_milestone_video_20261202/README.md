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
