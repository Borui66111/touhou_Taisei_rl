# VID-2 — milestone-2 video (governance G4)

**Task:** brief `claude/taisei-rsi-worker-brief-20261210-d.md` rank 1 (with SEALED-2; supervisor Cycle 57), lane A.
**Driver:** `research/rsi/vid2_milestone_video.py` (tests `research/rsi/test_vid2_milestone_video.py`), which reuses
VID-1's render / check / encode code (`vid1_milestone_video.py`, M46 / M47) unchanged with VID-2 names.
**Agent:** the SEALED-2 milestone agent COMBO-48500 = M75 `m75_arm_of_48500/cp3_model_phase107.pt` (sha256
`57a8e07c…7030`) + M81 shield h* = 30, through `sealed2_eval._agent_episode` (the M89 COMBO path). **Seed:** dev
**42154**, Stage 1 **Hard**, the lowest-numbered dev seed it clears (M89 CP2: won, 1 death). No sealed seed is used.
Every video frame is a back buffer presented by the genuine gl33 renderer (Mesa llvmpipe, Xvfb, X11 SDL3 taisei-3.4.12
built with OpenGL/GLX) while the patched game plays the replay, read by the `m5_frame_probe.c` probe in M47's
swap-indexed mode. Nothing is reconstructed.

**Acceptance (VID-1's fixed G4 rules, reused unchanged):** pipeline identity (digest-equal re-simulation), verify-replay
rc 0, one-key tamper desyncs, M47 mapping offset 0, every captured frame a simulated frame with the sim's player
position, render and ffmpeg rc 0, full MP4 ≤ 30 MB, highlight 60–90 s. Highlight rule: end = D + 60, start =
max(B − 60, end − 5,400). Budget ≤ 0.05M decisions. Note: unlike VID-1, no separate VID-2 plan ledger event was
committed before the render (the rules are VID-1's, fixed in code); the driver was committed in `0b074713` before
`finalize`.

## Result — 2026-12-10, finished 12:28 SGT: **all acceptance items PASS**

| Item | Result |
|---|---|
| Pipeline identity | PASS: digest **12935649529442064447** = M89 CP2's committed `42154`; report, M89-format trace, shield rows (13,921), overrides, death decisions and M56 observer rows (13,921) identical. Won, 1 death (frame 6,213, before the boss), 0 Bombs, 13,850 alive frames |
| verify-replay | rc 0, no desync (re-recorded .tsr sha256 `42ad84ee…6bba`, 33,893 bytes) |
| tamper | event 1,142 (frame 1,021, 0 → 1) desyncs at frame 1,200, rc 1 |
| Render | game rc 0, ffmpeg rc 0, 1,192 s wall (~12 fps llvmpipe, sharing 2 cores); 13,921 swaps captured (swaps 2–13,922, contiguous, cap not hit), all streamed once into the CRF-16 master (not committed; sha256 `ea590f3a…5fb9`) |
| Mapping (M47 rule) | offset **0**; 13,907 frames compared, 0 position / projectile / laser-count mismatches; B and D logged (C not logged, as in VID-1) |
| Captured frames | all 13,921 captured swaps show a simulated frame with the sim's player position (0 mismatches; 13,907 distinct; the last 14 swaps are the frozen end) |
| Full MP4 | `videos/G2-2_combo48500_hard/combo48500_s1hard_42154_full.mp4`: 23,823,210 bytes (≤ 30 MB; the first fitting setting in VID-1's order was 640×480 CRF 30), 640×480, 60 fps, 13,921 frames = 232.0 s. sha256 `db206ca0…4869` |
| Highlight | `videos/G2-2_combo48500_hard/combo48500_s1hard_42154_boss_highlight.mp4`: sim frames 8,457–13,857 = 5,401 frames = **90.0 s** (the last 90 s of the boss fight to defeat + 1 s), 640×480, CRF 23, 31,337,726 bytes. sha256 `1f5efc53…a647` |

Stills (decoded from captured PPMs, `videos/G2-2_combo48500_hard/`): the death (last alive frame 6,212, lives 2 shown,
Hard), +30; boss appearance (7,856) and +60; **"Spell Card captured!"** at D − 10 (13,787) and D (13,797) with the
Hard badge. Viewed by eye (no OCR). Both MP4s decode end to end with ffmpeg (0 errors).

Environment: game exe sha256 `ebd5b6dc…26b1`, probe `.so` `1e120df8…6542`, library `2947225e…b223`, torch 2.9.1 CPU,
Intel Xeon @ 2.30 GHz. Decisions: 13,921 (re-simulation). `vid2_milestone_video.py recompute` → identical.
Files: `SHA256SUMS` (this dir), `videos/G2-2_combo48500_hard/SHA256SUMS`.
