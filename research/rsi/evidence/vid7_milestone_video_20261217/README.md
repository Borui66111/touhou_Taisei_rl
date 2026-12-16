# VID-7 — milestone-7 video (governance G4)

**Task:** brief `claude/taisei-rsi-worker-brief-20261217.md` lane A §3 (supervisor Cycle 114; audit run 31 PASS: M156 may be counted, pooled; S5H is a first capability through M151).
**Driver:** `research/rsi/vid7_milestone_video.py` (6 tests): VID-6's pipeline with VID-7 names and M156's own pinned episode child (ccea4598…).
**Agent and row** (pre-chosen by the supervisor): SHORT-143 lineage **48600** in the DB + LIFE5 stack, **Stage 5 Hard**, 30k cap. **Seed rule** (brief): dev seeds in order from 42152
until the first genuine clear, at most 5. No sealed seed is used. Nothing here tests a hypothesis.

## Dev episodes played (they choose only the seed to render)

| Dev seed | Cleared | Alive frames | Lives lost | Decisions |
|---|---|---|---|---|
| **42152** | **yes (genuine)** | 16,807 | 3 | 17,023 |

The first seed was a clear, so no other was played. One episode says nothing about the rate (M156: this lineage cleared 12 of 16 on S5H).

## Result — 2026-12-17: all acceptance items PASS

| Item | Result |
|---|---|
| Pipeline identity | There is no committed runner episode of this dev seed. Instead: the same wrapper reproduces the committed M156 episode S5H 48600 / 186015 on all 20 compared fields (incl. the comb record) + the death-bomb and LIFE5 records (Intel runner, Intel here); the dev episode's open-loop replay in a fresh process is digest-equal (17,023 steps, 3 lost lives, 9 Bombs, won); **genuine clear** |
| Episode | 6 hits. Saved by a Bomb: frames 285, 6,120, 16,407. Lives lost: 3,579, 8,323, 15,561. Bombs at 286, 1,387, 5,520, 5,820, 6,121, 9,357, 12,194, 12,552, 16,408. **The extra life appears at decision 3,936 and is collected at 4,248; the rule changed 312 actions.** Three lost lives would have been game over without it |
| verify-replay | rc 0, no desync (`.tsr` sha256 `1ca2500b…0751`, 36,317 bytes) |
| tamper | event 1009 (frame 1,074, 0 → 1) desyncs at frame 1,200, rc 1 |
| Render | game rc 0, ffmpeg rc 0, 2,012 s wall; 17,023 swaps captured once each into the CRF-16 master (not committed). ffmpeg printed "Invalid maxval: 0" while probing its input, as in VID-3, VID-5 and VID-6; no frame was lost |
| Mapping (M47 rule) | offset **0**; 17,009 frames compared, 0 position / projectile / laser-count mismatches |
| Captured frames | all 17,023 captured swaps show a simulated frame with the sim's player position |
| Full MP4 | 29,583,800 bytes (limit 30,000,000), 480×360 CRF 30, 60 fps, 283.7 s, 17,023 frames. sha256 `df2c9142…` |
| Highlight | sim frames 11,559–16,959 = 5,401 frames = 90.0 s, **includes the defeat (16,899)**, 640×480 CRF 23, 41,967,293 bytes. sha256 `6658c853…` |

Frames decoded from both MP4s were viewed by eye: the Hard badge; the heart item falling at frame 3,990; the lives display going from one heart to two between frames 4,235 and 4,262;
boss Nagae Iku; the spell "Inductive Resonance"; the boss going down after the last spell ("Spell Card failed…", because a Bomb was used).

Environment: game exe sha256 `13417e71…` (unstripped build tree; the probe needs the `global` symbol), verify-replay with the installed exe; probe `.so` `efbbee2d…`; X11 SDL3 taisei-3.4.12
`0725ad61…`; library `73f38c8e…` (validate_rebuilt_sim PASS); torch 2.9.1 CPU; pinned math env. **Decisions:** dev episode 17,023 + identity 14,527 + replay 17,023 = **48,573** of 150,000.
`recompute` → identical.
