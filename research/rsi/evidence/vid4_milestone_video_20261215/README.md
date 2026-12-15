# VID-4 — milestone-4 video (governance G4)

**Task:** brief `claude/taisei-rsi-worker-brief-20261215.md` lane A §1 (supervisor Cycle 99; audit run 27 PASS, M136 counted).
**Driver:** `research/rsi/vid4_milestone_video.py` (tests `test_vid4_milestone_video.py`): VID-1's render / check / encode code
unchanged with VID-4 names, and M136's own pinned episode child for the re-simulation. **Agent** (pre-chosen by the supervisor,
Cycle 98): **B89-COMBO lineage 48600** (M136 K1: M106 ARM-B index-89, sha256 `49891ff2…f148a`, + S30F shield + M98 Bomb rule +
M112 learned-request layer). **Seed:** dev **42153**, Stage 2 **Hard**, 20k cap, Bombs allowed: the lowest-numbered dev seed this
lineage clears (42152 is not cleared). No sealed seed is used.

**Acceptance (VID-1's fixed G4 rules, unchanged).** Budget ≤ 0.05M decisions.

## Result — 2026-12-15: all acceptance items PASS

| Item | Result |
|---|---|
| Pipeline identity | PASS: equal to the committed M136 CP2 episode on every compared field (report incl. digest, trace, shield rows, Bomb / learned / M97 / stage records); **genuine clear**; difficulty [3]. Won, 2 deaths (frames 12,843 and 14,734, both in the boss fight), 2 Bombs (frames 700 and 3,508, both from the learned head), 14,982 frames |
| verify-replay | rc 0, no desync (`.tsr` sha256 `4bff67de…0d64`, 37,138 bytes) |
| tamper | event 747 (frame 1,007, 2 → 0) desyncs at frame 1,200, rc 1 |
| Render | game rc 0, ffmpeg rc 0, 1,718 s wall; 14,982 swaps captured once each into the CRF-16 master (not committed; sha256 `4fc8dfa5…3d30`) |
| Mapping (M47 rule) | offset **0**; 14,968 frames compared, 0 position / projectile / laser-count mismatches |
| Captured frames | all 14,982 captured swaps show a simulated frame with the sim's player position |
| Full MP4 | `b89_48600_s2h_42153_full.mp4`: 30,055,060 bytes = 28.7 MiB (VID-1's limit is 30 MiB), 480×360 CRF 30, 60 fps, 249.7 s. sha256 `176b0d2e…8ecc` |
| Highlight | `b89_48600_s2h_42153_boss_highlight.mp4`: sim frames 9,518–14,918 = 5,401 frames = 90.0 s, 640×480 CRF 23, 47,237,221 bytes. sha256 `7d02ed45…169e` |

Stills (decoded from captured PPMs, viewed by eye) show the Hard badge, boss Kagiyama Hina, the first death, and "Spell Card
captured!" at the defeat.

Environment: game exe (unstripped build tree; the probe needs the `global` symbol) sha256 `a139630e…5a71`; verify-replay used the
installed exe; probe `.so` `ee4eb030…5e68`; X11 SDL3 taisei-3.4.12 with OpenGL/GLX (`0725ad61…ea92`); library `17678dc6…f0ed`
(validate_rebuilt_sim PASS); torch 2.9.1 CPU; Intel Xeon @ 2.30 GHz; pinned math env. Decisions: 14,982. `recompute` → identical.
