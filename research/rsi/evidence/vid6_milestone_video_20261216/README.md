# VID-6 — milestone-6 video (governance G4)

**Task:** brief `claude/taisei-rsi-worker-brief-20261216-f.md` lane B 4 (supervisor Cycle 110; audit run 30 PASS: M150 incl. S6E may be counted).
**Driver:** `research/rsi/vid6_milestone_video.py` (5 tests): VID-5's pipeline with VID-6 names and M150's own pinned episode child (3cf50043…).
**Agent and row** (pre-chosen by the supervisor): SHORT-143 lineage **48600** in M150's DB stack, **Stage 6 Easy**, 30k cap. **Seed rule** (brief): dev seeds in order
from 42152 until the first genuine clear. No sealed seed is used. Code and runs were committed together; nothing here tests a hypothesis.

## Dev episodes played (they choose only the seed to render)

| Dev seed | Cleared | Alive frames | Deaths | Decisions |
|---|---|---|---|---|
| 42152 | no | 28,533 | 4 | 28,808 |
| 42153 | no | 25,819 | 3 | 26,021 |
| 42154 | no | 27,911 | 3 | 28,114 |
| **42155** | **yes (genuine)** | 28,858 | 2 | 29,001 |

1 clear in 4 here; on fresh seeds this lineage cleared 8 of 16 (M150). Four episodes say little about the rate.

## Result — 2026-12-16: all acceptance items PASS

| Item | Result |
|---|---|
| Pipeline identity | There is no committed runner episode of these dev seeds. Instead: the same wrapper reproduces the committed M150 CP2 episode S6E 48600 / 185205 on all 20 compared fields + the death-bomb record (Intel runner, Intel here); the dev episode's open-loop replay in a fresh process is digest-equal (29,001 steps, 2 deaths, 8 Bombs, won); **genuine clear** |
| Episode | 3 hits: frame 925 (3 Bombs in stock → death-bomb one frame later, life saved), 2,271 and 20,131 (lives lost). Bombs at 926, 1,433, 2,513, 18,691, 19,711, 20,549, 22,675, 27,437 |
| verify-replay | rc 0, no desync (`.tsr` sha256 `c6013813…ff1d`, 43,313 bytes) |
| tamper | event 757 (frame 1,423, 3 → 0) desyncs at frame 1,500, rc 1 |
| Render | game rc 0, ffmpeg rc 0, 2,335 s wall; 29,001 swaps captured once each into the CRF-16 master (not committed). ffmpeg printed "Invalid maxval: 0" while probing its input, as in VID-3 and VID-5; no frame was lost |
| Mapping (M47 rule) | offset **0**; 28,987 frames compared, 0 position / projectile / laser-count mismatches |
| Captured frames | all 29,001 captured swaps show a simulated frame with the sim's player position |
| Full MP4 | 25,365,410 bytes (limit 30,000,000), 480×360 CRF 34, 60 fps, 483.4 s, 29,001 frames. sha256 `5b67a472…2ede` |
| Highlight | sim frames 23,478–28,878 = 5,401 frames = 90.0 s, **includes the defeat (28,818)**, 640×480 CRF 23, 36,155,822 bytes. sha256 `e7da41ab…cbb9` |

Stills and frames decoded from both MP4s were viewed by eye: the Easy badge, boss Elly, the spell "Theory of Everything", the end of the last spell ("Spell Card
failed…", because a Bomb was used) as the boss goes down.

Environment: game exe sha256 `642d04af…68ba` (unstripped build tree; the probe needs the `global` symbol), verify-replay with the installed exe; probe `.so`
`e54ca081…84bb`; X11 SDL3 taisei-3.4.12; library `5889c289…a505` (validate_rebuilt_sim PASS); torch 2.9.1 CPU; pinned math env. **Decisions:** dev episodes 111,944 +
identity 28,102 + replay 29,001 = **169,047** of 500,000. `recompute` → identical.
