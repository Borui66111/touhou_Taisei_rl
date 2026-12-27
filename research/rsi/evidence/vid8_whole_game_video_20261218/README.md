# VID-8 — one whole game on film (governance G4; lane A)

Brief `claude/taisei-rsi-worker-brief-20261218.md`, lane A 2 (supervisor Cycle 122). Agent, difficulty and seeds were fixed there: M161's agent exactly as played
(SHORT-143 + DB + HOLD1 + LIFE5 + SWEPT+BODY; no AIM, no LASER), lineage 48600, **Normal**, dev seeds 42152–42157, one per stage; 42158–42163 only if that game is lost. Nothing here tests a hypothesis.
Driver `research/rsi/vid8_whole_game_video.py`, tests `test_vid8_whole_game_video.py` (11). Videos: `research/rsi/evidence/videos/G2-8_whole_game_48600_normal/`.

## The game: one game tried, cleared on one credit

**All six stages, no continue, 5 lives lost, 19 Bombs, 3 lives in reserve at the end, 103,268 frames, score 50.1M.** One game says nothing about the rate (M161: 48 of 48 on fresh seeds).

| Stage (seed) | Starts in the film at | Last boss | Boss down | Frames | Lives in reserve, start → end | Bombs used | Hits | Lives lost at frame |
|---|---|---|---|---|---|---|---|---|
| 1 (42152) | 0:00 | 2:04 | 3:13 | 11,722 | 2 → 2 | 0 | 0 | – |
| 2 (42153) | 3:17 | 4:53 | 7:00 | 13,465 | 2 → 2 | 2 | 0 | – |
| 3 (42154) | 7:04 | 9:15 | 11:26 | 15,870 | 3 → 2 | 2 | 2 | 12,858 |
| 4 (42155) | 11:30 | 13:57 | 15:56 | 16,080 | 3 → 4 | 3 | 1 | – |
| 5 (42156) | 16:00 | 18:14 | 20:41 | 16,965 | 4 → 3 | 6 | 4 | 5,559; 13,311 |
| 6 (42157) | 20:45 | 21:52 | 28:48 | 29,166 | 4 → 3 | 6 | 5 | 20,143; 26,242 |

## Checks — all pass

| Item | Result |
|---|---|
| Same agent as M161 | the same wrapper reproduces the committed M161 game 48600 / 178800 on 152 of 152 fields, records, stage states and replay contents |
| Genuine clear | M161's test, account of lives and Bombs complete; open-loop replay in a fresh process equal at all six stage starts and ends; the one replay file passes the game's own `--verify-replay` (control without instant dialogue desyncs) |
| Frame-exact | every presented frame logged by the probe: 103,253 common frames, offset 0 in every stage, 0 mismatches of player position, projectile or laser count; every captured picture used once |
| Frames not shown | 0 in Stages 1–5; the last 15 of Stage 6, 170 frames after the boss is down: the playback fades out on a standing frame when the file ends, as in VID-3 to VID-7 |
| Full film | 384×288, 30 fps (every second frame, real speed), 28 min 51 s, 29,220,163 bytes (limit 30,000,000), sha256 `48a8684f…` |
| Highlight | last boss (Elly), the last 90.0 s up to one second after she is down, 640×480, 60 fps, all frames, 30,320,498 bytes, sha256 `40c04000…` |

**How it was rendered.** The genuine gl33 renderer (Mesa llvmpipe, Xvfb, X11 SDL3 taisei-3.4.12) played the replay file; `m5_frame_probe.c` captured every presented frame. A whole game is too long for one job, and a release build cannot start a
replay at a later stage, so `split_tsr` copied each stage's record and events byte for byte into a file of its own (each passes the game's verifier), and the six stages were rendered side by side and joined without re-encoding. A continuous
playback also enters each stage from its recorded player state. Between two stages the film shows the score screen's first 120 frames.

**Disclosed.**
- The Stage 6 runner job failed before rendering (a network break while it cloned the game source). Stage 6 was rendered in the worker's session with the same function.
- The highlight first came out at 58 MB; it was encoded again from that file (CRF 27).
- My frame check first allowed one missing frame. After I saw Stage 6's fade-out I let a film's last stage miss up to 20 frames, only at the very end and only after the last boss is down (tested).
- Viewed by eye: 18 frames decoded from both files (difficulty badge, lives, spell names, all six stages, the last boss going down). At 384×288 and 135 kbit/s the full film blurs in the densest scenes; the highlight does not.

**Decisions:** 311,451 of 600,000 (identity game 104,927, dev game 103,262, replay 103,262). `recompute` → identical.
