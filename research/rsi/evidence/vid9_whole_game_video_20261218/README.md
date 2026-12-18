# VID-9 — a whole Lunatic game on film (lane A, governance G4)

Brief `claude/taisei-rsi-worker-brief-20261218-c.md`, lane A 3. Driver `research/rsi/vid9_whole_game_video.py`, a thin wrapper over VID-8's pinned driver (`vid8_whole_game_video.py` a4676750…, not edited): same game child, renderer (genuine gl33 back buffers, Mesa llvmpipe, Xvfb, X11 SDL3, m5 frame probe; one runner per stage), frame checks and join.

**Agent (fixed by the supervisor):** M167's agent exactly as played, the final stack SHORT-143 + DB + HOLD1 + LIFE5 + SWEPT+BODY + LASER (`ltc`) + AIM, lineage **48600**, **Lunatic**, one credit. **Order of games (brief):** dev 42152–42157; if lost 42158–42163 once; then 42152–42157 with 48700.

## Games tried

| Game | Result | Decisions |
|---|---|---|
| **48600, 42152–42157 (the first game tried)** | **cleared on one credit**; lives at the stages' starts 2 / 2 / 4 / 3 / 5 / 5, at the end 4; Stage 6: 3 lives lost, 10 Bombs | 113,604 |

No other dev game was played. **Checks (`selected.json`):** identity = M167's committed Lunatic game 48600 / 175624 (made on an Intel runner), equal on all 170 compared fields incl. the replay file's content; the dev game's open-loop replay equal; the game's own `--verify-replay` passes and enters stages 1–6; genuine one-credit clear. Decisions of this play: 336,179 (identity, dev game, replay).

**Disclosed:** the container of my session restarted at ≈ 08:39 SGT while the first attempt of these two games was on Stage 5 (their outputs moved aside unchanged, not committed). The games were played again from the start with the same seeds and code; they are deterministic and nothing was chosen from the first attempt. That attempt used ≈ 142,000 decisions in finished stages plus two unfinished Stage 5 stages (≤ 60,030), so VID-9 in all ≤ 540,000 of ≤ 600,000.

## Film

Rendered on six runners (`vid9-render-20261218`, one per stage) from the one committed `.tsr`; joined, frame-checked and recorded in `result.json`; files under `research/rsi/evidence/videos/G2-9_whole_game_48600_lunatic/`.
