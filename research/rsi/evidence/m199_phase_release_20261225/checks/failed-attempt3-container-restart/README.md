# step 0 Part B, attempt 3 — killed mid-Stage-2 by a CONTAINER RESTART (infrastructure, not the arm)

Attempt 3 is the re-run of step-0 Part B on the **fixed** driver (`b23480db4d`: `play_stage` calls
M192's `_M192_PLAY`, so this task's guard is the only one on the pinned `m152.install_hold` call),
launched after the amendment event **T-20261128-668** was committed and pushed, exactly in the order
brief `claude/taisei-rsi-worker-brief-20261225-c.md` sets out.

**It never reached Stage 5 or Stage 6, so `b4` and `b5` were not tested.** The worker container this
session runs in restarted — `uptime -s` reports **system boot 2026-12-25 00:40:26 UTC (08:40:26 SGT)**,
the same minute the child stopped writing — and the whole-game child was SIGKILLed while playing
Stage 2. The parent therefore never reached `bud.settle`, which is why `../budget_localb_3.json` had
to be written by hand; it says so in the file itself.

**Charged 150,090**, the game's own worst case, by the pinned rule T-538: the attempt reached the
simulator and played frames. Zero is reserved for a crash before a single frame (M195 attempt 0,
M198 CP1 run 1, this task's own attempt 0) and is not claimed here.

## What the one complete stage already proves: the nested-guard defect is FIXED

Stage 1 holds no target cell, so the arm must cancel every alive Bomb request there and release
nothing. Its committed `pipeline/s1l/m199_wgdbt_of_48600/bomb/190724.hold3.json` reads:

| quantity | attempt 3 (fixed) | attempt 2 (nested guard) |
|---|---|---|
| alive Bomb requests **seen by this task's guard** | **29** | **0** |
| cancelled | 29 | 0 |
| released (correct: no target cell in Stage 1) | 0 | 0 |
| not-alive (death-bomb) requests, path untouched | 1 | 1 |

with the pinned M152 layer **REF and nothing cancelled** (`190724.hold.json`: `arm: ref`,
`cancelled: []`), the three per-decision box assertions holding on **all 12,357** snapshots
(`active_mismatch` / `frame_mismatch` / `phase_type_mismatch` / `missing` all 0), 12,356 decisions,
7,273 of them boss-active, and the stage's two activation runs (midboss, boss) segmented per attack.

In attempt 2 the same record showed **zero** alive requests at this guard, because M194's DBONLY
guard sat below it and cancelled everything first. **Requests now reach the release rule.** What is
still untested is the other half of the bar — that a release actually fires inside one of the three
selected cells at stock >= 2 (`b4`) and nowhere else (`b5`) — and only Stages 5 and 6 can show it.

## Why there is no attempt 4 in this session

Part B has now charged **510,200** of Ruling 1's **600,000** (attempt 1 150,090 + attempt 2 210,020 +
attempt 3 150,090) and step 0 **616,174** of **700,000**. A re-run costs ~210,020 (the pipeline game
and its pipeline replay), which would put Part B at 720,220 and step 0 at 826,194 — **over both**.
The limits were not raised to get past this, and `cmd_runner` still refuses every counted CP2 game.
The supervisor has the question. The 7,500,000 hard stop is NOT at risk either way: even with a
fourth attempt the realistic maximum under the phase caps is 826,194 + 1,277,000 + 4,600,000 +
150,090 = **6,853,284**.
