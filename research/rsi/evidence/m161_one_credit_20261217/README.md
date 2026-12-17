# M161 — Play the whole game on one credit (lane A, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261217-b.md`, lane A 2 (supervisor Cycle 115). LONG, run 1 of ≤ 3: **step 0 only; not preregistered, no counted game.**
Files: patch `my_test/sim_rebuild/0003-sim-next-stage.patch` + `build_whole_game_sim.sh` (a separate library), `research/rsi/whole_game.py` (several stages in one
process), `full_stack.py` (std_stack + the contact switch), driver `m161_one_credit.py`, tests `test_m161_one_credit.py` (17).

**H161:** the standard stack clears all six stages of Taisei in one game, without a continue, on Easy.

## (a) What the game carries from stage to stage (Taisei 5668c41b)

`src/menu/common.c` start_game_do_leave_stage → `src/stage.c` _stage_enter. On entry the game writes the player into the replay (`replay_stage_new`), wipes the player
(`player_init`) and copies back exactly what the replay stores (`replay_stage_sync_player_state`). Whatever is not stored there is reset.

| State | At the next stage |
|---|---|
| Lives, life fragments, Bombs, Bomb fragments | carried |
| Stored power (100 per level, up to 600) | carried |
| Point item value, score, graze | carried |
| Lives / Bombs / continues used (totals) | carried |
| Position | carried, rounded down to whole pixels |
| Keys held | carried |
| **Extra lives already given for score** | **recomputed from the score** (`player_stage_post_init` counts the thresholds passed and gives nothing). Thresholds: 5M, 10M, 20M, 35M, 55M … |
| Voltage | reset to 0 |
| Power surge | reset (off) |
| Invulnerability, Bomb, respawn timers; stage statistics; frame counter; RNG | reset; new seed per stage |

**What happens between two stages also changes the state**, and the new call plays it through the game's own code:
- From the clear on, every item on screen flies to the player and can no longer be missed; no damage is possible.
- 60 frames after the clear: the clear bonus, stage × 1M + voltage × (point item value / 25) + lives × point item value × 5. It often passes an extra-life threshold.
- The game then waits for the fire key (accepted 120 frames after the clear) and fades out.
- At 600 power the game starts a power surge by itself (its default setting `auto_surge`), which costs 200 power; this can happen on the score screen.

**One premise of the brief is not right, and I say so here:** score lives would not be handed out twice by chaining separate episodes through `initial_*`, because the game
recomputes the count from the score. Chaining would still be wrong in other ways: it leaves out the clear bonus, the items collected after the clear, the position, the
totals (continues) and the single replay. So the new call is needed all the same.

## (b) The new call

`taisei_sim_next_stage(sim, seed)`, patch 0003 (108 added lines, none changed or removed). Only after a genuine clear of a story stage outside practice mode: runs the
score screen without input, presses fire as soon as the game accepts it, lets the stage end with the game's own `GAMEOVER_WIN`, then calls `stage_enter` for the next story
stage, as the game's menu code does. It gives no life, Bomb, item or score and applies none of the `initial_*` fields. The pinned library, its patch and build script
are untouched.

Checks of the call:
- **Nothing else changed:** one process with the new library plays five committed episodes one after another, each equal on all 22 compared fields: S3L 180201, S5N 185111
  and S6E 185202 of M155's `body` arm, and the HOLD1 and LIFE5 identity episodes of `std_stack` (82,891 decisions). The same run shows that the layers restart cleanly between stages.
- It refuses a stage that is still running, a stage out of order, another difficulty and practice mode.

## (c) Driver

One process per game. `whole_game.GameNative` gives every stage's environment the same native player; `RepoState` puts every module of this repository back as it was before the
first stage, so observation, fork histories and layers start afresh at each stage. Stack: DB + HOLD1 + LIFE5 + SWEPT+BODY (`full_stack.py`; the contact layer sits under LIFE5, so LIFE5's
safety test reads the frames the shield plays with). M160's member has a switch, off.

## (d) One whole pipeline game — and it is cleared on one credit

Lineage 48600, Easy, seeds 175970–175975 (pipeline seeds; **plumbing only, not counted**). **All six stages cleared, no continue, 2 lives lost, 12 Bombs, 102,882 decisions, score 39.6M.**
Every stage's clear passes the genuine-clear checks; no unexplained invulnerability.

| Stage | Frames | Lives in reserve, start → clear | Bombs | Power | Score at the clear | Lives lost |
|---|---|---|---|---|---|---|
| 1 | 11,992 | 2 → 2 | 3 → 3 | 100 → 485 | 0.76M | 0 |
| 2 | 12,842 | 2 → 2 | 3 → 4 | 575 → 435 | 3.48M | 0 |
| 3 | 16,969 | 3 → 3 | 4 → 1 | 435 → 535 | 7.57M | 0 |
| 4 | 15,817 | 4 → 4 | 1 → 1 | 405 → 540 | 15.16M | 0 |
| 5 | 16,456 | 4 → 5 | 1 → 1 | 410 → 510 | 25.38M | 1 |
| 6 | 28,806 | 5 → 5 | 1 → 0 | 585 → 545 | 39.60M | 1 |

- **Lives grow along the game**: score lives from the clear bonuses, and LIFE5's free life on Stage 5. Bombs do not: the game enters Stage 4, 5 and 6 with one.
- The open-loop replay from the single replay file (`games/48600_175970.replay.json.gz`) is equal to the game at every stage's start and end, 6 of 6, digests included.
- The one `.tsr` file holds all six stages and passes the game's own `--verify-replay` without a desync, all six stages entered. Control: without instant dialogue it desyncs in Stage 1.
- **One game says little about the rate.** It is one lineage on one set of seeds. The test is 48 games per difficulty.

**Step 0: PASS.** 288,655 decisions (identity 82,891, game 102,882, replay 102,882) of ≤ 1M, plus about 50,000 plumbing decisions while the call was written (a committed S4L clear
replayed three times and up to 600 frames of the next stage). Library 912f9d45… (`build_whole_game_sim.sh`); torch 2.9.1+cu128 CPU; Python 3.13.18. The identity child ran on its own before the
game, with the same code. My first reading of the game's log needed a debug build and counted no stages; it was replaced by the resource log, nothing was played again.

## QA-19 (auditor, run 32, MINOR) — fixed before any counted game

**Finding:** the one-credit check could not see a gift at a stage change: lives, Bombs, fragments, power or score could have jumped and the game would still have counted as genuine.

**Fix (read only; no rule, layer or call of the game changed):** `whole_game.Account` keeps an account of lives and Bombs on every step, in the game's own units (`src/player.c`: 5 fragments = 1 life, 500 = 1 Bomb).
- **Inside a stage:** a gain in a step must be covered by a passed score threshold (5M, 10M, 20M, 35M, 55M …), by items that vanished in that step, or by the refill to 3 Bombs after a lost life.
- **At a stage change:** the player may gain what score thresholds and the items still on screen at the clear can give, nothing more. Power, point value and score beyond the clear bonus are listed.
- Any uncovered gain, a death or Bomb that costs nothing, or a missing account makes the game not genuine (`m161_one_credit.balance`). The auditor's repro is now a test and fails as it should (4 new tests, 21 in all).

**On the real game:** the committed pipeline game replayed with the account (102,882 decisions; `checks/qa19_replay.json`): equal at all six starts and ends, **0 uncovered gains in 102,882 steps, all five stage changes covered.**

| Stage change | Lives | Passed thresholds | Bomb fragments | On screen at the clear | Power |
|---|---|---|---|---|---|
| 1 → 2 | 0 | 0 | +100 | 1 Bomb fragment | +90 |
| 2 → 3 | +1 | 1 | 0 | nothing | 0 |
| 3 → 4 | +1 | 1 | 0 | no life or Bomb item | −130 (a surge started) |
| 4 → 5 | 0 | 0 | +100 | 1 Bomb fragment | −130 (a surge started) |
| 5 → 6 | 0 | 0 | +100 | 1 Bomb fragment | +75 |

No score at any stage change goes beyond the clear bonus and the items on screen. Step 0 in total: 391,537 decisions of ≤ 1M. The replay ran on a game library built here (e2f831b5…).

## Preregistration (run 2 of ≤ 3; fixed before any counted game)

**The stack, by the brief's rule and from final results only:** SHORT-143 + DB + HOLD1 + LIFE5 + **SWEPT+BODY** (M155 final, SUPPORTED: T-20261128-535). HOLD1 stays on at Stage 5 (M158 SUPPORTED). M160's member is off (not final).

**Test.** 16 games × three lineages per difficulty; six consecutive seeds per game, one per stage. Easy 178700–178795, Normal 178800–178895 (scanned free). Caps per stage 20k / 20k / 20k / 20k / 30k / 40k; hitting a cap ends
the game as not cleared.
- **SUPPORTED (Easy, first capability)** iff ≥ **5 of 48** games are cleared on one credit (Stage 6 cleared, continues 0, never game over, no unexplained invulnerability, and since QA-19 a complete account of lives and Bombs
  without an uncovered gain) AND the lowest-seed cleared game replays digest-equal from the single replay file.
- **Normal: the same bar, a separate claim.** 0 of 48 on a difficulty = NOT SHOWN; 1–4 = INDETERMINATE.
- **Report:** share of games alive at the end of each stage; lives, Bombs, power at each stage start; life losses per stage and killer; mean stages cleared per game; what changed at each stage change of the cleared games.

**Runs.** 24 shards of 4 games (0–11 Easy, 12–23 Normal), job_id m161-cp1-20261217, stop per shard 600,360 = its own worst case; total if every stop is reached 15.1M (budget 16M, hard 19M). Jobs ≤ 330 min. A crashed game
follows T-20261128-470. A runner job that fails before any game may be relaunched unchanged, disclosed.

**Limits (disclosed in advance).** One pipeline game was seen (cleared; not counted). The stack's parts were tested on single stages that start with three lives and 100 power; here lives, Bombs and power carry over. HOLD1, LIFE5
and SWEPT+BODY were never tested together on single stages. LIFE5 is a Stage 5 rule. Three lineages share 16 seed groups per difficulty. A 1-frame reaction is not human-like.

## Relaunch (12-17, disclosed; nothing preregistered changed)

The first launch of all 24 shards failed before any game: the simulator sets the C locale, and Python on the runners then read the ledger as ASCII (T-20261128-537; fixed in the fan-out workflow with `PYTHONUTF8=1`). 96 of 96 games ended
within 0.4 s; 0 decisions were played and nobody has seen a game. The failed outputs were moved unchanged to `fanout/results/m161-cp1-20261217-failed1/`, because their budget files already held each shard's full stop (a failed game is
charged its worst case) and would have refused every game of a relaunch. The eight specs were then pushed again with the same job_id, shard names, arguments and stops (files `m161-cp1-20261217-a2.json` … `-h2.json`; T-20261128-538).

## Easy — SUPPORTED (first capability): 48 of 48 games cleared on one credit (bar 5)

Runs 49972979380 / 49972987139 / 49972995613 / 49973004472, 12 shards, 5,080,109 decisions, no crash, no game cut by a stop. Every lineage 16 of 16. Every game clears all six stages without a continue; no unexplained invulnerability, no
uncovered gain of a life or a Bomb on any step or stage change (QA-19 account), 0 chain failures. The lowest-seed game (48500 / 178700) replays digest-equal at all six stage starts and ends from its single replay file, and passes
the game's own `--verify-replay` (control without instant dialogue desyncs, as it must). A separate recount from the raw runner files, without the project's modules, agrees (`recount/`).

| Stage | Entered → cleared | Lives lost (game's counter) | Hits | Saved by a death-bomb | Lives in reserve at the start | Bombs | Power |
|---|---|---|---|---|---|---|---|
| 1 | 48 → 48 | 0 | 0 | 0 | 2.00 | 3.00 | 100 |
| 2 | 48 → 48 | 0 | 0 | 0 | 2.00 | 2.90 | 499 |
| 3 | 48 → 48 | 1 | 41 | 20 | 3.00 | 2.54 | 483 |
| 4 | 48 → 48 | 7 | 30 | 23 | 3.96 | 1.15 | 494 |
| 5 | 48 → 48 | 79 | 177 | 98 | 4.50 | 1.23 | 500 |
| 6 | 48 → 48 | 101 | 226 | 125 | 4.21 | 1.13 | 494 |

Lives lost per game 2 / 3 / 4 / 5 in 1 / 15 / 19 / 13 games (mean 3.9); 2 to 5 in reserve at the end. Of the 180 lives lost on Stages 5 and 6, lasers take 141.

**The result is far above the bar, so I tried to break it before writing it down:**
1. **The narrow spread (2–5 lives lost in every game) is real.** All 180 lives lost on Stages 5 and 6 were lost with an empty Bomb stock. A lost life refills the stock and the next hits are death-bombed, so one life takes several hits and the count
   evens out. Earlier single-stage games show the same spread without any whole-game code (M159's map on S6E: mean 2.3, variance 0.27).
2. **20 hits on Stage 3 cost no life and no Bomb. This is the game's own rule, not a gift of the simulator.** Stage 3's boss has a bonus spell (`AT_ExtraSpell`) that appears at 50 voltage or more on Easy; `player_realdeath` returns before the life is taken
   ("deaths in extra spells don't count"), and Bombs are refused there. It appeared in exactly the 20 games with ≥ 50 voltage, and the player was hit in all 20. The same is in older single-stage games (M132: 9 of 9). The driver's map (`cp1.json`)
   lists them as real losses on Stage 3 (21 instead of 1), as M150's hit count does everywhere; the table above uses the game's counter. Even if each had cost a life, every game would have kept at least one.
3. **One more game** (48700 / 178700) was replayed, and the preregistered one (48500 / 178700) a second time, each in a fresh process: equal at all stage starts and ends; the game's own verifier passes on both.

**Why it is so much better than the single-stage rows** (S6E 29 of 48 from a fresh start, M159): Stage 6 starts with 4.2 lives in reserve instead of 2 and with about 490 power instead of 100. My reading, not tested.

**What this does not show.** Easy only. The agent is SHORT-143 with fixed rules around it (shield that reads exact positions, death-bomb rule, HOLD1, LIFE5), not the policy alone, and it reacts within one frame. 16 seed groups shared by three lineages. Dialogues are
skipped. Seeds are fresh but not sealed.

## Normal — SUPPORTED (separate claim): 48 of 48 games cleared on one credit (bar 5)

Runs 49975821294 / 49975831426 / 49975841856 / 49975849632, 12 shards, 5,135,164 decisions, no crash, no game cut by a stop. Every lineage 16 of 16; 0 chain failures, 0 uncovered gains, no unexplained invulnerability. The lowest-seed game (48500 / 178800)
replays digest-equal at all six stage starts and ends and passes the game's own verifier. `recompute` reproduces both difficulties; the separate raw recount agrees.

| Stage | Entered → cleared | Lives lost (game's counter) | Hits | Saved by a death-bomb | Lives in reserve at the start | Bombs | Power |
|---|---|---|---|---|---|---|---|
| 1 | 48 → 48 | 0 | 0 | 0 | 2.00 | 3.00 | 100 |
| 2 | 48 → 48 | 0 | 2 | 2 | 2.00 | 2.83 | 511 |
| 3 | 48 → 48 | 20 | 89 | 50 | 3.00 | 1.79 | 485 |
| 4 | 48 → 48 | 15 | 40 | 25 | 3.58 | 1.19 | 495 |
| 5 | 48 → 48 | 102 | 226 | 124 | 4.27 | 1.48 | 497 |
| 6 | 48 → 48 | 112 | 248 | 136 | 4.04 | 1.17 | 502 |

Lives lost per game 3 / 4 / 5 / 6 / 7 in 3 / 10 / 14 / 17 / 4 games (mean 5.2). **The margin is smaller than on Easy:** lives in reserve at the end 0 / 1 / 2 / 3 or more in 1 / 8 / 16 / 23 games (Easy never below 2).

The same checks as on Easy (`recount/distributions_normal.txt`): all 249 lives were lost with an empty Bomb stock. 19 hits cost no life; all 19 fall in Stage 3's bonus spell, which appeared in exactly the 19 games with ≥ 125 voltage (the game's threshold on Normal).
**One clear leans on that rule:** 48500 / 178824 ended with no life in reserve and had one of these hits. Counted as a lost life, it would leave 47 of 48. One game of each other lineage (178800) was replayed as well: equal.

## Result (final)

**H161 SUPPORTED on Easy and, as a separate claim, on Normal: 96 of 96 whole games cleared on one credit.** M161 used ≈ 11.4M decisions of 16M, replays included.

- **Where the lives go:** Stages 5 and 6 take 394 of 437 lives (Easy 180 of 188, Normal 214 of 249), lasers 291 of these 394. These two stages decide harder difficulties.
- **Not shown:** Hard and Lunatic; other characters; the policy without the shield and the rules; sealed seeds. With 48 of 48 the true rate could still be about 94 % (one-sided 95 % bound for independent games; the games share seeds and lineages, so the real bound is wider).

**Limits, added 2026-12-18 (QA-20, wording only; no rerun, no number changed).** The shield is not observation-only. Its telegraph fork (M121, part of the stack played here) reads each laser's `death_time` from the simulator, so it knows how long a warning line lives. That value is neither on screen nor in the policy's input. No later snapshot is read. AIM and the moving-laser layer were not part of this stack.
