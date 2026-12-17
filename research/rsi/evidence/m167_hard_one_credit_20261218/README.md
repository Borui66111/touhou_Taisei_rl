# M167 — The whole game on one credit, on Hard and on Lunatic (lane A, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261218.md`, lane A 1 (supervisor Cycle 122). Run 1 of ≤ 3.
**H167:** the final stack clears all six stages in one game, without a continue, on Hard. Separate claim: on Lunatic.
Driver `research/rsi/m167_hard_one_credit.py` (thin), tests `test_m167_hard_one_credit.py` (15). The games are M161's (`m161_one_credit.py` 0df24aa7…, `whole_game.py` 7f9f0857…, the
separate library with patch 0003, the QA-19 account, the genuineness test); the stack is M166's (`m166_full_lasers.py` 3bc68fac…: `install`, `attach`). All pinned and imported, none edited.

## Step 0 — PASS (572,011 decisions of ≤ 700,000)

| Check | Result |
|---|---|
| Seeds | 175440–175451, 175500–175595, 175600–175695 free (307,114 files, ledger) |
| (a) One committed M161 Normal game (48600 / 178800, Intel runner) with AIM and LASER off | equal in every stage: 24 fields and records × 6, all six start and end states incl. the life account, the replay file (152 of 152 comparisons) |
| (b) One committed M166 episode per contact switch, Stage 6 Hard, fresh start, whole-game library, both in one process | LASER 48500 / 182103: 27 of 27 fields and records; FULL 48700 / 182107: 25 of 25. AIM acted in both (137 / 142 moves), LASER on 893 decisions |
| (c) One Hard pipeline game per contact switch (48600, seeds 175440–175445, runners) | both genuine, account complete, replay equal at all six stage starts and ends, the game's own `--verify-replay` passes (control without instant dialogue desyncs) |

**The two pipeline games (plumbing, not counted; both cleared on one credit):**

| Stage | LASER: lives start → end, lives lost | FULL: lives start → end, lives lost |
|---|---|---|
| 1 | 2 → 2, 0 | 2 → 2, 0 |
| 2 | 2 → 3, 0 | 2 → 3, 0 |
| 3 | 3 → 1, 2 | 3 → 3, 1 |
| 4 | 2 → 4, 0 | 3 → 4, 0 |
| 5 | 4 → 4, 2 | 4 → 4, 2 |
| 6 | 4 → 3, 3 | 4 → 2, 4 |

**What AIM and LASER do at a stage change: they start afresh, like every other layer.** Each stage's records begin with observation 0 (observations = decisions + 1 in all 12 stages); no history of enemies or lasers is carried over.
AIM acts on Stages 1, 3, 4 and 6 (297 / 795 / 657 / 280 changed moves in the LASER game); Stages 2 and 5 had no enemy big enough. **It had been tested on Stage 6 only (M162, M166).** LASER has nothing to predict on Stages 1 and 2.

Disclosed: my first comparison asked for equal `.tsr` sha256. That cannot hold, because the file records the wall clock (start time of each stage, measured frames per second). It now compares every stage record and event except those,
the game's own desync checksums included. The pipeline games ran on the driver of commit a6acfc76; later changes touch only the stack constant, the stack gate, the file comparison and the stops.

## Preregistration (fixed before any counted game)

**Stack, by the brief's rule (decision 3):** M166 is SUPPORTED (T-20261128-555), so **FULL + LASER**: DB + HOLD1 + LIFE5 + SWEPT+BODY + moving lasers + AIM. The runner and the collection check this against the ledger and refuse otherwise.

**Test.** 16 games × three lineages per difficulty, six consecutive seeds per game, one per stage: **Hard 175500–175595, Lunatic 175600–175695.** Caps 20k ×4 / 30k / 40k; a stage that hits its cap ends the game as not cleared (reported apart).
- **SUPPORTED (Hard)** iff ≥ **5 of 48** games are cleared on one credit, all of them genuine with a complete account, and the lowest-seed cleared game replays digest-equal.
- **Lunatic: the same bar, a separate claim.** 0 of 48 = NOT SHOWN; 1–4 = INDETERMINATE.
- **Checkpoint 1 = all 48 Hard games.** Lunatic is launched as soon as one Hard shard has played 5 minutes without failing; it does not wait for the outcome.
- **Report:** share of games alive after each stage; lives, Bombs, power at each stage start; life losses by stage and killer; hits without a life loss in bonus spells; lives left at the end; per lineage; which stage ends the lost games.
- **If Hard misses its bar,** the table of lives by stage says which stage to work on; no rerun with other rules.

**Runs.** 24 shards of 4 games (0–11 Hard, 12–23 Lunatic), job_id m167-cp1-20261218, jobs ≤ 330 min. Budget ≤ 12M, hard stop 15M. Stop per shard 600,360 = its own worst case, because four games start side by side and each reserves a
worst case; all shards at their stop plus step 0 make 14.98M. The replays are played only if they fit into what is really left. Crashes: T-20261128-470.

**Limits (disclosed in advance).** Two Hard pipeline games were seen, both cleared. AIM was never tested on Stages 1–4, nor LASER on Stages 1–4. The stack's parts were chosen on Stages 3–6 of single-stage games that start with three lives and 100 power.
LIFE5 is a Stage 5 rule. Three lineages share 16 seed groups per difficulty. A one-frame reaction and a shield that reads exact positions are not human-like.

**Limits, what the stack reads (QA-20).** It is not observation-only. AIM picks its target by an ordinary enemy's `max_hp` (≥ 20,000) and `damageable`; the moving-laser layer reads a laser's `death_time`, `timespan`, `time_shift` and `speed`, so it knows
when a laser will stop growing; the telegraph fork (M121) reads `death_time`. These simulator values are neither on screen nor in the policy's input. No later snapshot is read.

## Checkpoint 1, Hard — SUPPORTED (first capability): 46 of 48 games cleared on one credit (bar 5)

Runs 50121770766 / 50121791591 / 50121810119 / 50121829920, 12 shards, 5,211,012 decisions, no crash, no game cut by a stop, no stage cap reached. By lineage 14 / 16 / 16 of 16 (48500 / 48600 / 48700); Wilson 95 % interval 86–99 %.
Every game has a complete account of lives and Bombs, 0 uncovered gains, 0 chain failures, no unexplained invulnerability. The lowest-seed cleared game (48600 / 175500) replays equal at all six stage starts and ends from its single
replay file and passes the game's own `--verify-replay` (control desyncs). `recompute` reproduces the result; a separate recount from the raw runner files, without the project's modules, agrees (`recount/raw_recount_hard.txt`).

| Stage | Entered → cleared | Lives lost (game's counter) | Hits | Saved by a death-bomb | Lives in reserve at the start | Bombs | Power | Lives lost to lasers |
|---|---|---|---|---|---|---|---|---|
| 1 | 48 → 48 | 2 | 15 | 13 | 2.00 | 3.00 | 100 | 2 |
| 2 | 48 → 48 | 7 | 26 | 19 | 1.96 | 0.79 | 491 | 0 |
| 3 | 48 → 48 | 47 | 121 | 66 | 2.81 | 1.15 | 482 | 3 |
| 4 | 48 → 48 | 18 | 52 | 34 | 2.85 | 1.54 | 497 | 6 |
| 5 | 48 → 48 | 100 | 227 | 127 | 3.62 | 1.12 | 487 | 35 |
| 6 | 48 → **46** | 155 | 307 | 152 | 3.50 | 0.81 | 494 | 92 |

- **Games alive after each stage:** 48 / 48 / 48 / 48 / 48 / 46. **Both lost games belong to 48500 and end on Stage 6** (175500 at frame 30,493 after 10 lives lost, 175590 at frame 20,740 after 9).
- **Lives lost per game:** 5 / 6 / 7 / 8 / 9 / 10 in 8 / 8 / 18 / 12 / 1 / 1 games, mean 6.9 (Easy 3.9, Normal 5.2 in M161). **In reserve at the end of the cleared games:** 1 / 2 / 3 / 4 / 5 in 13 / 17 / 7 / 8 / 1 games.
- **The margin is thin:** 13 of the 46 clears end with one life in reserve. Stages 5 and 6 take 255 of 329 lives, lasers 127 of those (half; on Easy and Normal, without LASER and AIM, it was 291 of 394). Stage 3 is new as a cost: 47 lives.
- **Every one of the 329 lives was lost with an empty Bomb stock.**
- **Hits that cost no life:** 8, all on Stage 3, 259 steps before its end, in exactly the 8 games with ≥ 300 voltage. That is the boss's bonus spell, where the game takes no life and refuses Bombs (M161, Hard threshold 300). No clear would be lost
  if they had cost a life. The driver's own table (`cp1.json`, `map`) counts them as real losses (Stage 3: 55, lasers 11); the table here uses the game's counter.

**What AIM does per stage (asked by the supervisor, Cycle 123; `recount/aim_by_stage_hard.txt`; report only, there is no arm without AIM).** "Near AIM" = while AIM speaks or within 60 decisions after it changed a move.

| Stage | Big enemies per game | AIM speaks / changes the move, % of decisions | Hits near AIM | Lives lost near AIM | Life items taken (48 games) |
|---|---|---|---|---|---|
| 1 | 1 | 5.0 / 2.4 | 0 of 15 | 0 of 2 | 0 |
| 3 | 2 | 6.7 / 4.4 | 14 of 121 | 3 of 47 | 0 |
| 4 | 2 | 6.6 / 3.0 | 2 of 52 | 1 of 18 | 1 |
| 6 | 1 | 1.6 / 0.6 | 0 of 307 | 0 of 155 | 48 |

On Stages 1, 3 and 4 AIM brings no life item: the one on Stage 4 is a single game, while on Stage 6, the stage it was made for, all 48 games take theirs. It costs little there too: at most 4 of 67 lives. So outside Stage 6 I see neither a gain in lives nor a clear
harm. (On Stages 2 and 5 it never speaks; the 48 life items of Stage 5 are LIFE5's.) Lives from score: 0 / 38 / 45 / 48 / 41 / 42 by stage.

**What this does not show.** Not the policy alone; not a human-like reaction (one frame); not sealed seeds; not which of AIM and LASER matters, because no game was played without them on Hard. 16 seed groups shared by three lineages. Dialogues are skipped.
