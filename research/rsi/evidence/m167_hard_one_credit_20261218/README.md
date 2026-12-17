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
