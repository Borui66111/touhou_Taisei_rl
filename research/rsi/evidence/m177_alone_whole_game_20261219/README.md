# M177 — SAFE-215 alone on the whole game, Easy, one credit (lane A; report-only map)

Brief `claude/taisei-rsi-worker-brief-20261219.md`, lane A 2 (supervisor Cycle 132). Driver `research/rsi/m177_alone_whole_game.py`: every stage is M169's pinned
evaluation child (`m169_safe_eval.py`: policy argmax, native wall mask, learned Bomb head unforced, no shield, no rule, swept inputs, skip loader) run inside M161's
whole-game process (`whole_game.py`: one native player, next stage by `taisei_sim_next_stage`, repository modules restored between stages, QA-19 account on every
step). Seeds 173000–173095 (16 games × three lineages), pipelines 175470–175475. Rule, budget and launch gate in the driver's docstring.

## Step 0 — PASS (233,885 decisions of 400,000; `checks/checks.json`)

- **(b) identity:** M169's committed CP3 S5E episode 48500 / 182482 (Intel runner, 15,224 decisions) played by the child inside the whole-game process (fresh
  reset, whole-game library) and by M169's own child (separate process, normal library, run mode with its input/logit recorder switched on): every input vector
  and movement logit equal on **all 15,224 forward passes** (the brief asks for the first 2,000); both equal the committed episode on every tti row and record field
  (only `task` differs). The M169 child was charged its worst case (30,015) because its record is assembled afterwards.
- **(a) pipeline game** (48600, 175470–175475; runner run 50359429532, Intel Xeon): **5 stages cleared, lost on Stage 6** (not counted); chain and account clean
  at every step and stage change (lives gained by score 0 / 1 / 1 / 1 / 0 at the five stage changes); every cleared stage genuine; swept inputs with the
  independent recomputation on every stage; open-loop replay equal at all six stage starts and ends; the game's own `--verify-replay` passes on the single `.tsr`
  (stages 1–6 entered; control without instant dialogue desyncs). 94,323 decisions.
- Seed scan 173000–173095 and 175470–175479: free. Models = M169's SAFE-215 of each lineage (its gate).

## Limits
- One pipeline game was seen (it reached Stage 6 alone); it is not counted.
- 12 shards at their stops (7.2M) do not fit under the 6M hard stop: shards 0–8 start first, shards 9–11 only when `launch_gate()` holds.
- The stage's own genuine-clear check is M169's (`m110.genuine_learned` through M153's `assemble`); the whole-game tests (chain, account, balance) are M161's.

## Result — NOT_SHOWN (final; `result.json`, recompute equal, separate raw recount `recount/raw_recount.py` equal)

**0 of 48 whole Easy games cleared on one credit by SAFE-215 alone (bar 5).** All 48 games are genuine up to where they ended (chain, QA-19 account and
stage-change balance clean in every game; every cleared stage passes its own check); none was cut by a cap or a stop; 0 crashes. No clear → no replay.

| Stage | Entered | Cleared | Lives lost | Lives gained by score | Bombs | Hits by killer (laser / body / end-point / swept-only) |
|---|---|---|---|---|---|---|
| 1 | 48 | 48 | 0 | 0 | 7 | 0 / 0 / 1 / 0 |
| 2 | 48 | 48 | 3 | 0 | 52 | 0 / 4 / 4 / 0 |
| 3 | 48 | 48 | 46 | 0 | 159 | 15 / 0 / 53 / 6 |
| 4 | 48 | 48 | 35 | 13 | 84 | 3 / 1 / 46 / 2 |
| 5 | 48 | 44 | 116 | 44 | 307 | 102 / 7 / 79 / 4 |
| 6 | 44 | 0 | 112 | 5 | 208 | 55 / 11 / 63 / 12 |

- **Stage reached:** 44 games enter Stage 6 and all 44 end there (game over); 4 end on Stage 5. By lineage 0 / 0 / 0.
- **Game overs by killer:** Stage 6 end-point projectile 23, laser 16, body 3, swept-only 2; Stage 5 laser 2, end-point 2.
- **Stage 6 (report only):** the games enter it with 1.16 lives in reserve on average (0–3), 0.95 Bombs, ≈ 499 power; they survive a median 19,164 frames
  (3,920–28,019) of the 40,000 cap; by lineage 18,871 / 20,096 / 18,872 frames on average.
- Lives lost by stage are the game's own death counter; hits that cost no life (bonus-spell rule, Stage 3) are counted under hits only.
- **Decisions:** 4,523,679 in all (step 0 233,885 + games 4,289,794; 89,371 per game); hard stop 6M held, soft 5.5M held. Shards 0–8 (runs 50372415170,
  50372456955, 50372499926), shards 9–11 after the launch gate (run 50379841618; 5,374,861 ≤ 6M at launch).

## Reading
- The policy alone loses most of its lives on Stages 5 and 6, and Stage 5 alone costs 116 lives against 44 gained by score. Lasers are the largest killer on
  Stage 5 (102 of 192 hits) and a large one on Stage 6 (55 of 141). Single-stage numbers (M169: S5E 38 of 48 alone) do not carry into a whole game, where
  Stage 6 is entered with about one life in reserve.
