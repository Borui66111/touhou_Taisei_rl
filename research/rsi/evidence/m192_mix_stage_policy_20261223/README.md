# M192 — per-stage policy composition over the whole Lunatic game on one credit (lane A)

Brief `claude/taisei-rsi-worker-brief-20261223-b.md`, lane A 1 (supervisor Cycle 158). Driver `m192_mix_stage_policy.py` (thin over the pinned
`m190_move_whole_game.py` → `m178_safe_base_fresh.py` → `m176_safe_whole_game.py` → M167 → M161; no pinned file edited); tests
`test_m192_mix_stage_policy.py`; separate stdlib raw recount `recount/raw_recount.py` (committed before any counted game).

**H192.** A whole-game stack that uses **MOVE's stack child for Stages 1–5 and SAFE-215's for Stage 6** loses fewer lives over the whole Lunatic game on one
credit than the all-SAFE-215 stack (M178's arm). No training: a composition of two already verified components. M190's per-stage split is the reason to test it
(lives lost MOVE / SAFE: S1 1 / 12, S2 4 / 13, S3 53 / 55, S4 19 / 26, S5 108 / 110, **S6 177 / 159**), and under stage-wise additivity the composition is
185 + 159 = 344 v 375 lives (L ≈ 0.917).

- **Arm MIX-6:** M190's whole game (one credit, QA-19 account, stage-change balance, FULL + LASER, instant dialogue, one native process per game) with the
  child chosen by the stage number at each stage start: **stages 1–5 = M190's MOVE branch, reached through `m190.play_stage` itself** (so the MOVE child is
  M186's, call for call: M175's 18 appended moving-laser hit times, M170's sync-check answer, M166's installer FULL + LASER, the swept record, M169's skip
  loader, M175's 630-input loader, `<prefix>.m186.json`, M173's loaded-policy record), **stage 6 = M176's SAFE stage unchanged** (= M178's SAFE arm). The model
  is chosen per stage in the parent by this driver's `stage_argv`: MOVE = M182's MOVE of the lineage (M182's gate), SAFE = M173's SAFE-215 (M173's gate).
- **Seeds:** M178 / M190's Lunatic games **173192–173287** (16 × 3 lineages = 48; six consecutive seeds per game), played once more by MIX only.
  **Comparator = M178's committed SAFE Lunatic games** (`evidence/m178_safe_base_fresh_20261219/cp1/safe`, sha-checked against M178's manifest, loaded by M178's
  own loader, reproducing its result.json: 375 lives lost, 46 of 48 clears), **not replayed**. M190's committed MOVE-WG result is read (manifest-checked) for the
  report only. Pipelines **190700–190705**; step 0 (b) re-uses M190's committed probe start 48600 / 190694 for an identity comparison only.
- **Bars (48 paired games, lives lost = last stage end deaths − first stage start deaths):** **SUPPORTED** iff L = lives lost MIX / SAFE ≤ **0.95** AND the
  paired-game bootstrap 95 % upper bound of L < **1.00** (10,000 resamples, `random.Random(176)`, ratio of sums — M176's pinned bootstrap) AND D = MIX − SAFE
  genuine one-credit clears ≥ **0** AND every clear of both arms genuine (one credit, no continue / practice / game over, chain, account, balance, no unexplained
  invulnerability) AND no lineage loses more than 2 clears AND the lowest-seed MIX clear replays digest-equal and passes the game's own `--verify-replay`.
  **FALSIFIED** iff L ≥ 1.00 or D ≤ −3. Else INDETERMINATE.
  *The effect-size bar is 0.95, not M190's 0.93, because the predicted effect here is L ≈ 0.92 from already-verified parts and the statistical weight is carried
  by the paired bootstrap (supervisor's instruction in the brief). Whether L ≤ 0.93 is reported and decides nothing.*
- **Report (decides nothing):** lives lost / Bombs (learned / rule) / games lost by stage, the resources carried into Stage 6, clears with ≤ 1 life in reserve,
  frames per lost life, by lineage and without 48700, and the same table for M190's committed MOVE-WG arm (including the additive prediction).
- **Budget:** soft 5.5M, hard 6.5M (step 0 + games + one replay). 48 own worst cases (150,090 each) do not fit, so the games run in two waves of **one game per
  shard, every stop equal to one game's own worst case** (no game is ever refused): `main` = the first **39** games of the queue; `rest` = every game still
  missing (normally the last 9), launched only when `rest-stops` shows that step 0 + the charged decisions of finished main shards + the stops of unfinished ones
  + all rest stops + the replay reserve stay inside 6.5M, else INCOMPLETE. A crashed game follows T-20261128-470.

## Step 0: PASS (486,533 decisions <= 600,000; local Intel Xeon @ 2.10 GHz, pinned math env, torch 2.9.1; normal library bfba65a4..., whole-game library 7ce1a07e...)

`m192_mix_stage_policy.py local` then `step0` -> `checks/checks.json`. All eight conditions true
(`seed_scan`, `models`, `identity_game`, `probe`, `pipeline`, `handover`, `budget`, `main_fits`):

- **(a) identity:** with the switch forced to SAFE for every stage, M178's committed SAFE Lunatic game 48600 / 173228 (Intel runner, cleared, 102,860 decisions)
  played through this driver equals it on all **182** comparisons (game record incl. account, every stage's records and skip / swept side
  records, the replay file's events) and on its decision count.
- **(b) probe:** the first 200 forward passes of this driver's MOVE child on Stage 1 Lunatic 48600 / 190694 equal **both** of M190's committed probe files
  (its whole-game MOVE child and M186's own child): inputs (630), movement logits and skill logits equal on every row.
- **(c) the switch:** the MIX pipeline game 48600 / 190700 (`--check`, independent swept recomputation) **cleared the whole game on one credit**
  (6 stages, 106,784 decisions): per stage the child the switch names, with that child's committed model and side records — **MOVE on stages 1–5**
  (`m182_move_of_48600.pt`, sha 7bcfadd6…, `.m186.json` present) and **SAFE-215 on stage 6** (`cp1_model_phase215.pt`, sha 2f979091…, no MOVE input record);
  chain and balance clean, no unexplained invulnerability, the open-loop replay equal at every stage start / end, and the game's own `--verify-replay` passes
  (and desyncs without instant dialogue, as the control expects).
- **(d) hand-over into Stage 6:** deaths (3) and Bombs used (13) carried exactly, lives 5, Bombs 1 and point-item value unchanged, nothing the player holds fell;
  the only gains at the change are +80 power and the clear bonus, both covered by M161's balance (12 point and 16 power items were on screen at the clear).
- **(e)** seed scan of 190700–190705 free; both model gates equal (M182's MOVE, M173's SAFE-215 per lineage); step 0 + 39 × 150,090 + 150,090 = 6,490,133 <= 6.5M.

**Step-0 budget deviation (written down before the preregistration; no counted game existed).** Attempt 1 of the MIX pipeline game played Stages 1–5 with MOVE
(76,984 decisions) and was refused at the Stage 6 switch: the pinned episode gate (`m93_shield_sweep.cmd_episode`) compares the child's model BOTH by sha and by
path against `committed_model_sha(cand)` / `model_path(cand)`, and this driver's `model_path` answered with the first stage's child for every stage. The fix is
the one-line `_STAGE` context set by `play_stage` in the stage's own child (no pinned file touched, no rule / bar / seed changed). The failed attempt stays
charged at its worst case (150,090, the budget rule for a failed child) and its output was moved unchanged to `checks/pipeline-failed-attempt1/` (T-20261128-470
/ T-538); attempt 2 ran under its own budget keys. Hence the step-0 limit is 600,000 instead of the brief's 400,000, and `main` is **39** games instead of 40 so
that the 6.5M hard stop still holds. Charged: identity 102,860 + probe 20,015 + failed attempt 150,090 + pipeline 106,784 + its replay 106,784 = 486,533.

## Result: pending
