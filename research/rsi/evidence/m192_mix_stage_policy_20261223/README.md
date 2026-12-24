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

## Result (all 48 games in; collected 2026-12-24 07:45 SGT)

**The preregistered numbers (T-20261128-645), as `result.json` computes them.** 48 paired Lunatic whole games on one credit, MIX (MOVE's child on
Stages 1-5, SAFE-215's on Stage 6) against M178's committed SAFE-215 games on the same 48 starts:

| | MIX | SAFE-215 (M178, comparator) | bar |
|---|---|---|---|
| lives lost (the game's own death counter) | **339** | 375 | L = 339/375 = **0.904** <= 0.95 |
| paired bootstrap 95 % of L (M176's pinned bootstrap) | **[0.8436, 0.9683]** | — | upper < 1.00 |
| genuine one-credit clears | **48 of 48** | 46 of 48 | D = **+2** >= 0 |
| per lineage (48500 / 48600 / 48700) | 16 / 16 / 16 | 16 / 16 / 14 | no lineage loses > 2 |
| lowest-seed MIX clear (48500 / 173192) | replay digest-equal, the game's own `--verify-replay` passes | — | required |

`chain_or_account_failures` empty, every cleared stage genuine, every counted game played by the child the switch names with that child's committed
model sha and side records (288 of 288 stage models right). `recompute` reproduces `result.json`; the independent stdlib recount
(`recount/raw_recount.py`, no project import) reproduces every number above: L 113/125, bootstrap [0.84359, 0.9683], D +2, the three lineage pairs and
the 288 stage models.

**Verdict: SUPPORTED** — every bar in T-20261128-645 is met. Written as ledger event **T-20261128-650** after the supervisor's ruling below (2026-12-24
08:45 SGT, Cycle 163); the preregistration T-20261128-645 and the measurement event T-20261128-649, which held the verdict open, were **not edited**.

**The hand-over condition is a DEFECTIVE CHECK, not a failing condition (supervisor ruling).** T-645's expectation text says every counted game is
additionally checked per stage "and the hand-over into Stage 6 carries deaths and Bombs used exactly with nothing the player holds falling". Two artefacts
committed *before* any counted game encode that sentence differently: the **driver** computes the hand-over as a step-0 / report item (its docstring:
"Step 0 (d) / report"), so `final_rule` does not read it and `result.json` reads **SUPPORTED**; the **independent recount** makes
`hand['clean'] == hand['reached']` one of its conditions and reads **INDETERMINATE**. Neither was edited after the games were seen, so neither reading is
post-hoc, and the supervisor ruled which governs, for these reasons:

1. The clause sits in T-645's *additional per-stage check* sentence, not in its "SUPPORTED iff" clause.
2. As written, its "nothing the player holds falling" half **does not discriminate composition from no composition**. Applied to the **switch-free SAFE-215
   comparator**, in which the same child plays Stage 5 and Stage 6, it flags **19 of that arm's own 48 games** (`stored_power` 18, −137…−100;
   `bomb_fragments` 1) against MIX's **22 of 48** (`stored_power` 16, −150…−95; `bomb_fragments` 8): MIX has *fewer* stored-power falls than the arm with no
   switch at all. Recounted here with stdlib only (`python3 -I`, no project import) straight from M178's committed comparator games: 19 of 48, 18 / 1, the
   same spans — and the same rule flags 18 of 48 on M178's committed **Hard** comparator games, which M192b will use
   (`recount/handover_defect.py`, output `checks/handover_defect.json`; committed with this result).
3. Every `bomb_fragments` "fall" is a **gain the check misreads as a loss**: all 8 MIX falls and the comparator's 1 are exactly **−400 fragments with the
   Bomb count +1** — 400 fragments converting into one Bomb (`every_bomb_fragment_fall_is_one_bomb_gained` true in `checks/handover_defect.json`).
4. The half of the clause that *is* about composition integrity passes everywhere: deaths and Bombs used carried **exactly in all 48 MIX games and all 48
   comparator games** (`not_exact` empty in every game of both arms), lives never fell, M161's balance reported no failure at any stage change
   (`balance_failures` empty in all 22 flagged games), step 0 (d) showed a clean hand-over on the pipeline game, and step 0 (a) reproduced M178's whole game
   on all 182 comparisons with the switch forced to SAFE.

So the defect is in the check, not in the games. FALSIFIED was excluded under both readings (L 0.904 < 1.00, D +2 > −3).

**Standing rule this produced, for every future preregistration (supervisor, Cycle 163):** state explicitly which checks **GATE** the verdict and which only
**REPORT**, and have the independent recount assert the driver's own gating set, so a disagreement surfaces in step 0 and never at collect. It is applied in
M192b's preregistration.

**M192 is SUPPORTED-unverified** until the supervisor's audit 42 reports: nothing here is a verified best.

**Report (decides nothing).**

- **Lives lost by stage, MIX v SAFE:** S1 1 v 12, S2 4 v 13, S3 53 v 55, S4 19 v 26, S5 108 v 110, S6 **154 v 159**. Stages 1-5 are MOVE's M190 numbers
  (1 / 4 / 53 / 19 / 108) exactly; Stage 6 is 5 lives better than SAFE's own. M190's additive prediction was 344 lives, the composition lost **339**.
- **Against M190's committed MOVE-WG arm** (same SAFE column, checked): lives 339 v 362, clears 48 v 46, ratio MIX / MOVE-WG 0.936.
- **Games lost by stage:** MIX 0 at every stage (48 of 48 cleared); SAFE lost 2 games at Stage 6.
- **Without 48700:** L 0.948 (32 pairs), clears 32 v 32 (D 0) -- the clear gain is 48700's, the lives gain is on all three lineages
  (per-lineage L 0.976 / 0.919 / 0.816).
- **Carried into Stage 6 over the 48 games:** 202 lives, 57 Bombs, 23,670 stored power. **Clears with <= 1 life in reserve:** 8 of 48
  (reserve histogram 0:3, 1:5, 2:17, 3:7, 4:5, 5:9, 6:2). **Frames per lost life:** 14,795.6.
- **Bombs:** MIX 1,270 used (learned / rule by stage in `bombs_by_source`); SAFE 1,342.

**Decisions.** step 0 486,533 + the 48 games 5,015,718 + the replay 105,078 = **5,607,329** (soft 5.5M, hard 6,490,133; the soft limit is passed by
107,329 and the hard stop holds). 39 main shards + 9 rest shards, nothing cut, no failed episode. Libraries rebuilt from the same pinned sources in the
collecting session: normal `7b84b269...`, whole-game `bb1b7fbd...` (`validate_rebuilt_sim` 5/5 PASS), torch 2.9.1.
