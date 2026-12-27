# M179 — let training see the second half of the late stages (LONG, lane B, runs 1–2 of ≤ 5)

Brief `claude/taisei-rsi-worker-brief-20261221.md`, lane B task 4 (supervisor Cycle 139).

**H179.** The policy alone fails where training never goes. Every training episode is cut at 10,000 frames on every stage; SAFE-215 alone takes 98 % of its
Stage 6 Easy hits, 64 % of Stage 5 and 85 % of Stage 4 after that frame (M177's whole games; the supervisor's table). Raising only the training caps on
Stages 4–6 makes a policy LATE-251 that clears more, alone, than SAFE-215.

**Evidence against, known beforehand.** M143 tried longer caps: R(LONG / SHORT) 0.956, INDETERMINATE. Its rollouts executed the shield's moves, had no
safe-set loss and used the end-point contact test; M169's recipe differs in all three.

## Design

* **Training driver** `m179_late_caps.py`: a thin wrapper over lane A's pinned `m174_second_round.py` (5002a6a7…, never edited). Start SAFE-215 (pinned shas) +
  Adam, indices 216..251, window 208..215 of SAFE-215's chain (replayed at the old caps, with which those games were played), schedule, own moves, L_safe 1.0,
  skip layer, torch seeds and audit phases (219 / 223 / 224): all M174's.
* **The one change:** `m61.TRAIN_CAP` (the rollouts' `EnvConfig.max_frames`): **S4 10,000 → 20,000, S5 → 30,000, S6 → 40,000**; S2 and S3 stay 10,000.
* **Limit of the change (disclosed before training):** a phase is 25,088 decisions and starts with a fresh episode, as everywhere in this chain. No training
  episode can be longer than that, so the S5 and S6 caps mean "to the end of the phase". Stage 6 clears come at ≈ 29,500 frames, so the last ≈ 4,400 frames of a
  Stage 6 game are still never seen in training. Phase length is the recipe's; changing it would be a second change.
* **Not a change of the recipe:** new rollout seeds 189356–189955 (200 per lineage: 48500 from 189356, 48600 from 189556, 48700 from 189756; counter from 0), and a
  read-only record of what hit the player (`killers179/phase<j>.json`).
* **Paid control for later attribution:** M174's SAFE-251 (same start, recipe and phase count, old caps).
* **CP1 driver** `m179_cp1_eval.py` (over the pinned `m174_cp2_eval.py`), **CP2 driver** `m179_cp2_whole_game.py` (over the pinned `m177_alone_whole_game.py`), raw
  recounts `recount/cp1_raw_recount.py` and `recount/cp2_raw_recount.py`: all committed before any training number exists.
* **Seeds** (`checks/seed_scan.json`, 2026-12-21, 432,429 files + the ledger): 189356–189955, 187580–187599, 182632–182679 and 182680–182775 are free. Lane A's M180
  plays CP1's seeds later on purpose (shared REF).

## Checkpoints

* **Checkpoint 0 (integrity only):** all 108 phases as M174 (lineage reports, death-bomb / swept / own / safe / skip records), audit 3 of 3, DATASET_CARD. Reported,
  never a gate: share of decisions past frame 10,000 per stage, hits per 1,000 before / after it by 12 phases, killers.
* **CP1 (the test of H179; policy alone, no shield, no rule):** S4H 182632–647 (cap 20,000), S5N 182648–663 (30,000), S6E 182664–679 (40,000), 16 seeds × 3 lineages,
  arms LATE-251 and SAFE-215, 288 games. Value = cap if cleared else alive frames; D = LATE − SAFE-215 genuine clears; R = mean over the rows of the mean-value ratio.
  **SUPPORTED** iff D ≥ +14 of 144 AND R ≥ 1.04 AND no lineage below SAFE-215 − 3 clears AND every clear genuine AND the lowest-seed LATE clear of each row replays
  digest-equal. **FALSIFIED** iff D ≤ 0 or R ≤ 1.00. Else INDETERMINATE.
* If SUPPORTED: SAFE-251 on the same rows (report only: caps v more phases).
  Driver `m179_safe251_attrib.py` (wrapper over the CP1 driver; plays SAFE-251 only, 144 games, no verdict; its gate opens only on an unambiguous SUPPORTED
  "M179 CP1" event). Written after Amendment A, before any CP1 game.
* **CP2 (only after an unambiguous CP1 PASS):** LATE-251 alone, the whole Easy game on one credit, 48 games (182680–182775): **SHOWN** iff ≥ 5 of 48 genuine clears
  and the lowest-seed cleared game replays equal (M177: SAFE-215 0 of 48).
* **Budget:** soft 15M, hard 18M decisions in all; step 0 ≤ 0.6M; training 3 jobs, stop 1,104,000 each.

## Step 0 (local, lineage 48600, Intel Xeon @ 2.30GHz) — PASS, 275,968 decisions (`checks/train/checks.json`)

Library ce2151ff… (validate_rebuilt_sim PASS), torch 2.9.1, pinned math env, LANG=C.UTF-8. Standing smoke seeds 47900 ff., as in every step 0 of this chain (the
rollout block is not touched).

* **(a)** Window 208..215 of SAFE-215's chain: 8 × 25,088 states, 0 digest mismatches; start = SAFE-215 with its skip layer and Adam state. The wrapper at the old caps
  played M174's plumbing phase (index 216, S3 Hard): **equal to M174's committed phase on all 14 comparisons** (steps, labels, rows, every record, all update statistics).
* **(b)** New caps, one full phase each, all records hold on every row (own, safe, skip, death-bomb, swept with 0 independent mismatches; the shield's label rule):

| phase | cap in the env | longest episode | decisions past 10,000 | hits before / after 10,000 (per 1,000 alive) |
|---|---|---|---|---|
| S6 Easy | 40,000 | 23,765 | 13,765 of 25,088 | 2 / 5 (0.18 / 0.37) |
| S4 Hard | 20,000 | 14,993 | 5,088 of 25,088 | 8 / 3 (0.41 / 0.60) |

  Labels past 10,000: in range, equal to the steps log, and valid under the wall mask on every row.

## Checkpoint 0 (training, 36 phases × 3 lineages) — **NOT PASSED: one integrity condition fails on 1 of 108 phases → stopped, supervisor's ruling needed; no CP1 game played**

Training run 50730264542 (spec 584d7d78; 3 jobs, all rc 0, complete to index 251; 2.50 h / 2.44 h on EPYC 9V74, 3.21 h for 48700; 3,311,616 decisions). `train/train.json`,
`train/DATASET_CARD.json`, `train/audit/`. Models: 48500 `90c42d53…`, 48600 `badab42d…`, 48700 `00c0880d…`.

**What holds:** every other condition on all 108 phases (manifest, window, parent, rows, schedule, the new caps, lengths, seeds, new seeds, model sha, death-bomb 674 of 674
accepted, swept, own moves, safe set, skip layer, killer records); **audit 3 of 3** (48500 / 219, 48600 / 223, 48700 / 224: 0 digest mismatches, inputs equal).

**What fails:** the label condition (M143 Amendment A: skill labels = confirmed Bombs) on **48500, phase 244 (S6 Easy)**: 11 labels, 5 confirmed Bombs
(`train/label_case_48500_phase244.json`). After a life loss at decision 24,451 the M98 rule asked for a Bomb on 17 decisions in a row, 24,512–24,528. On the first 11 the player
was still respawning (Bomb masked), but the request is injected as a pressed button anyway. The simulator passes on a key press only when the button goes down
(`taisei_sim.c`, `buttons_seen`), and that one press was refused by the game (`respawntime`). On the six valid decisions 24,523–24,528 the button was still held, so the game
never saw a new press: six labels "Bomb" without a Bomb. All 108 phases: 1,164 labels, 1,158 confirmed. M174's 108 phases had no such case (385 alive, valid requests, 0 refused;
here 463 accepted, 6 refused).

**Size of the effect on training (corrected, Amendment A):** six labels in 48500's auxiliary buffer during phases 245–251. As first written ("six of 200,000 rows, skill head
only") this was too small: label-1 rows are oversampled (8 per minibatch) and the buffer held only 83–89 of them, so the six are **about 7 % of the positive skill samples of
phases 245–251**, and that loss also reaches the shared layers. Movement labels, moves and 48600 / 48700 are not touched. The preregistration says an integrity failure stops the task, and Amendment A says any other label case is still a failure, so I did not relax it. **No arm result
exists, so a ruling can still be made blind.**

**Known mechanism:** lane B already met the held Bomb key in evaluation games on 2026-12-16 (M150, preregistration T-20261128-488: 27 of 3,964 episodes). New here is that it
reached a training label, because the rule's request starts while the Bomb is masked and continues without a gap.

## Amendment A (T-20261128-603, supervisor ruling Cycle 141) — committed before any CP1 game

T-20261128-602 stays on record as not passed. The ruling accepts the case under a narrow **held-key rule** (`m179_held_key.py`). A label without a confirmed Bomb passes iff

1. alive before and after the step, Bomb mask-valid, label = the rule's request, stock unchanged;
2. it lies in an unbroken run of requests whose first decision was Bomb-masked, with no accepted Bomb in the run;
3. every other part of the amended label check holds;
4. at most 10 such labels and 2 such phases per lineage.

Anything else is still a failure. **Result on all 108 phases** (`train/train.json`, `amendment_a`): 48500 has 6 held-key labels in 1 phase (244, one run 24,512–24,528), 48600 and
48700 none; every other condition holds on 3 of 3 lineages → checkpoint 0 open. The strict check is kept next to it (`strict_pass` false, `labels_ok` false for 48500).

**Added CP1 condition (stricter):** SUPPORTED also needs **D > 0 over 48600 + 48700** (96 pairs, the lineages without such a label); if it fails while the other bars hold →
INDETERMINATE. Every CP1 number is reported with and without 48500. All other bars are unchanged.

**Seed scan before CP1 (disclosed change, before any CP1 game).** The first start of CP1's step 0 (17:14 SGT, 0 decisions) stopped at its seed scan: lane A's M180
preregistration (T-20261128-599), written after M179's scan, names 182632–182679 because M180 plays them later on purpose. No file holds such a seed (0 hits in 449,980 files;
M180 has played no CP1 game). `m179_cp1_eval.seed_scan` now leaves out that one plan event, by ID, and lists it; any file or other event naming a CP1 seed still blocks.

## CP1 step 0 (local, Intel) — PASS, 54,940 decisions (`cp1/checks/checks.json`)

* M169's committed SAFE-215 episode S3H 175374: 15,042 decisions equal on every row and field.
* LATE-251-48600 pipeline game S6E 187580 (not counted; lost after 19,949 decisions): 19,950 independent recomputations of the 18 inputs, 0 mismatches; replay digest-equal.
* Six model gates hold; seed scan free (with the one named exception below).

## CP1 (T-20261128-605) — **INDETERMINATE: D +11 of 144 (bar +14), R 1.0872 (bar 1.04)**. No SAFE-251 and no CP2 launched

288 fresh games, policy alone, 12 shards (runs 50773168781, 50773239054, 50773300849, 50773362697), all rc 0, no game cut, 5,179,360 decisions. `cp1/result.json`; recompute and the
separate raw recount (`recount/cp1_raw_recount.py`) give the same numbers.

| condition | value | met |
|---|---|---|
| D ≥ +14 of 144 | **+11** (74 v 63) | **no** |
| R ≥ 1.04 | 1.0872 | yes |
| no lineage below REF − 3 | +4 / +6 / +1 | yes |
| D > 0 over 48600 + 48700 (Amendment A) | +7 of 96 | yes |
| every clear genuine | 137 of 137 | yes |
| lowest-seed LATE clear per row replays equal | S4H, S5N equal; S6E has no clear | yes |

Not FALSIFIED (needs D ≤ 0 or R ≤ 1.00). **Without 48500:** D +7 of 96 (49 v 42), R 1.0712.

| row | clears LATE v SAFE-215 (of 48) | paired: only LATE / only SAFE-215 | mean value | hits per 1,000 before 10,000 | hits per 1,000 after 10,000 |
|---|---|---|---|---|---|
| S4H (20k) | 46 v 45 | 3 / 2 | 19,769 v 19,609 | 0.094 v 0.121 | 0.345 v 0.371 |
| S5N (30k) | **28 v 18** | 18 / 8 | 23,837 v 20,651 | 0.198 v 0.179 | 0.516 v 0.490 |
| S6E (40k) | 0 v 0 | 0 / 0 | 23,098 v 21,017 | **0.188 v 0.035** | **0.244 v 0.334** |

The same table without 48500: S4H 30 v 29, S5N 19 v 13, S6E 0 v 0 of 32; before 10,000: 0.088 v 0.119, 0.225 v 0.191, 0.206 v 0.038; after: 0.405 v 0.369, 0.493 v 0.449, 0.238 v 0.322.

**What the report says (descriptive, looked at after the verdict; no claim):**

* **The policy is not hit less.** Hits per 1,000 alive decisions, all rows: 0.2409 v 0.2305 (ratio 1.045, 95 % 0.965–1.132 over seeds). H179's mechanism (fewer hits after frame 10,000)
  shows only on S6E, a little on S4H, and not on S5N, where the clears come from.
* **It survives more of its hits.** LATE-251 answered every hit on which a Bomb was allowed with the learned death-bomb (293 of 293) against 216 of 235, and more of its hits came
  with a Bomb allowed. Lives lost per 1,000 alive decisions: 0.129 v 0.144.
* **Forgetting on Stage 6:** 90 v 17 hits before frame 10,000 (lasers 60 v 10), in the part SAFE-215 had almost solved.
* **The rows leave little room:** S4H is at its ceiling (45 of 48 for SAFE-215) and S6E at its floor (0 of 96 for both), so nearly all of the +14 had to come from S5N. M180's CP1 uses
  the same rows and the same SAFE-215 games. (M177 had already shown SAFE-215 clearing 0 of the 44 Stage 6 entries of its whole games.)
* Paired over all rows 21 v 10 (two-sided sign test p 0.07, S5N alone 18 v 8, p 0.08).
* Attribution (longer caps v 36 more phases) stays open: SAFE-251 is played only after SUPPORTED.

**Two bookkeeping defects in the collection, fixed after the games and before any outcome was read** (both stopped with an error, neither touches a game or a criterion): (1) the
pinned loader's default argument was still M174's rows; (2) the shared collector takes only folders named `cp2-*`, while this job's are named `cp1-s*`. `m179_cp1_eval.load` and
`.collect_outputs` handle both; new tests run the whole path from records to verdict. M179 so far: **8,929,361 decisions** (soft 15M, hard 18M).

### Rollout report (never a gate)

Hits per 1,000 alive decisions (hits), all 108 phases; M174 = the same split of its committed rollouts at the old caps, other seeds (`train/m174_early_by_stage.json`):

| Stage | share past 10,000 | before 10,000 | M174 before 10,000 | after 10,000 | after, by 12 phases | killers after 10,000 |
|---|---|---|---|---|---|---|
| 4 | 19.6 % | 0.435 (234) | 0.404 (271) | 0.801 (104) | 0.709 / 0.924 / 0.775 | end-point 69, body 31, laser 4 |
| 5 | 23.4 % | 0.359 (123) | 0.335 (150) | 0.569 (59) | 0.574 / 0.595 / 0.533 | laser 38, end-point 19, swept 2 |
| 6 | 48.9 % | 0.196 (45) | 0.160 (72) | 0.422 (92) | 0.426 / 0.437 / 0.403 | laser 44, end-point 36, body 6, swept 6 |

* **The late hit rate does not fall over the 36 phases** (all stages: 0.540 / 0.613 / 0.542). Rollouts sample their moves, CP1 plays the best move, so this does not decide H179.
* M174's hit rule on these rollouts (report only): 240–251 0.4018 v SAFE-215's 0.3822; these rollouts contain the harder late frames.
