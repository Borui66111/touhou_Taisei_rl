# M163 — Train the death-bomb and the swept inputs into one policy (lane A, LONG)

Brief `claude/taisei-rsi-worker-brief-20261217-c.md`, lane A 1 (supervisor Cycle 116). LONG, run 1 of ≤ 3. Training driver `research/rsi/m163_teach_both.py`, evaluation driver
`research/rsi/m163_both_eval.py`, tests `test_m163_teach_both.py` (16). Both are thin wrappers: the recipe, the two changes and the evaluation child are imported from pinned files
(`m149_long_scale.py` dd48799c, `m153_teach_deathbomb.py` 038a9431, `m157_swept_inputs.py` 74ac9b78, `m153_learned_eval.py` 1ac35853); none is edited or copied.

**Why.** M153's policy DBT-179 is by far the best agent without a shield, but it is not hit less often (884 v 607 hits, in longer episodes), and 387 of its 884 hits come when no Bomb
can be used. Its inputs still use the old contact test, which misses swept contacts (M155, M157). Both fixes exist as wrappers; nobody has trained with both.

**H163.** 36 more phases from DBT-179 with the death-bomb rule in the rollouts AND the swept contact test in the 18 time-to-impact inputs give a policy that clears more **alone** than DBT-179.

## Design

| Arm | Model | Inputs (training and test) |
|---|---|---|
| **REF = DBT-179** | M153's committed index-179 models (1ae2a793… / 9c9a6a86… / e66eaff2… for 48500 / 48600 / 48700) | old |
| **ARM = DBS-215** | DBT-179 (model + Adam) → indices 180–215, three lineages: M149 **segment 2** (schedule, caps, torch seeds, rollout block 176000–178399 on purpose), with M153's `install_db_rollout` and M157's `install_swept` both on | swept |

- **This compares two agents, not one factor:** 36 more phases and the new inputs come together. M149 found that 36 more phases alone bring nothing for SCALE; M157 measures the inputs alone.
- **Aux windows** = M153's own indices 172–179, by digest-checked replay under the swept wrapper: the stored inputs are swept; the labels of these eight phases are the old shield's.
- **Rollout seeds:** the parent chain's episode counter continues (108 in all three lineages), as in M149's segment 2, so no seed is used twice inside a chain. The counter is DBT-179's own, so the
  episode seeds are not the ones M149's segment 2 happened to use (it started at 130 / 136 / 133). Same block, same rule.
- **Order in a phase process:** swept feature block → death-bomb guard → M106's rollout patch. The shield and the M98 Bomb rule read the policy's input vector, hence the swept values. The death-bomb rule
  reads only: alive, death timer, skill mask, pending.

**Integrity (any failure → stop, wake the supervisor).** All conditions of M153 and M157 on every phase: manifest, window, parent, schedule, caps, lengths, seeds, model sha; labels = Bombs the game
accepted; every death-bomb request accepted, its stored log-probability = the executed skill's; stored inputs = the swept frames on every row, read by the shield; the M98 rule's requests act on the swept
frame; no rollout seed of 144–179 again. One phase per lineage, fixed here (48500: 183 = S3L, 48600: 187 = S5N, 48700: 188 = S4L), is re-simulated open loop: digest-equal, stored inputs = replayed inputs =
an independent recomputation. There is no matched control chain, so there is no prefix comparison.

**Evaluation child** = M153's learned-only child: policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule. Read-only layer: the killer of every hit (pinned
`m155_contact_check.py`). An episode is refused unless the swept inputs answered every decision of the ARM and none of REF's.

| | Rows and seeds (3 lineages) | Arms played |
|---|---|---|
| **CP1** | S2H 187120–187135, S3N 187320–187335, S3H 187420–187435 (cap 20,000; 144 pairs) | ARM only; REF = M153 CP2's committed DBT-179 episodes (43 / 35 / 7 of 48) |
| **CP2 = final** | S3N 175340–175355, S3H 175360–175375, S4N 175380–175395, S4H 175400–175415 (20,000), S5E 175420–175435 (30,000) (240 pairs) | both, new seeds |

## Criteria (brief, verbatim in substance; fixed before any counted phase)

Value = cap if cleared else alive frames. D = ARM − REF genuine clears. R = mean over the rows of the mean-value ratio.

- **CP1 PASS → self-continue:** D ≥ **+12** of 144 AND R ≥ **1.04** AND every clear genuine. **FALSIFIED (final):** D ≤ 0 or R < 1.00. Else stop, wake the supervisor.
- **CP2: SUPPORTED** iff D ≥ **+20** of 240 AND R ≥ **1.05** AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ +4 or R < 1.01. Else
  INDETERMINATE. Separate claim, REF or ARM alone: first learned-only clears on S4N / S4H / S5E at ≥ 3 of 48.

**Mechanism (report):** hits per 1,000 alive decisions by killer (swept only, end point, laser, body; REF's CP1 episodes carry no killer record, so there in total only), recall, Bombs while alive, real life
losses with and without stock.

**Limits (disclosed in advance).** CP1's REF outcomes are known. The schedule holds no Stage 1, no S3E / S3N, no S4N. Lineages share evaluation seeds. A 1-frame reaction is not human-like. S2H has little
headroom (REF 43 of 48). The parent learned with the old inputs, and the aux window starts with the old shield's labels. Training is bit-reproducible only on the same CPU vendor.

**Budget:** ≤ 12.5M decisions (step 0 ≤ 0.5 + training 3.3 + CP1 ≈ 2.0 + CP2 ≈ 6.5), hard 14.5M; a shard's stop = min(its own worst case, its equal share of what is left). CP1 = 6 shards, CP2 = 12; ≤ 3 jobs per
spec, jobs ≤ 330 min. A runner job that fails before any counted phase or episode may be relaunched unchanged, disclosed. Crashed episodes follow T-20261128-470.

**Fallback:** FALSIFIED → with lives no longer the limit, the inputs are not either; the next lever is the share of training phases per stage, not more of them.

## Step 0 — PASS (536,692 decisions; local Intel 2-core session, pinned math env; library 9f333b7f…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

**Over the brief's 500,000 by 36,692, written reason:** two plumbing phases met no hit, so the condition "at least one accepted death-bomb" needed a third one (below). The task's budget and criteria are unchanged.

- **(a) Each wrapper alone, in this task's phase child = the committed phase 144 of its own task** (lineage 48600; both committed phases were made on Intel, replayed here on Intel). `identity_db`
  (death-bomb rule, old inputs) == M153; `identity_swept` (swept inputs, no rule) == M157: steps, labels, skill rows, Bomb record, skill summary, the wrapper's own record and all 49 updates' statistics are
  identical in both. The other wrapper left no trace in either. "Both off = one M153 phase", as the brief first words it, is not possible, because every M153 phase had the rule on; this is its alternative.
- **(d) Window replays digest-equal:** 136–143 (M157's pinned child, for (a)) and 172–179 of M153's chain (this task's child).
- **(b) Both wrappers on**, index 180 from DBT-179 (48600), standing smoke seeds, never counted:

  | Phase | Stage | Decisions | Hits | Death-bombs accepted | Stored inputs = independent recomputation | Shield rows on swept values | M98 requests (all on the swept frame) |
  |---|---|---|---|---|---|---|---|
  | 1 | S3 Hard | 8,192 | 0 | 0 | all rows | 8,192 of 8,192 | 2 |
  | 2 | S3 Hard | 25,088 | 0 | 0 | all rows | 25,088 of 25,088 | 8 |
  | 3 | **S2 Hard** | 4,096 | 1 | **1 of 1** | all rows | 4,096 of 4,096 | 0 |

  Phase 2 repeats phase 1's start. With the swept shield this policy survived Stage 3 Hard to the 10,000-frame cap twice, so there was nothing to death-bomb. I then took the stage where M157's committed rollouts of this
  lineage show early hits with Bombs in stock. The condition itself was not changed. Labels = the Bombs the game accepted in all three. The death-bomb's stored log-probability is −0.014908, the recomputed one −0.014908
  (difference 1e-7), for skill 1.
- **(c) What reads the swept inputs:** the shield and the M98 rule do. In the three phases 39, 144 and 13 shield rows, and one M98 request in each of the first two, carry a value the old test would not have given.
  The death-bomb rule reads no time-to-impact value.
- **Evaluation child:** REF's path reproduces M153's committed CP2 episode S3H 48600 / 187420 (9,142 decisions): same report, digest, hits, Bombs and every action. DBT-179 with swept inputs played one
  pipeline each on S4H 178896 (9,994 decisions) and S5E 178897 (14,298; cap 30,000): inputs = the independent recomputation on every decision; the S5E replay is digest-equal.
  - **The first verdict of this check was a fail, and I corrected the check, not the code:** it compared the logged P(Bomb) exactly, but the committed episode ran on an AMD runner and this machine is Intel. The only
    difference is 1e-6 in that column on 7 of 9,142 rows. The check now still demands exact rows on the same vendor, and on another vendor allows only this column to differ by ≤ 2e-6. Both verdicts are in `checks/eval/checks.json`.
- **A record error of mine, corrected:** in the first two runs `driver_sha256` held M149's hash, so the driver versions of plumbing phases 1 and 2 are not recorded (`driver_sha256_note` in `checks/train/checks.json`).
- **Seen before training, disclosed:** (1) in the replayed window (M153's own rollouts, old shield) 35 of 53 hits are swept only, 10 body, 6 laser, 2 end point; one decision ahead the old test sees 3 of the 37 projectile
  hits, the swept test 37, but five decisions ahead 0 and 1. (2) Without a shield the picture is different: all 9 hits of the two swept pipelines are end-point (6) or laser (3) hits, kinds the old inputs could show too, as in M157's step 0.
  (3) With the swept shield the rollouts hold few hits (none in 25,088 decisions on S3H), so the ARM will see **fewer death-bomb examples** than DBT-179 did. Whether it keeps the skill is an open risk; recall is reported first.

## Preregistration

Ledger event **M163 preregistration** (ID in `research/rsi/trajectory/events.jsonl`), pushed before any counted phase or episode. M157's CP1 outcome is not in the ledger at this point and was not read.


## Training report (run 2 of ≤ 3) — integrity PASS, read before any evaluation episode

Run 49930529388, 3 jobs, 3,311,616 decisions, 135–160 min each (48500 on Intel, 48600 and 48700 on AMD). 108 of 108 phases meet every condition of M153 and M157. Audit: 3 of 3 phases re-simulated here, digest-equal, stored inputs =
replayed inputs = independent recomputation (75,264 decisions). Models (index 215): 652c07d3… (48500), a0e1c615… (48600), cc6a9aa0… (48700). `train/train.json`, `train/DATASET_CARD.json`.

| 36 phases per lineage (48500 / 48600 / 48700) | M153 (DBT-179, old shield) | **M163 (DBS-215, swept)** |
|---|---|---|
| Hits in the rollouts (shield on) | 248 / 242 / 228 | **87 / 98 / 104** |
| Death-bombs requested = accepted | 176 / 167 / 164 | **59 / 61 / 66** |
| All Bomb labels | 274 / 287 / 274 | 241 / 233 / 242 |
| Phases without any death-bomb state | 1 / 0 / 0 | 8 / 8 / 9 |
| P(Bomb) of the skill head at death-bomb states, first → last phase that has any | 0.00 → 1.00 | 0.99 / 1.00 / 0.93 → 1.00 |
| Shield overrides per 1,000 alive decisions, first → last 12 phases | 69 / 69 / 64 → 64 / 64 / 63 | 75 / 73 / 72 → 70 / 69 / 73 |

- As feared in step 0, the policy saw only about a third of the death-bomb examples (186 v 507). The skill is still there at the end on the states the rollouts reach; recall of the policy alone is CP1's first number.
- The hits fall because of the shield's contact test, not because of learning: the number of shield overrides does not fall.
- `m111_label_check_ok` is false in all three lineages, as it was in M153. It is the first form of the check, replaced by M143's Amendment A (`labels_ok`, true here).
- Entropy and value loss stay at M153's level.

## CP1 — PASS, but not unambiguous → CP2 is NOT launched, the supervisor decides

Runs 49976195017 / 49976205553, 144 ARM episodes, 2,026,417 decisions, no crash, none cut by a stop; all clears genuine. `recompute` reproduces `cp1.json`; a separate recount from the raw runner files, without the project's modules, agrees
(`recount/`; the same script gives M153's known 176 v 88, R 1.558).

**Recall first:** death-bomb recall alone **0.860** (240 of 279) v DBT-179's 0.962 (356 of 370). The skill was kept, but it is weaker, as feared from the third of the examples.

| Genuine clears of 48 | REF DBT-179 | **ARM DBS-215** | D | value ratio | ARM only v REF only | hits | lives lost |
|---|---|---|---|---|---|---|---|
| S2H | 43 | **48** | +5 | 1.0487 | 5 v 0 | 219 → 140 | 79 → 56 |
| S3N | 35 | **39** | +4 | 1.0224 | 12 v 8 | 203 → 148 | 100 → 89 |
| S3H | 7 | **13** | +6 | 1.0663 | 12 v 6 | 250 → 230 | 137 → 130 |
| **Total of 144** | **85** | **100** | **+15** (bar +12) | **R 1.0458** (bar 1.04) | 29 v 14 | 672 → 518 | 316 → 275 |

Hits per 1,000 alive decisions 0.341 → 0.258. Clears by lineage (48500 / 48600 / 48700) 28 / 26 / 31 → 40 / 31 / **29**: one lineage does not gain, and on S3H it falls from 4 to 1. The ARM's hits: 389 end point, 49 body, 43 swept only, 37 laser.

**Why CP2 waits.** Both bars are met, so this is a PASS by the preregistration. Going on without the supervisor needs an *unambiguous* pass (governance G7 2a: stop on a borderline result). The only numeric definition I found (briefs 12-09-e to 12-10-f) is more than
2 % above every ratio bar and at least one count above every count bar; D is 3 above its bar, R only 0.56 %. M87 (0.25 %) and M92 (0.98 %) were stopped for the same reason. **The other side:** this task's own text says "CP1 PASS → self-continue" without a margin, and the
driver's field `self_continue` is true; M132 went on with 1.8 % on one stage, but its preregistration had defined "unambiguous" by the bar itself. I took the stricter reading, because waiting costs some hours and no evidence. The event therefore says
`cp1_unambiguous: false`; the CP2 gate opens with an event that starts with "M163 Amendment A" and cites the CP1 event. No criterion is changed.

(Ledger: T-20261128-547 is a second copy of T-20261128-546 that I appended by mistake in this step; T-20261128-548 says so, T-20261128-549 is the CP1 event.)

## CP2 (final; lane B, opened by the supervisor with Amendment A, T-20261128-552) — H163 SUPPORTED: 99 v 69 of 240, D +30, R 1.0504 (bar 1.05, met by 0.0004)

Runs 50096781062, 50096802983, 50096820095, 50096837077; 12 shards rc 0, 480 episodes, 6,789,993 decisions, 0 cut. `cp2.json` (recompute equal); the raw recount agrees (`recount/raw_recount_cp2.txt`; the script's fixed path was pointed at this
session's checkout, nothing else). Every clear genuine, the lowest-seed clear of all five rows replays digest-equal. Seeds never played before. Criteria unchanged; the CP1 miss of the older 2 % margin is settled by the amendment.

**Recall first:** death-bomb recall alone **0.828** (462 of 558) v DBT-179's 0.925 (658 of 711). The skill is weaker, as at CP1.

| Genuine clears of 48 | REF DBT-179 | **ARM DBS-215** | D | Value ratio | ARM only v REF only | Hits | Lives lost |
|---|---|---|---|---|---|---|---|
| S3N | 31 | **39** | +8 | 1.0504 | 15 v 7 | 205 → 143 | 105 → 89 |
| S3H | 4 | **14** | +10 | 1.0992 | 14 v 4 | 252 → 207 | 140 → 130 |
| S4N | 22 | **26** | +4 | 1.0307 | 15 v 11 | 278 → 214 | 119 → 110 |
| S4H | 1 | **7** | +6 | 1.0403 | 7 v 1 | 281 → 232 | 144 → 137 |
| S5E (30k) | 11 | **13** | +2 | 1.0314 | 12 v 10 | 293 → 269 | 141 → 136 |
| **Total of 240** | **69** | **99** | **+30** (bar +20) | **R 1.0504** (bar 1.05) | 63 v 33 | 1,309 → 1,065 | 649 → 602 |

- **Separate claim, first learned-only clears at ≥ 3 of 48:** S4N 26 (DBT-179 22), S4H 7 (DBT-179 1), S5E 13 (DBT-179 11) → holds for DBS-215 on all three rows, and for DBT-179 on S4N and S5E.
- **Read it with care.** (1) R passes by 0.04 %; resampling the seeds gives R 1.006–1.101 and D +13 to +47 (report only, `m165_own_moves_20261217/recount/seed_bootstrap_cp2.txt`). (2) **One lineage does not gain:** 48500 24 → 48, 48600 17 → 29, 48700
  28 → 22, as at CP1. All seven S4H clears come from 48500. (3) Two agents, not one factor: 36 more phases and the swept inputs.
- **Mechanism:** hits per 1,000 alive 0.392 → 0.317 (end point 973 → 814, swept only 139 → 29, laser 177 → 200, body 20 → 22). The gain comes from fewer hits, against a weaker death-bomb.
- **It is not the best policy alone:** on the same games OWN-215 (M165) clears 134. Both tasks try to beat the same DBT-179 games.
- **Budget:** 12,818,866 decisions in all (before 5,949,989, CP2 6,789,993, replays 78,884): 0.32M over the soft 12.5M, below the hard 14.5M.
