# M165 — Let the policy make its own mistakes: own moves executed, the shield only labels (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261217-e.md`, lane B 1 (supervisor Cycle 118). LONG, run 1 of ≤ 3. Training driver `research/rsi/m165_own_moves.py`, evaluation driver
`research/rsi/m165_own_eval.py`, tests `test_m165_own_moves.py` (18). Both are thin wrappers over M163's pinned drivers (`m163_teach_both.py` 628dbdee, `m163_both_eval.py` 7f373173); nothing is edited or copied.

**Why.** When the policy plays alone it mostly ignores an escape it can see: 739 of DBT-179's 884 hits in M153 CP2 (84 %) had an S30F `override` alarm in the last 30 decisions (supervisor's count; a test here
reproduces it exactly). Since M87 the shield has *executed* its own move in every training rollout, so the policy never meets the consequence of its own ignored alarm. An alarm alone is weak evidence (about 4 % of the
onsets are followed by a hit within 30 decisions), so the aim is fewer hits, not fewer alarms.

**H165.** If the rollouts execute the policy's own move, and the shield only labels, the policy learns to dodge by itself: it is hit less and clears more **alone** than the same training with the shield's moves executed.

## Design (one factor)

| Arm | Executed and stored movement in the rollouts | Aux label on overridden decisions |
|---|---|---|
| **REF = DBS-215** (M163's ARM, run 49930529388; its matched control whatever M163's own verdict is) | the shield's move wherever it overrides | the shield's move |
| **ARM = OWN-215** | always the **sampled** move | the shield's move (unchanged) |

- **Everything else is M163's recipe byte for byte:** parent DBT-179 + Adam, indices 180–215, schedule, caps, torch seeds, rollout seeds 176000–178399 (on purpose), aux windows 172–179, death-bomb rule in the rollouts,
  swept inputs, wall mask, all loss weights.
- **The switch is one line** on top of M106's sampler: that code draws the move, asks the shield, records both and returns the shield's move; the subclass returns the drawn one. The shield is still computed at every
  decision. The move is always drawn first, so both arms see the same random stream until the first override.
- **Disclosed:** the M98 rule Bomb still fires on the predicted hit of the shield's **best** move (same trigger), which is no longer the move played.
- M106's row check compares the executed move with the shield's; here it is asked about the drawn move instead, and the shield's move is checked as the label.

**Integrity (any failure → stop, wake the supervisor).** M163's conditions on every phase, plus per phase (`own/phase<j>.json`): executed = stored = drawn move on every row; label = the shield's move on every overridden row and
the recipe's own label elsewhere; stored joint log-probability = a recomputation under the rollout policy on every row (tolerance 1e-4, M153's); phase 180 equal to M163's up to the first override (same CPU vendor only,
else reported). Open-loop audit of one phase per lineage as in M163 (183 / 187 / 188).

**Evaluation child** = M163's, unchanged (policy argmax, wall mask, no shield, no rule, swept inputs, killer record).

| | Rows and seeds (3 lineages; learned-only) | Arms played |
|---|---|---|
| **CP1** | M163's CP1: S2H 187120–187135, S3N 187320–187335, S3H 187420–187435 (cap 20,000; 144 pairs) | ARM; REF = M163 CP1's DBS-215 episodes |
| **CP2 = final** | M163's CP2: S3N 175340–175355, S3H 175360–175375, S4N 175380–175395, S4H 175400–175415 (20,000), S5E 175420–175435 (30,000) (240 pairs) | ARM; REF = M163 CP2's DBS-215 episodes |

If M163 stops before one of its checkpoints, DBS-215 (and DBT-179 on CP2) are played here, opened by a ledger event "M165 REF played here CP1 / CP2". If M163's training fails its integrity check: stop, there is no control.

## Criteria (brief, verbatim in substance; fixed before any counted phase)

Value = cap if cleared else alive frames. D = ARM − REF genuine clears. R = mean over the rows of the mean-value ratio.

- **CP1 PASS → self-continue:** D ≥ **+10** of 144 AND R ≥ **1.04** AND every clear genuine. **FALSIFIED (final):** D ≤ 0 or R < 1.00. Else stop, wake the supervisor.
- **CP2: SUPPORTED** iff D ≥ **+16** of 240 AND R ≥ **1.04** AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ +2 or R < 1.00. Else INDETERMINATE.
- **Separate claim "best learned-only policy":** ARM v DBT-179 on the CP2 pairs, D ≥ +20 of 240 AND R ≥ 1.05 (every clear genuine).

**Mechanism (report):** hits per 1,000 alive decisions by killer; share of hits with an `override` alarm in the last 30 decisions (rows k − 29 … k; also at k itself, and none at all); overrides per 1,000; recall of the
death-bomb; Bombs while alive; in training: overrides, hits and the share of decisions past frames 3,000 / 6,000 of an episode, v DBS-215.

**Limits (disclosed in advance).** Designed after reading M153 CP2 and M157 CP1, on the same S2H / S3N / S3H seeds as CP1 (CP2 is clean). Without the shield's help episodes may end earlier, so the ARM may see fewer late-stage
states (a risk for S4 / S5). The change also brings more hits, hence more death-bomb examples and more respawn states, into the rollouts: the arms differ in one switch, not in one kind of experience. Three lineages share seeds.
Nothing here speaks about the full stack. Training is bit-reproducible only on the same CPU vendor. A 1-frame reaction is not human-like.

**Budget:** ≤ 13M decisions (step 0 ≤ 0.5 + training 3.3 + CP1 ≤ 2.9 + CP2 ≤ 5.3), hard 15M; CP1 and CP2 = 6 shards each, ≤ 3 jobs per spec, jobs ≤ 330 min; a shard's stop = min(its own worst case, its equal share of what is
left). A runner job that fails before any counted phase or episode may be relaunched unchanged, disclosed. Crashed episodes follow T-20261128-470.

**Fallback (brief):** FALSIFIED with fewer late states → half of the phases shielded, half not. FALSIFIED without that → the labels are too few to be learned; next lever = their weight in the aux batch.

## Step 0 — PASS (319,238 decisions: training part 280,064, evaluation part 39,174; local Intel 2-core session, pinned math env; library 156e766c…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- **Window 172–179** replayed digest-equal; inputs, masks and labels have the same sha256 as in M163's step 0.
- **(a) Switch at "execute" = M163's committed plumbing phase 3** (S2 Hard, 4,096 decisions, 48600, Intel on Intel): steps, labels, skill rows, Bomb, death-bomb, skill, swept and difficulty records and the statistics of
  all 8 updates are identical.
- **(b) Switch at "label only"** (index 180 from DBT-179, 48600, standing smoke seeds, never counted): all conditions of M163's plumbing phases hold, and on all 50,176 rows executed = stored = drawn move, label = the
  shield's move on every overridden row (1,195 and 1,502) and the recipe's own label elsewhere. Largest difference of a stored joint log-probability from its recomputation: 1.5e-5 (tolerance 1e-4). All 27 death-bomb
  requests were accepted. M98's requests (5 and 2) act on the swept frame. Equal to the "execute" run up to the first override (decision 524 on S3H, which lies after the first PPO update, and 160 on S5N), where the state, the
  drawn move, the shield's row and the label are the same and only the executed move differs.
- **(c) Report, no gate:**

  | 25,088 decisions each | Overrides per 1,000 alive | Hits | Death-bombs | Decisions past frame 3,000 / 6,000 | Episode lengths |
  |---|---|---|---|---|---|
  | S3 Hard, own moves | 48.7 | **22** | 14 | 64 % / 28 % | 8,991 / 9,347 / 6,750 (cut) |
  | S3 Hard, shield's moves (M163's plumbing phase 2) | 76.3 | **0** | 0 | 64 % / 32 % | 10,000 / 10,000 / 5,088 (cut) |
  | S5 Normal, own moves | 60.4 | **18** | 13 | 64 % / 32 % | 10,000 / 10,000 / 5,088 (cut) |
  | S5 Normal, shield's moves | 70.9 | **2** | 1 | 64 % / 32 % | 10,000 / 10,000 / 5,088 (cut) |

  The policy now meets its own mistakes, with many more death-bomb examples. Hardly any late states are lost here, because lives and death-bombs carry the player on; one lineage, one start index, two stages.
- **(d) Evaluation child:** through this driver it reproduces M163's committed swept pipeline (S4H 178896, 9,994 decisions) on report, every row and the whole record. One pipeline on S5E 187530 (cap 30,000, 14,590 decisions, not
  cleared): inputs = the independent recomputation on every decision, replay digest-equal. Seed scan 187530–187539: free.

## Preregistration

Ledger event **M165 preregistration** (ID in `research/rsi/trajectory/events.jsonl`), pushed before any counted phase. No M163 evaluation episode existed in the repository at that point (its training was still queued), and none
was read.

## Training report (run 2 of ≤ 3) — integrity PASS, read before any M165 or M163 evaluation episode

Run 49941425338, 3 jobs rc 0, 3,311,616 decisions, 134 / 199 / 157 min (48500 and 48600 on AMD, 48700 on Intel). `train/train.json`, `train/DATASET_CARD.json`, `train/audit/`.

- **Integrity, 108 of 108 phases:** M163's conditions; executed = stored = drawn move on every row; label = the shield's move on every overridden row and the recipe's elsewhere; stored log-probabilities = recomputation (largest difference 3.0e-5, tolerance 1e-4). 1,031 of 1,031
  requested death-bombs accepted. `m111_label_check_ok` is false in all lineages, as in M153 and M163 (labels on not-alive states; Amendment A's condition `labels_ok` is the one used, and it holds).
- **Against DBS-215, phase 180:** equal up to the first override in all three lineages (decisions 271 / 420 / 264; same state, shield row and label there). Only 48600 ran on the same CPU vendor as its control, so only there is it a test; it passes.
- **Audit:** one phase per lineage re-simulated here (48500 phase 183, 48600 187, 48700 188; 75,264 decisions): digest-equal, stored inputs = replayed inputs = independent recomputation.
- Models (index 215): 0329c883… (48500), 58bfc49d… (48600), f526a266… (48700).

| 36 phases × 3 lineages, 2,709,504 decisions per arm | OWN-215 (own moves) | DBS-215 (shield's moves) |
|---|---|---|
| Hits | **1,565** (0.59 per 1,000 alive) | 289 (0.11) |
| Hits, phases 180–191 / 192–203 / 204–215 | 530 / 511 / 524 | 103 / 105 / 81 |
| Death-bombs requested = accepted | **1,031** | 186 |
| Shield overrides per 1,000 alive | 58.8 | 70.9 |
| Overrides (thousands), phases 180–191 / 192–203 / 204–215 | 52.4 / 53.1 / 51.5 | 66.0 / 61.8 / 63.6 |
| Decisions past frame 3,000 / 6,000 of an episode | 64 % / 30 % | 64 % / 32 % |

- **The feared loss of late states did not happen** (30 v 32 % past frame 6,000), so the brief's first fallback reading would not apply.
- **In the rollouts there is no sign of learning to dodge:** neither the hits nor the overrides fall over the 36 phases. This is under sampled moves, not the argmax policy that CP1 plays, so it is a hint, not the result.
- The arm saw 5.5 times as many death-bomb examples as its control. A gain at CP1 may come from that; recall is reported next to the hits.

## CP1 (run 2 of ≤ 3) — neither PASS nor FALSIFIED: D +6 of 144, R 1.0236 → stop, the supervisor decides; CP2 not launched

OWN-215 v DBS-215 (M163 CP1's committed episodes), learned-only. Runs 49986976935 / 49986994992, 6 shards rc 0, 144 episodes, 2,067,669 decisions, 0 cut. `cp1.json`; `recompute` equal; a separate recount straight from the runner files
agrees; every clear genuine. M163's CP1 outcome (100 of 144) was published before these episodes were read; nothing was chosen from it.

| Row (48 pairs) | DBS-215 → OWN-215, genuine clears | Value ratio | Paired, only OWN v only DBS | OWN per lineage 48500 / 48600 / 48700 (DBS) |
|---|---|---|---|---|
| S2H | 48 → 48 | 1.000 | 0 v 0 | 16 / 16 / 16 (16 / 16 / 16) |
| S3N | 39 → 42 | 1.032 | 7 v 4 | 15 / 12 / 15 (16 / 11 / 12) |
| S3H | 13 → 16 | 1.038 | 11 v 8 | 5 / 4 / 7 (8 / 4 / 1) |
| **All (144)** | **100 → 106: D +6** (PASS ≥ +10, FALSIFIED ≤ 0) | **R 1.0236** (PASS ≥ 1.04, FALSIFIED < 1.00) | **18 v 12** | 36 / 32 / 38 (40 / 31 / 29) |

| Mechanism | DBS-215 | OWN-215 |
|---|---|---|
| Hits; per 1,000 alive decisions | 518; 0.258 | 471; **0.230** (−11 %) |
| by killer: end point / swept only / body / laser | 389 / 43 / 49 / 37 | 355 / 36 / 49 / 31 |
| Death-bomb recall | 0.860 (240 of 279) | **0.920** (218 of 237) |
| Lives lost | 275 | 252 |
| Hits with an `override` alarm in the last 30 decisions | 78 % (403) | 79 % (370) |
| Override alarms per 1,000 alive | 32.6 | 32.1 |

- **The policy did not learn to act on the alarms.** Its share of hits that were preceded by a visible alarm is the same, and so is the rate of alarms. The small gain goes with 11 % fewer hits and a better death-bomb, which the arm practised 5.5 times as
  often. So the result says little for H165 as it was meant.
- **S2H cannot show a difference:** both arms clear 48 of 48. The test rests on 96 pairs, where the split is 18 v 12.
- **One lineage carries the gain:** 48700 gains 9 clears, 48500 loses 4, 48600 gains 1.
- **The brief's fallback reading** (late states kept, so "the labels are too few to be learned; next lever = their weight in the aux batch") is tied to FALSIFIED, which was not reached. It is the supervisor's call.
- CP2's control (DBS-215 and DBT-179 on the CP2 rows) does not exist either: M163 stopped before its CP2. If the supervisor opens CP2, both arms are needed (`--who ref` after an event "M165 REF played here CP2", or M163's own CP2).

## CP2 (final; opened by the supervisor with Amendment A after a first miss, T-20261128-553) — H165 SUPPORTED by its criteria: 134 v 99 of 240, D +35, R 1.0852; best learned-only policy so far

OWN-215 v DBS-215 and v DBT-179, learned-only, on M163's CP2 games. Runs 50096850397 / 50096877436, 6 shards rc 0, 240 episodes, 3,585,280 decisions, 0 cut. `cp2.json` (recompute equal); the separate raw recount agrees (`recount/`). Every clear
genuine, the lowest-seed clear of all five rows replays digest-equal. No criterion changed.

**Recall first:** death-bomb recall alone **0.920** (532 of 578) v 0.828 for DBS-215 and 0.925 for DBT-179.

| Genuine clears of 48 | DBT-179 | DBS-215 | **OWN-215** | Value ratio v DBS / v DBT | Only OWN v only DBS | Only OWN v only DBT | By lineage, OWN (DBS) |
|---|---|---|---|---|---|---|---|
| S3N | 31 | 39 | **44** | 1.049 / 1.102 | 9 v 4 | 16 v 3 | 15 / 15 / 14 (16 / 12 / 11) |
| S3H | 4 | 14 | **15** | 1.057 / 1.162 | 11 v 10 | 13 v 2 | 4 / 3 / 8 (6 / 5 / 3) |
| S4N | 22 | 26 | **45** | 1.141 / 1.176 | 21 v 2 | 25 v 2 | 14 / 16 / 15 (15 / 8 / 3) |
| S4H | 1 | 7 | **18** | 1.167 / 1.214 | 14 v 3 | 17 v 0 | 8 / 0 / 10 (7 / 0 / 0) |
| S5E (30k) | 11 | 13 | **12** | 1.012 / 1.044 | 7 v 8 | 8 v 7 | 2 / 4 / 6 (4 / 4 / 5) |
| **Total of 240** | **69** | **99** | **134** | | **62 v 27** | **79 v 14** | 43 / 38 / 53 (48 / 29 / 22) |

- **H165's test (v DBS-215): D +35** (bar +16), **R 1.0852** (bar 1.04) → SUPPORTED. Seeds resampled, report only: D +19 to +51, R 1.050–1.124.
- **Separate claim "best learned-only policy" (v DBT-179): D +65** (bar +20), **R 1.1395** (bar 1.05) → holds. D +49 to +81, R 1.102–1.179.
- The gain sits on Stage 4 (+30 of the +35). S3H and S5E show none against DBS-215. Lineage 48500 loses 5 clears against its control, 48600 gains 9, 48700 gains 31. 48600 clears no S4H game.

| Mechanism, 240 games per arm | DBT-179 | DBS-215 | OWN-215 |
|---|---|---|---|
| Hits; per 1,000 alive | 1,309; 0.392 | 1,065; 0.317 | 1,095; **0.309** |
| By killer: end point / swept only / body / laser | 973 / 139 / 20 / 177 | 814 / 29 / 22 / 200 | 786 / 57 / 53 / 199 |
| Lives lost | 649 | 602 | **560** |
| Hits after a visible alarm (last 30 decisions) | 86 % | 85 % | **79 %** |
| Override alarms per 1,000 alive | 37.2 | 38.1 | 36.9 |

- **The outcome supports H165, the intended mechanism only weakly.** The hypothesis says "it is hit less". Hits per 1,000 alive fall by 2 % only, and it is hit by enemy bodies more often (53 v 22). What differs clearly is the death-bomb: recall 0.92 v 0.83, and 42
  fewer lives lost on 30 more hits. OWN-215 saw 5.5 times as many death-bomb examples in training (training report). This test cannot separate that from learning to dodge.
- CP1's number stands as a first miss (D +6 of 144, 48 of those pairs saturated); CP2 is the preregistered final test on seeds never used before M163's CP2.
- DBS-215's and DBT-179's numbers were read first, in the same minute (one script), after all 18 shards were in. Nothing was chosen from them.

**Budget:** 9,436,842 decisions in all (before 5,773,787, CP2 3,585,280, replays 77,775) of 13M. Replays of this session: library 58ab08b7….
