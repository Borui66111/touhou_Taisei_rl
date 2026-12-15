# M139 — Hard exposure for the late-stage base (lane A, LONG, training)

**Brief:** `claude/taisei-rsi-worker-brief-20261215.md`, lane A §2 (supervisor Cycle 99). LONG, run 1 of ≤ 3. Training driver
`research/rsi/m139_hard_exposure.py`, evaluation driver `research/rsi/m139_hard_eval.py`, tests `test_m139_hard_exposure.py`.

## Preregistration

**H139:** continuing LATE-107 for 18 phases with Stage 3 Hard and Stage 4 Hard phases raises the frontier stack (M121 ARM:
model + learned Bomb head + comb fork) on S3H + S4H.

**Arms** (same evaluation child; only the model differs; lineages 48500 / 48600 / 48700):

| Arm | Model |
|---|---|
| **REF** | LATE-107 (M111 ARM-L `cp2_model_phase107.pt`, frozen; gate: pinned sha AND M111 runner manifest) |
| **ARM** | **LATEH-125** = LATE-107 (model + Adam) trained on indices 108–125 (gate: committed state == runner manifest) |

**Training stack.** M111's ARM-L recipe byte for byte (pinned m111 f180d4f7… → m106 2e6ad936… → m90 / m87 / m75 / m67 /
m61): S30F v1-fork rollouts + M98 rule Bombs, aux movement label = the S30F action on overrides, rule-Bomb skill labels,
skill aux CE, FIFO 200k. **One change = the schedule, j mod 6 → 0 S3H, 1 S5E, 2 S3E, 3 S4H, 4 S3H, 5 S6E** (S3 share 1/2 as
M111; over 108–125: S3H 6, S3E / S4H / S5E / S6E 3 each). Stage 3 labels (Easy and Hard) = the recipe's v3.1 path, as M110's
S3 Normal phases; Stage 4 labels = v3-m3, as M111's S5 / S6. Constants rebound: the stage / difficulty maps,
`m61.N_PHASES` 108 → 126 (as M114), `m61.TRAIN_CAP[4]` = 10,000, rollout blocks, names. The comb fork is not used in training.

**Start state.** Model + Adam of index 107; FIFO windows (movement and skill aux) = M111's own indices 100–107, rebuilt by
digest-checked replay of its committed steps logs (pinned M114's restore / prepare code, 3f34fcd6…, with the source rebound to
M111).

**Seeds (lane A, 159000–159999, scanned free):** rollouts 159000–159199 / 159200–159399 / 159400–159599. Val S3H
159600–159611, S4H 159650–159661 (20k), S5E 159700–159707, S6E 159750–159757 (30k). Report-only learned-only S3E
159800–159803. Pipelines 159997–159999. Dev 42152–42167 at CP2 only (plus the step-0 re-runs of two
already committed dev episodes). No sealed seed.

**Value** = cap if cleared else alive frames. **Genuine clear** = M112's rule (M97 native checks; difficulty and stage at every
step). Bombs allowed.

**CP1** (after index 125; val, both arms, 240 episodes). Pooled = the S3H + S4H val episodes (72 per arm).

- PASS unambiguous → self-continue: pooled ratio ≥ **1.10** AND genuine S3H + S4H clears ≥ REF **+3**.
- PASS borderline → END, wake the supervisor: ratio ≥ 1.05 AND clears ≥ REF.
- FALSIFIED (final): ratio < 1.00. Anything else: miss → END, wake the supervisor.
- Any integrity failure (chain incomplete, row / stage / difficulty check, a non-genuine clear) → END, wake the supervisor.

**CP2** (dev, ARM only, vs committed REF dev: S3H M137 CP2 12/48, mean 11,972.17; S4H M136 CP2 7/48, mean 12,929.19).

- **SUPPORTED** iff S3H + S4H genuine clears ≥ **27/96** (REF 19) AND pooled value ratio ≥ 1.05 AND all reported clears genuine
  AND the lowest-seed clear of each row with a clear replays digest-equal.
- **FALSIFIED** iff clears ≤ 19 or ratio < 1.00. Else INDETERMINATE.
- Secondary (each run only if its val row ratio ≥ 1.05; separate claims): S5E SUPPORTED iff ≥ 26/48 (REF 22, M121) and ratio
  ≥ 1.02; S6E iff ≥ 3/48 (REF 2) and ratio ≥ 1.02.

**Report:** per lineage and row; deaths, Bombs rule / learned, stock empty at death, boss phase of deaths; learned-only S3E
(forgetting); REF's fresh-seed val clears next to its dev clears.

**Confound (disclosed):** there is no matched continuation arm. A gain shows "this continuation helps", not that the Hard phases
alone cause it.

**Disclosed readings.** (1) REF val runs in its own fan-out while training runs: REF is frozen, so the order cannot affect it.
(2) The CP1 integrity check covers every training phase of the three lineages and every reported clear of both arms on all four
rows. (3) "Not SUPPORTED" is the only other outcome of a secondary row; the brief gives it no FALSIFIED bar. (4) The two
smoke phases use the standing smoke seeds 47900+ and not 159990+ as the brief says, because the pinned `torch_ppo` refuses any
smoke seed base outside 47000–47999 (found when the first smoke attempt stopped with that error before any decision).

**Budget:** ≤ 13M decisions, hard 16M. Step 0 ≤ 0.8M; training 3 × 813,000 at most; CP1 6 jobs × 961,000 at most; CP2 per-job
stop = its worst case, launched only if everything fits 16M. Jobs ≤ 330 min.
**Fallback:** FALSIFIED → LATE-107 stays the base and Hard exposure on it is retired.

## Step 0 — PASS (788,338 decisions charged, ≤ 0.8M)

| Part | Where | Result |
|---|---|---|
| Evaluation (`checks/eval`, 75,426) | fan-out run 49462907864, EPYC 7763 | Seed block 159000–159999 free (0 value hits, 0 ledger hits). REF dev recount 12 / 7 / 22 / 2 (S3H / S4H / S5E / S6E) = brief. REF identity exact on every field, incl. the comb record, vs the committed M137 CP2 S3H and M136 CP2 S4H episodes 48600 / 42152. Pipelines S3H 159998 and S4H 159999 ok; both replays digest-equal |
| Training (`checks/train`, 487,632) | same run, Xeon 6975P-C | Windows of 48600 at 107 (100–107) and at 98 (91–98) digest-equal. **Training child identity exact:** M111's own child re-produced its committed phases 99 and 100 (steps, labels, skill rows, Bomb record, skill summary). Learned-only pipeline episode ok. Its two smoke phases stopped with an error before any decision (seed base refused, see reading 4); they are charged 24,576 |
| Smoke (`checks/smoke`, 225,280) | local, 2 cores, pinned math env | After the one-constant fix: S3 Hard and S4 Hard phases of 12,288 decisions at index 108 ok: stage and Hard at every state, rows consistent, 4 / 3 rule Bombs confirmed and labelled |

The training record keeps its own `pass: false` (from the two stopped smokes); the gate `checks_passed()` combines the three
records. Library (local) 17678dc6…, validate_rebuilt_sim PASS here and on the runners; torch 2.9.1 CPU.

## Training — complete (2,281,897 decisions; integrity PASS)

Fan-out run 49470507927, 3 chains 108–125 (wall 98.5 / 153.3 / 112.6 min for 48500 / 48600 / 48700). Every phase of every
lineage: rows, schedule, difficulty at every state, rule-Bomb labels and rollout seeds ok; windows digest-equal; model == state ==
runner manifest (`train/train.json`, `DATASET_CARD.json`). Mean shield override rate in rollouts (9–18 phases per row): S3H 8.9 %,
S4H 9.4 %, S5E 5.9 %, S6E 4.8 %, S3E 2.9 %.

**Forgetting (report only): none seen on Stage 3 Easy.** Learned-only, no shield, 4 val seeds × 3 lineages: LATEH-125 clears 7/12
vs LATE-107 2/12 (a small sample).

## CP1 — PASS unambiguous (val, 240 episodes, 3,530,623 decisions)

REF: run 49470522000. ARM: runs 49488380340 (48500, 48700) and 49494663848 (48600, launched separately with the same job_id, args
and stop because its chain finished later). 240/240 rc 0, nothing cut.

| Row | Mean value REF → ARM | Ratio | Genuine clears REF → ARM | Deaths REF → ARM |
|---|---|---|---|---|
| S3H | 11,735.81 → 14,850.64 | 1.265 | 8 → **15** /36 | 100 → 87 |
| S4H | 13,052.69 → 14,226.36 | 1.090 | 7 → **13** /36 | 100 → 91 |
| **Pooled (criterion)** | 12,394.25 → 14,538.50 | **1.173** (≥ 1.10) | 15 → **28** /72 (≥ 18) | 200 → 178 |
| S5E (30k, secondary) | 15,676.21 → 20,336.00 | 1.297 | 4 → 9 /24 | 73 → 61 |
| S6E (30k, secondary) | 20,972.29 → 20,786.42 | 0.991 | 0 → 0 /24 | 72 → 71 |

Per lineage, clears REF → ARM (48500 / 48600 / 48700): S3H 3 / 3 / 2 → 6 / 5 / 4; S4H 0 / 5 / 2 → 4 / 6 / 3. The mean value rises in
all three lineages on both primary rows. Seed-paired clears: S3H 10 ARM-only vs 3 REF-only, S4H 11 vs 5. All 49 reported clears are
genuine. `recompute` and a separate raw recount reproduce these numbers.

Mechanism (REF → ARM): shield overrides S3H 6.5 → 5.2 %, S4H 5.3 → 4.8 %; confirmed Bombs (rule / learned / both) S3H 38 / 127 / 4 →
34 / 141 / 3, S4H 60 / 96 / 1 → 49 / 97 / 1; life losses before the boss S3H 58 → 37, S4H 37 → 25; stock empty at a life loss S3H
39 → 41, S4H 37 → 33.

**Dev-optimism check of REF** (fresh val vs dev clear rate): S3H 8/36 vs 12/48 (22 vs 25 %), S4H 7/36 vs 7/48 (19 vs 15 %), S5E 4/24 vs
22/48 (17 vs 46 %), S6E 0/24 vs 2/48. The two primary rows agree; the S5E dev number looks optimistic.

**Decision (preregistered rule):** continue to CP2 on S3H + S4H, plus S5E (val ratio ≥ 1.05). S6E stays closed (0.991 < 1.05).
Used before CP2: 6,600,858; CP2 per-job stop 1,120,720 (its worst case); all within the 16M hard stop.

## CP2 — H139 SUPPORTED (dev, 144 ARM episodes, 2,051,678 decisions + 49,596 replay decisions)

Run 49522537324 (3 jobs, 144/144 rc 0, nothing cut; Xeon 6975P-C 108 / 104 min, Xeon 8573C 153 min). REF = the committed LATE-107
episodes of the same stack (M137 / M136 / M121 CP2).

| Row (48 dev eps) | Mean value REF → ARM | Ratio | Genuine clears REF → ARM | ARM per lineage (48500 / 48600 / 48700) | Deaths | Seed-paired ARM-only / REF-only |
|---|---|---|---|---|---|---|
| S3H | 11,972.17 → 15,421.54 | 1.288 | 12 → **26** | 9 / 9 / 8 (REF 8 / 1 / 3) | 128 → 106 | 20 / 6 (p ≈ 0.009) |
| S4H | 12,929.19 → 14,314.62 | 1.107 | 7 → **13** | 4 / 4 / 5 (REF 2 / 4 / 1) | 135 → 128 | 13 / 7 (p ≈ 0.26) |
| **S3H + S4H (criterion)** | 12,450.68 → 14,868.08 | **1.194** (≥ 1.05) | 19 → **39** /96 (≥ 27) | 13 / 13 / 13 (REF 10 / 5 / 4) | 263 → 234 | 33 / 13 (p ≈ 0.005) |
| S5E (secondary) | 21,395.98 → 22,703.79 | 1.061 (≥ 1.02) | 22 → **26** (≥ 26) | 8 / 8 / 10 (REF 7 / 10 / 5) | 136 → 117 | 16 / 12 (p ≈ 0.57) |

All 65 reported clears are genuine. The lowest-seed clears replay digest-equal: S3H 42152 / 48500, S4H 42152 / 48700, S5E 42152 /
48600. `recompute --cp cp2` and a separate raw recount of the per-episode files reproduce every number.

**Verdicts (preregistered rules):** primary claim **SUPPORTED**. Secondary **S5E SUPPORTED, exactly at its bar** (26; one fewer
clear would have been NOT_SUPPORTED) and weak seed-paired. S6E was not run (closed at CP1).

Mechanism (REF → ARM): shield overrides S3H 6.7 → 5.2 %, S4H 5.2 → 4.4 %, S5E 7.7 → 6.2 %; life losses before the boss S3H 72 → 56,
S4H 47 → 33, S5E 60 → 47; confirmed Bombs (rule / learned / both) S3H 40 / 161 / 7 → 52 / 178 / 7, S4H 68 / 161 / 0 → 63 / 146 / 1,
S5E 143 / 79 / 28 → 154 / 61 / 25; stock empty at a life loss S3H 47 → 50, S4H 55 → 45, S5E 62 → 61.

**Limits.** No matched continuation arm: the gain belongs to this continuation, not to the Hard phases alone. The dev seeds have been
used for many stack choices (no selection was made on them here: one ARM, fixed at CP1). S4H alone is not significant seed-paired.

**M139 total: 8,702,132 decisions** (step 0 788,338 + training 2,281,897 + CP1 3,530,623 + CP2 2,051,678 + replays 49,596), within the
13M budget; 2 of ≤ 3 worker runs. LATEH-125 replaces LATE-107 as the base of the M121 stack on S3H / S4H once audited.
