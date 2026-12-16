# M146 — New kinds of training phases for the weak rows (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261216-b.md`, lane B 1 (supervisor Cycle 105). LONG, run 1 of ≤ 3. Training driver
`research/rsi/m146_broad_exposure.py` (thin wrapper over the pinned `m143_long_caps.py` c87b3672 and through it `m139_hard_exposure.py`
e995749b), evaluation driver `research/rsi/m146_broad_eval.py` (thin wrapper over the pinned `m144_frontier_map.py` 8c1314b1), tests
`test_m146_broad_exposure.py` (18).

**Why.** New kinds of training phases are the one lever that has repeatedly moved the policy (M110, M111, M139). The LATE chain has
never trained on Stage 2, on Lunatic beyond Stage 1, or on Stage 5 Normal, and those are the rows where M144 found no gain.

**H146:** continuing LATEH-125 for 18 phases that include S3L, S5N, S2L, S4L and S2H raises genuine clears on those five rows, inside
the same stack.

## Design

**Training.** Parent = LATEH-125 (M139's `cp1_model_phase125.pt`, model + Adam; whatever M145 says). FIFO windows = M139's indices
118–125, digest-checked replay. Indices 126–143, 25,088 decisions per phase, training cap 10,000 on every stage, the M139 recipe byte
for byte as M143 SHORT used it. ONE change = the schedule, j mod 6:

| j mod 6 | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| phase | S3 Lunatic | S5 Normal | S2 Lunatic | S4 Lunatic | S2 Hard | S3 Hard (anchor) |

Three phases each. Labels: Stage 3 = v3.1, every other stage = v3-m3 (as M139's Stage 4), both replaced by the S30F action on
overrides; rollouts keep the v1 fork. Label condition = M143 Amendment A. Stage 2 enters by constants only: M139's list of 10k-cap
stages (4, 5, 6) → (2, 4, 5, 6).

**Evaluation.** ARM = **BROAD-143**, REF = LATEH-125, both in the M121 ARM stack played by M144's ARM child; only the model differs.

| Row | CP1 seeds (committed M144 ARM episodes = REF) | REF clears | CP2 seeds (new, both arms) |
|---|---|---|---|
| S2L | 180000–180031 | 7/96 | 184000–184023 |
| S3L | 180200–180231 | 17/96 | 184100–184123 |
| S4L | 180100–180131 | 20/96 | 184200–184223 |
| S2H | 181000–181031 | 40/96 | 184300–184323 |
| S5N (30k) | 181100–181115 | 7/48 | 184400–184423 |
| S3H (guard, CP1 only) | 169200–169231 | 44/96 | — |

Rollouts 183000–183199 / 183200–183399 / 183400–183599; pipelines 183990 / 183991; smoke = the standing 47900+. 3 lineages (48500 /
48600 / 48700). No dev seed, no sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted phase)

Value = cap if cleared else alive frames (caps 20k; S5N 30k). D = ARM − REF genuine clears over the five target rows. R = the mean
over the five rows of (ARM mean value / REF mean value).

**CP1** (after index 143; ARM only, 432 pairs + S3H guard 96; REF total 91 of 432).
- **PASS → self-continue to CP2:** D ≥ **+18** AND R ≥ **1.04** AND S3H guard clears ≥ **36/96** with value ratio ≥ 0.92 AND every
  reported clear genuine.
- **FALSIFIED (final):** D ≤ 0 OR R < 1.00.
- Anything else, or any integrity failure → END, wake the supervisor.

**CP2** (new seeds, both arms, 360 pairs) **= final.**
- **SUPPORTED** iff D ≥ **+16** AND R ≥ **1.03** AND every clear genuine AND the lowest-seed ARM clear of each row with a clear
  replays digest-equal. **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
- **Row claims (separate):** BROAD-143 becomes a row's holder iff its row D is ≥ +10 of 96 at CP1 (S5N ≥ +5 of 48) AND > 0 at CP2 AND, on
  S2L / S4L / S2H, its CP1 clears also exceed B89-COMBO's committed 8 / 18 / 36 by ≥ 10.

**Power** (supervisor simulation, D alone): no effect → CP1 ≈ 5 %, CP2 ≈ 5 %; clear odds × 1.5 → ≈ 74 % and ≈ 70 %; × 2 → ≈ 99 % and ≈ 98 %.

**Mechanism check (report):** life losses and Bombs on Stage 2 outside boss fights (M144, S2L: 169 vs 86 losses, 137 vs 270 Bombs).
**Report:** per lineage clears and deaths; seed-paired counts; Bombs rule / learned; stock empty at the life loss; BROAD vs SHORT-143 on
S3L and S3H from M145's committed episodes once M145 is final; B89-COMBO on S2L / S4L / S2H.

**Budget:** ≤ 18M decisions, hard 20M; jobs ≤ 330 min. CP1 = 12 shards of 44 episodes, stop 920,660 each (own worst case); CP2 = 18
shards of 40 episodes, stop = min(own worst 880,600, equal share of what is left of 20M after the replay reserve). An episode cut by
a stop makes the checkpoint INCOMPLETE, never silently shorter. A runner job that fails before any counted phase / episode may be
relaunched unchanged, disclosed. A crashed episode follows M144's ruling (T-20261128-470): re-run exactly that episode once, unchanged;
if it crashes again it counts as not cleared; never drop or replace a seed.

**Limits (disclosed in advance).** The five rows were chosen after seeing M144; the REF outcomes at CP1 are known. A gain over frozen
LATEH-125 alone does not separate "new types" from "more training" (SHORT-143 on S3L / S3H is the only matched evidence). Three lineages.

**Fallback:** FALSIFIED → these phase types are retired on the LATE chain; the next training idea needs a different signal.

## Step 0 checks — PASS on the second identity attempt (801,928 decisions; brief ≤ 800,000, see the note)

Runs 49643790465 (identity attempt 1, smoke) and 49650552180 (identity attempt 2); evaluation part local (library a919f67c…,
validate_rebuilt_sim PASS, torch 2.9.1+cu128 CPU, Python 3.13.18). Pinned math env everywhere.

- **Smoke** (262,144): window 118–125 of 48600 digest-equal; one phase of 12,288 decisions at index 126 per never-trained pair, stage
  and difficulty right at every state, cap 10,000, labels and masks valid, labels = confirmed Bombs:

| Phase type | Label valid under the mask | Skill labels / confirmed Bombs | Overrides | Life losses | Episode lengths |
|---|---|---|---|---|---|
| S3L | 0.984 | 5 / 5 | 922 | 7 | 5388, 2191, 4709 |
| S5N | 0.997 | 2 / 2 | 971 | 3 | 10000, 2288 |
| S2L | 1.000 | 0 / 0 | 898 | 5 | 5642, 6646 |
| S4L | 0.986 | 5 / 5 | 1511 | 3 | 10000, 2288 |
| S2H | 1.000 | 0 / 0 | 936 | 4 | 9919, 2369 |

- **Evaluation** (63,112): pins and gates OK; M144 evidence manifest OK; REF recount S2L 7, S3L 17, S4L 20, S2H 40, S3H 44 of 96 and S5N
  7 of 48, every clear genuine; block 183000–184999 free; the CP1 seeds are held only by files of the tasks excused by name (M141, M142,
  M144, M145, M147); REF identity exact vs M144 CP2 S2L 48600 / 180000; REF pipelines S2L 183990 and S5N 183991 + replays digest-equal.
- **Training-child identity, attempt 1 (250,880): FAILED, kept in `checks/identity_attempt1/`.** An Intel Xeon 6975P-C runner re-played M139's
  phase 108 of 48600, which was made on an AMD EPYC 7763: equal for 12,348 decisions (24 PPO updates), then one sampled action
  differs.
- **Cause (measured on committed files, no new decisions).** PPO updates are bit-identical on the same CPU vendor and differ by ≈ 1e-6 between
  Intel and AMD in every update, although the math env is pinned:

| Pair (same code, same phase) | CPUs | Updates that differ | Largest difference (policy / value loss, entropy) |
|---|---|---|---|
| M143 step 0 vs M139, phases 108 + 109 of 48600 | AMD 9V45 vs AMD 7763 | 0 of 98 | 0 |
| M143 SHORT vs LONG, phase 126 of 48500 | Intel 6975P-C vs same | 0 of 49 | 0 |
| M143 SHORT vs LONG, phase 126 of 48600 | Intel 6975P-C vs 8573C | 0 of 49 | 0 |
| M143 SHORT vs LONG, phase 126 of 48700 | AMD 9V74 vs Intel 6975P-C | 49 of 49 | 4.0e-6 |
| M139 step 0 vs M111, phases 99 + 100 of 48600 | Intel 6975P-C vs AMD 9V74 | 98 of 98 | 1.7e-5 |

  In the last two the rollouts stayed equal only because no sampled action happened to flip. So M139's "exact" identity was exact in its
  rollouts, not in its updates. This does not touch any evaluation result (evaluation is deterministic and has matched across vendors in
  every identity so far); it means a training chain is bit-reproducible only on one CPU vendor.
- **Training-child identity, attempt 2 (225,792): PASS, like for like and stricter.** Runner Intel(R) Xeon(R) 6975P-C; target = M139's committed phase 108 of 48700, made on
  Intel(R) Xeon(R) 6975P-C. Window 100–107 digest-equal; steps, labels, skill rows, Bomb record and skill summary identical AND the statistics of all 49 PPO
  updates identical.
- **Overshoot, disclosed:** 801,928 decisions against the brief's 800,000 for step 0. The failed attempt counts, and the repeat needs a full window (200,704).
  The total budget of M146 is unchanged.
- The seed scan was run before M147 existed. Re-run just before the preregistration, the block's only hits are M147's own pipeline seeds
  183980–183985 (reserved for M147 by the brief, never used here).

## Preregistration

**T-20261128-477** @ 59aec8f2, pushed before any counted phase.

## Training — complete, integrity PASS

Run **49659347470** (3 jobs, 111–120 min; 48500 on Intel 6975P-C, 48600 and 48700 on AMD 9V74); 3 × 652,288 = **1,956,864 decisions** (window
replay 200,704 + 18 phases each). `train/train.json`: manifests, windows, parents, rows, stages, difficulties, caps, lengths, seeds and
labels ok on all 54 phases; labels = confirmed Bombs everywhere, none on a not-alive state. `train/DATASET_CARD.json`.

| Lineage | BROAD-143 sha256 | Rule-Bomb labels S3L / S5N / S2L / S4L / S2H / S3H |
|---|---|---|
| 48500 | bd7e021a312d… | 27 / 12 / 4 / 21 / 1 / 12 |
| 48600 | e2ac9871e2d5… | 27 / 12 / 9 / 24 / 3 / 21 |
| 48700 | 35eb2a9cb900… | 31 / 13 / 8 / 26 / 3 / 16 |

M145 became final while this training played (SHORT-143 vs LATEH-125, T-20261128-479). By the brief it changes nothing here: the parent stays
LATEH-125 and REF stays LATEH-125.

## CP1 — PASS (unambiguous) → self-continue to CP2

Runs **49682885342 / 49682902922 / 49682920909 / 49682938352** (12 shards, 86–138 min); 528/528 rc 0, nothing cut; **6,270,596 decisions**. `collect`
→ `cp1.json`; `recompute` reproduced; a separate raw recount (no driver import) gives the same clears, means, D and R. All 173 reported ARM
clears genuine. Measurement **T-20261128-487**.

**D = +27 of 432 (bar +18; 118 vs 91), R = 1.1229 (bar 1.04), S3H guard 55 clears (bar 36) at value ratio 1.088 (bar 0.92).**

| Row | LATEH-125 clears (48500 / 48600 / 48700) | BROAD-143 clears | D | Mean value REF → ARM (ratio) | Seed-paired ARM-only / REF-only | Deaths REF → ARM | B89-COMBO |
|---|---|---|---|---|---|---|---|
| S2L (96) | 7 (1 / 3 / 3) | **18** (4 / 7 / 7) | +11 | 7,836 → 10,666 (1.361) | 17 / 6 | 277 → 266 | 8 |
| S3L (96) | 17 (8 / 3 / 6) | **35** (7 / 16 / 12) | +18 | 10,889 → 13,519 (1.242) | 29 / 11 | 270 → 250 | — |
| S4L (96) | 20 (8 / 1 / 11) | 18 (9 / 5 / 4) | −2 | 13,152 → 12,854 (0.977) | 15 / 17 | 270 → 265 | 18 |
| S2H (96) | 40 (5 / 14 / 21) | 39 (6 / 17 / 16) | −1 | 13,909 → 12,981 (0.933) | 20 / 21 | 234 → 227 | 36 |
| S5N (48, 30k) | 7 (0 / 4 / 3) | 8 (5 / 0 / 3) | +1 | 14,712 → 16,201 (1.101) | 8 / 7 | 141 → 143 | — |
| S3H guard (96) | 44 (14 / 14 / 16) | 55 (14 / 28 / 13) | +11 | 14,490 → 15,764 (1.088) | 31 / 20 | 229 → 221 | — |

**Reading.**
- The whole gain sits on S2L and S3L. S4L, S2H and S5N do not move, although each had its own three phases.
- **On Stage 3 the new phase types are hardly better than more of the old ones.** SHORT-143 has the same parent and the same number of phases on
  the old schedule; on the same seeds (M145, report only) BROAD-143 clears S3L 35 vs 32 (value 1.070, seed-paired 23 / 20) and S3H 55 vs 51
  (1.049, 26 / 22). So most of the S3L gain is what plain continuation also gives. For S2L there is no matched SHORT arm.
- **Mechanism, Stage 2.** S2L moves back towards B89-COMBO, as hoped: life losses outside a boss fight 169 → 129 (B89 86), episodes that never
  reach a boss 14 → 7 (1), confirmed Bombs 137 → 251 (270). S2H does not: losses outside a boss fight rise 84 → 131 (B89 74), episodes that
  never reach a boss 1 → 8, Bombs 148 → 130 (179).
- By lineage over the five rows: 48500 31 vs 22, 48600 45 vs 25, 48700 42 vs 44. 48700 loses clears on S4L (11 → 4) and S2H (21 → 16).
- For S2L, M147 found another route: LATEH-125 without the comb fork clears 17 of the same 96 episodes.

Row claims need CP2 as well. After CP1 only S2L and S3L can still become BROAD-143 rows (S2L 18 = exactly B89-COMBO's 8 + 10).

Report only: seed-cluster bootstrap 95 % interval of D +4 to +49. Life losses per 10k decisions before / after frame 10,000, REF → ARM: S2L 3.82 /
3.63 → 2.86 / 2.84; S3L 3.04 / 1.54 → 2.59 / 1.23; S4L 1.78 / 3.62 → 1.62 / 4.25; S2H 2.09 / 2.12 → 2.31 / 1.79; S5N 1.96 / 3.50 → 1.66 / 3.41.
Confirmed Bombs rule + learned + both, REF → ARM: S2L 15 + 118 + 4 → 26 + 216 + 9; S3L 100 + 379 + 9 → 129 + 392 + 12; S4L 147 + 369 + 3 → 148 + 300 +
3; S2H 25 + 122 + 1 → 11 + 116 + 3; S5N 139 + 95 + 23 → 169 + 123 + 15. Stock empty at the life loss: S2L 14 → 35, S3L 106 → 131, S4L 130 → 108, S2H 6 →
5, S5N 62 → 78.

**CP2 launch check:** used 9,029,388; stop 603,363 per shard (the equal budget share; own worst case 880,600), projection 510,521; worst total
19,999,997 ≤ 20M.

## CP2 = final — H146 SUPPORTED

Runs **49706433754 / 49706449403 / 49706461920 / 49706475929 / 49706490447 / 49706503772** (18 shards, 64.7–100.5 min; Intel and AMD); 720/720 rc 0, nothing
cut; **8,334,967 decisions**. `collect` → `cp2.json`; `recompute` reproduced; a separate raw recount (no driver import) gives the same clears, means, D and R.
All 168 reported clears genuine, stage and difficulty right at every state. The lowest-seed ARM clear of each row replays digest-equal (5/5, 76,809 decisions).
Measurement **T-20261128-490**, result **T-20261128-491**.

**D = +20 of 360 (bar +16; 94 vs 74), R = 1.0682 (bar 1.03).** New seeds, both arms played here, same stack.

| Row (72 pairs) | LATEH-125 clears (48500 / 48600 / 48700) | BROAD-143 clears | D | Mean value REF → ARM (ratio) | Seed-paired ARM-only / REF-only | Deaths REF → ARM | Row claim |
|---|---|---|---|---|---|---|---|
| S2L | 10 (1 / 4 / 5) | **20** (3 / 11 / 6) | +10 | 9,674 → 11,266 (1.164) | 18 / 8 (p ≈ 0.08) | 201 → 193 | **BROAD-143 holds** |
| S3L | 16 (8 / 4 / 4) | 18 (8 / 3 / 7) | +2 | 11,169 → 11,765 (1.053) | 14 / 12 | 198 → 196 | **BROAD-143 holds** by the rule (CP1 +18, CP2 > 0) |
| S4L | 8 (3 / 2 / 3) | 10 (4 / 3 / 3) | +2 | 12,669 → 12,493 (0.986) | 10 / 8 | 211 → 203 | no change |
| S2H | 32 (5 / 10 / 17) | 37 (5 / 16 / 16) | +5 | 14,115 → 14,632 (1.037) | 18 / 13 | 168 → 152 | no change |
| S5N (30k) | 8 (2 / 3 / 3) | 9 (5 / 1 / 3) | +1 | 14,487 → 15,939 (1.100) | 7 / 6 | 213 → 216 | no change |

**Reading.**
- **The gain is real but modest.** Pooled seed-paired 67 / 47 (p ≈ 0.075); seed-cluster bootstrap of D 0 to +40 (both report only). Half of D is S2L, the only row
  that repeats its CP1 gain at full size.
- **The S3L row claim is thin:** it meets the preregistered rule, but +18 of 96 at CP1 shrank to +2 of 72 on new seeds. SHORT-143 (the current S3L holder, same
  parent, same amount of training) was not played here; on the CP1 seeds BROAD-143 beat it by 35 vs 32 only. These data do not show that BROAD-143 is
  better than SHORT-143 on S3L.
- **This does not separate new phase types from more training.** SHORT-143 gained +26 of 384 over the same parent with the old schedule (M145).
- **The Stage 2 mechanism of CP1 does not repeat:** S2L life losses outside a boss fight 94 → 101 here (CP1 169 → 129). Confirmed Bombs do rise again, 122 → 188.
  S2H losses outside a boss fight rise again, 57 → 86, while its deaths fall.
- By lineage over the five rows: 48500 25 vs 19, 48600 34 vs 23, 48700 35 vs 32.

**Limits.** The rows were chosen after M144; three lineages share 24 seeds per row; the runner CPUs differ between episodes (pinned math env); the training driver
has had a LIGHT audit only, and the evaluation driver none.

**Decisions, final:** step 0 801,928 + training 1,956,864 + CP1 6,270,596 + CP2 8,334,967 + replays 76,809 = **17,441,164** (≤ 18M; hard 20M). 2 of ≤ 3 runs.
