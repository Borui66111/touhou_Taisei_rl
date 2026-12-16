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
