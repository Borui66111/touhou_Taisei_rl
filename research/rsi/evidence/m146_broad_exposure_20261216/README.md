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
