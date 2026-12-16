# M149 — The scale test on the current best base (lane A, LONG)

Brief `claude/taisei-rsi-worker-brief-20261216-c.md`, lane A 1 (supervisor Cycle 106). LONG, run 1 of ≤ 5 (≤ 4 days). Training driver
`research/rsi/m149_long_scale.py` (thin wrapper over the pinned `m143_long_caps.py` c87b3672, in the pattern of M146's
`m146_broad_exposure.py` c238e698), evaluation driver `research/rsi/m149_scale_eval.py` (step 0 + CP1; thin wrapper over the pinned
`m144_frontier_map.py` 8c1314b1), tests `test_m149_long_scale.py` (18).

**Why.** Every step on the LATE chain was 18 phases. Two of them in a row helped (M139, M145), and nobody has tested a longer
continuation on this chain (user direction (a), governance G7).

**H149:** continuing SHORT-143 for 72 phases (indices 144–215, four times the usual step) on a merged schedule raises genuine clears
across the weak rows, inside the same stack.

## Design

**Training.** The M139 recipe byte for byte, as M146 ran it: 25,088 decisions per phase, training cap 10,000 on every stage, three
lineages (48500 / 48600 / 48700). Parent model + Adam = M143's SHORT-143 (`cp1_model_phase143.pt`; 130a2459… / bb66f088… / 3b504f8d…).
FIFO windows = SHORT's indices 136–143, digest-checked replay. ONE change = the schedule, j mod 12:

| j mod 12 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase | S3H | S5E | S4H | S3L | S6E | S2H | S3H | S5N | S4L | S2L | S6E | S4H |

- **Segment 1 = 144–179, segment 2 = 180–215**, one runner job per lineage (worst 1,103,872 decisions incl. the window; stop 1,104,000).
  Model + Adam saved at 179 and 215. Segment 2 restores its window from 172–179 and continues the episode counter.
- **Segment 2 starts as soon as segment 1 passes the integrity check** (coded: it needs the committed, passing `train/seg1.json`). It does
  not wait for CP1; if CP1 fails, its model is not evaluated further.
- Labels: Stage 3 = v3.1, every other stage = v3-m3, both replaced by the S30F action on overrides; rollouts keep the v1 fork. Label
  condition = M143 Amendment A. DATASET_CARD.json per segment.

**CP1 evaluation.** ARM = **SCALE-179**, REF = SHORT-143, both in the M121 ARM stack (M139's ARM child); only the model differs. ARM plays;
REF = the committed M145 ARM episodes on the same seeds (paired on purpose):

| Row | Seeds | REF clears |
|---|---|---|
| S3H | 169200–169231 | 51/96 |
| S4H | 169300–169331 | 39/96 |
| S3L | 180200–180231 | 32/96 |

**Seeds.** Rollouts 176000–176799 / 176800–177599 / 177600–178399; pipelines 175910–175929; CP2 reserved 179000–179999. No dev seed, no
sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted phase)

Value = cap if cleared else alive frames. D = ARM − REF genuine clears. R = the mean over the rows of the mean-value ratio.

**CP1** (model 179, ARM only; 288 paired episodes; REF 122 of 288).
- **PASS:** D ≥ **+8** AND R ≥ **1.02** AND every reported clear genuine.
- **FALSIFIED (final):** D ≤ −8 OR R < 0.97.
- Anything else, or any integrity failure → END, wake the supervisor.
- A PASS does **not** open CP2 by itself: wake the supervisor.

**CP2** (model 215 vs SHORT-143, both arms, new seeds; S3H, S4H, S3L, S4L, S2H, S2L at 20k and S5E, S5N, S6E at 30k; 16 seeds × 3 lineages =
432 pairs) **= final.**
- **SUPPORTED** iff D ≥ **+18** of 432 AND R ≥ **1.03** AND every clear genuine AND the lowest-seed ARM clear of each row with a clear
  replays digest-equal. **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
- Both arms use one stack, fixed now: the M121 ARM stack, changed only as M148's consequence rule says (M148 SUPPORTED → comb fork off on
  Stages 2 and 4, and on Stage 3 iff its own claim holds; on for Stages 5 and 6; otherwise the M121 stack everywhere).
- First capability (separate): S6E iff ≥ 3/48.
- CP2 seeds, fixed now: 16 from 179000 (S3H), 179100 (S4H), 179200 (S3L), 179300 (S4L), 179400 (S2H), 179500 (S2L), 179600 (S5E),
  179700 (S5N), 179800 (S6E). The CP2 rule is coded and tested in `m149_scale_eval.py`; its runner is written when CP2 is opened,
  because the stack depends on M148.

**Power** (supervisor simulation, D alone): no effect → CP1 D ≥ +8 in ≈ 25 %, CP2 D ≥ +18 in ≈ 6 %. Clear odds × 1.25 → 71 % and 39 %; × 1.5 →
94 % and 78 %.

**Mechanism check (report):** the CP1 gain of model 179 next to M145's gain for the previous 18 phases; per-lineage clears; entropy, value
loss and the learned Bomb rate over the phases (signs of collapse).

**Budget:** ≤ 25M decisions over three lineages (step 0 0.6, training 6.6, CP1 ≈ 4.1, CP2 ≈ 13.3), hard 29M. Written reason for exceeding
20M: CP2 plays both arms on nine rows; each lineage itself stays below 10M. Jobs ≤ 330 min. CP1 = 9 shards of 32 episodes, stop 640,480
each (own worst case). An episode cut by a stop makes the checkpoint INCOMPLETE, never silently shorter. A runner job that fails before
any counted phase / episode may be relaunched unchanged, disclosed. A crashed episode follows T-20261128-470 (re-run exactly that episode
once, unchanged; a second crash counts as not cleared; never dropped).

**Limits (disclosed in advance).** More phases AND broader types change together. The REF outcomes at CP1 are known. Three lineages; seeds
shared across lineages. CP1's three rows are not the whole target. SHORT-143 was itself picked as the better of two arms (M143). Runner
CPUs differ between jobs; training is bit-reproducible only on the same CPU vendor.

**Fallback:** FALSIFIED → budget alone is retired on the LATE chain as well (M110 retired it on M106's), and the next training idea needs a
different signal.

## Step 0 checks — PASS (490,384 decisions ≤ 600,000)

Fan-out run 49691398240 (three jobs: identity, window, eval), pinned math env, validate_rebuilt_sim PASS on every runner; one local restore check
(library 0a1eba21…, torch 2.9.1+cu128 CPU, Python 3.13.18).

- Pins and parent gates OK (SHORT-143 file == state == runner manifest == pinned sha for all three lineages).
- **Training-child identity, like for like:** on an AMD EPYC 9V74 runner, M143's own phase child re-played its committed SHORT phase 126 of 48700 (made on
  the same CPU model) exactly: window 118–125 digest-equal, 25,088 steps, labels, skill rows, Bomb record and all 49 updates' statistics equal (225,792).
- **Window 136–143 of 48600 digest-equal through the M149 wiring** (200,704), then one 2,048-decision plumbing smoke of the M149 phase child at index 144
  (S3H, smoke seed 47900; stage, difficulty, cap, rows and Bomb label right; FIFO parts = 136–143). Never counted.
- Seed blocks 176000–178399, 175910–175929, 179000–179999 free. One ledger number in the last block, 179331 in T-20261128-403, is a decision count and is
  excused by its exact metric key; it is not one of the CP2 seeds.
- REF recount from the committed M145 evidence: S3H 51, S4H 39, S3L 32 of 96 = brief, every clear genuine.
- REF identity: S3H 48600 / 169200 equal to the committed M145 episode on every field; one REF pipeline (S3L 175910) and its open-loop replay digest-equal
  (36,752 together).
- One local restore of index 143 of 48600 (25,088) as an early wiring check; digest-equal.

## Preregistration

Ledger event **T-20261128-486** ("M149 preregistration", criteria above), committed and pushed before any counted phase. Spec of segment 1: m149-seg1-20261216.
Read before it: the committed M143 / M145 numbers. No M146 CP1 outcome was read.

## Training segment 1 (144–179) — integrity PASS (T-20261128-493)

Fan-out run **49696965274** (three jobs, rc 0; 162.6 / 197.9 / 254.0 min on AMD EPYC 9V45 / Intel 8573C / AMD EPYC 7763); **3,311,616 decisions** (3 × 1,103,872).
`train-report --segment 1` → `train/seg1.json` (+ `train/seg1/DATASET_CARD.json`): on all 108 phases the manifests, window, parent, rows, stage, difficulty, cap, lengths,
rollout seeds and model sha are right, and labels = confirmed Bombs (149 / 148 / 137). One of them (48600) is a death-bomb on a not-alive state that the game accepted,
which the preregistered label condition (M143 Amendment A) allows; M111's older, stricter report check flags it, as in M143.

| Lineage | SCALE-179 sha256 | Entropy: SHORT 132–143, then 144–155 / 156–167 / 168–179 | Value loss, same phases | Rule Bombs per phase (144–155 / 156–167 / 168–179) |
|---|---|---|---|---|
| 48500 | 9fba8f17… | 0.941, 0.965 / 0.957 / 0.934 | 0.134, 0.128 / 0.131 / 0.125 | 4.6 / 4.1 / 3.8 |
| 48600 | 4eae00b7… | 0.970, 0.974 / 0.971 / 0.950 | 0.142, 0.137 / 0.143 / 0.139 | 4.0 / 4.3 / 4.1 |
| 48700 | eb253291… | 0.946, 0.974 / 0.953 / 0.964 | 0.127, 0.133 / 0.125 / 0.129 | 3.2 / 4.0 / 4.3 |

No sign of collapse: entropy and value loss stay where the parent left them. By the preregistration segment 2 and the CP1 jobs start now; segment 2 does not wait for CP1.

## CP1 (model 179 vs SHORT-143) — BORDERLINE → stopped for the supervisor (T-20261128-501)

Runs **49736140236 / 49736149281 / 49736156644** (9 shards, 81–127 min; Intel and AMD); 288/288 rc 0, nothing cut; **3,700,897 decisions**. `collect` → `cp1.json`;
`recompute` reproduced; a separate raw recount (no driver import) gives the same clears, values, D and R. All 122 ARM clears genuine; training integrity PASS.

**D = 0 of 288 (bar +8; 122 vs 122), R = 1.0021 (bar 1.02).** Neither PASS nor FALSIFIED (D ≤ −8 or R < 0.97), so by the preregistration: stop, wake the supervisor.

| Row (96 pairs) | REF clears (48500 / 48600 / 48700) | SCALE-179 clears | D | Mean value REF → ARM (ratio) | Seed-paired ARM-only / REF-only |
|---|---|---|---|---|---|
| S3H | 51 (17 / 20 / 14) | 44 (13 / 15 / 16) | −7 | 15,028 → 14,610 (0.972) | 23 / 30 |
| S4H | 39 (16 / 12 / 11) | **53** (21 / 15 / 17) | +14 | 15,187 → 16,406 (1.080) | 32 / 18 |
| S3L | 32 (12 / 14 / 6) | 25 (7 / 8 / 10) | −7 | 12,640 → 12,058 (0.954) | 19 / 26 |
| **All** | 122 (45 / 46 / 31) | 122 (41 / 38 / 43) | **0** | 1.0021 | 74 / 74 |

Report only:
- The previous 18 phases gained +24 on the same 288 pairs (M145: 122 v 98). These 36 phases add nothing on average.
- Per lineage −4 / −8 / +12: the weakest lineage catches up, the two stronger ones fall back.
- Seed-cluster bootstrap 95 % interval of D: −24 to +24. A modest effect in either direction is not excluded.
- S4H: fewer life losses in boss fights (185 → 152). S3H and S3L: more (116 → 131, 121 → 136). Learned Bombs used: S3H 332 → 327, S4H 224 → 202, S3L 377 → 380.
- One reading, not tested: M143's schedule against this one differs in the share of each phase type, so a shift of skill from Stage 3 to Stage 4 would look like this.
  Chance would as well.

CP2 stays closed (the supervisor's brief 2026-12-16-e keeps it closed after any CP1 verdict). Both arms here play the old stack without M150's death-bomb rule.

## Training segment 2 (180–215) — integrity PASS; the task is closed (stopped by the supervisor at CP1)

Fan-out run **49736132182** (three jobs, rc 0; 262.4 / 257.5 / 192.7 min on AMD EPYC 7763 64-Core / INTEL(R) XEON(R) PLATINUM 8573C / Intel(R) Xeon(R) 6973P-C); **3,311,616 decisions**.
`train-report --segment 2` → `train/seg2.json`: on all 108 phases the manifests, window, parent, rows, stage, difficulty, cap, lengths, rollout seeds and model sha are
right, and labels = confirmed Bombs (146 / 134 / 135). 3 of them (2 / 1 / 0) are death-bombs on a not-alive state that the game accepted, which the preregistered label condition
allows; M111's older report check flags them, as in segment 1.

Index-215 models: 48500 273cddd2…, 48600 097a4fc9…, 48700 4fa0b415…. **They are not evaluated** (supervisor, Cycle 111: "flat signal", governance G6 rule 3).

## Result — INDETERMINATE, stopped at CP1

The only checkpoint read, CP1, is flat: 122 v 122 clears of 288, D 0, R 1.0021, seed-paired 74 v 74. By the preregistered rules that is neither a PASS (D ≥ +8 and
R ≥ 1.02) nor FALSIFIED. CP2 was never opened, so nothing here says how the index-215 models play. Total 10,814,513 of 25M decisions, 3 worker sessions.
