# M145 — Is SHORT-143 a better base than LATEH-125 on fresh seeds? (lane A, eval only, single run)

Brief `claude/taisei-rsi-worker-brief-20261216.md`, lane A §2 (supervisor Cycle 104). Driver `research/rsi/m145_short_fresh.py` (thin
wrapper over the pinned `m144_frontier_map.py` 8c1314b1 and `m143_long_caps.py` c87b3672), tests `test_m145_short_fresh.py` (11).

**Why.** The clearest M143 CP1 signal (S3H 15 vs 5 clears of 24) sits on a guard row, so M143's CP2 cannot count it; SHORT was picked
as the better of two arms on those val seeds; and the dev seeds have been reused on about 15 rows. M144 CP1 left 384 committed
LATEH-125 episodes on fresh seeds, so a clean paired test needs only the ARM half.

**H145.** SHORT-143 (LATEH-125 + 18 more phases, 10k caps) in the M121 ARM stack clears more than LATEH-125 in the same stack on
S3H + S4H + S4N + S3L.

## Design

**ARM** = SHORT-143 = `fanout/results/m143-train-20261215/train-short-<L>/…/cp1_model_phase143.pt` (gate: state sha == runner manifest ==
the sha constants in the driver: 130a2459…, bb66f088…, 3b504f8d… for 48500 / 48600 / 48700), played by exactly the child of M143 CP1
SHORT. **REF** = the committed M144 CP1 ARM episodes (LATEH-125, T-20261128-468). Only the model differs. 3 lineages × 32 seeds = 96
episodes per arm and row; deterministic, wall mask on, Bombs allowed, 20k cap; difficulty and stage checked at every step.

| Row | Seeds (the REF seeds on purpose, paired) | REF genuine clears (48500 / 48600 / 48700) | First played by |
|---|---|---|---|
| S3H | 169200–169231 | 44/96 (14 / 14 / 16) | M141, then M144 |
| S4H | 169300–169331 | 37/96 (16 / 10 / 11) | M141, then M144 |
| S4N | 168000–168031 | 77/96 (26 / 23 / 28) | M140, then M144 |
| S3L | 180200–180231 | 17/96 (8 / 3 / 6) | M142, then M144 |

Pipelines 175990 (S4N) and 175991 (S3L), step 0 only, from the scanned block 175990–175999. No dev seed, no sealed seed. The queue is
M144 CP1's, so every shard holds the same rows, lineages and seeds as the REF's shard.

## Criteria (brief, verbatim; fixed before any counted episode)

Value = cap if cleared else alive frames; D = ARM − REF genuine clears; R = the mean over the four rows of the mean-value ratio.

- **SUPPORTED** iff D ≥ **+20** of 384 AND R ≥ **1.04** AND every reported clear genuine AND the lowest-seed ARM clear of each row
  with a clear replays digest-equal.
- **FALSIFIED** iff D ≤ 0 OR R < 1.00. Else INDETERMINATE.
- **Row claims** (separate): new holder iff row D ≥ +10 of 96 AND ratio ≥ 1.03; old holder stays iff D ≤ −10; else tied. A row win
  without the pooled SUPPORTED needs its own recheck.

**Consequence, fixed now:** M145 decides the base. SUPPORTED → SHORT-143 is the base of the next training task. Otherwise LATEH-125
stays the base, whatever M143's CP2 says; CP2 decides only H143.

**Power** (supervisor simulation on D alone, shared seed effects): no effect → D ≥ +20 in ≈ 7 %; clear odds × 1.5 → ≈ 68 %; × 2 →
≈ 97 %.

**Report:** per lineage clears and deaths; seed-paired counts per row; Bombs rule / learned; stock empty at death; life losses before /
after frame 10,000 and a seed-cluster bootstrap interval of D (report only).

**Budget:** ≤ 6M decisions, hard 8M. 12 shards of 32 episodes, stop 640,480 each = the shard's own worst case; jobs ≤ 330 min. An
episode cut by a stop makes the task INCOMPLETE, never silently shorter. A runner job that fails before any episode may be relaunched
unchanged from a separate spec, disclosed. An episode whose process crashes (no record written) is re-run once, unchanged, and
disclosed; a second crash counts as not cleared, value = the alive frames reached (0 if no record gives them) (the supervisor's M144 rule of 2026-12-16 03:36 SGT,
taken over here before any episode).

**Limits (disclosed in advance).** H145 was formed after seeing M143 CP1 val. The REF outcomes are known, and REF passed its own CP1 on
these seeds, which favours REF. 32 seeds per row are shared by 3 lineages. Runner CPUs differ between REF and ARM (pinned math env).
Four row claims: a lone row win can be chance.

## Step 0 checks — PASS (92,123 decisions ≤ 200,000; local 2 cores, pinned math env; library 4b82130e…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and the six model gates OK.
- Committed REF recount, all 96 episodes per row present, every clear genuine: S3H 44, S4H 37, S4N 77, S3L 17 = brief.
- Pipeline block 175990–175999 free (90,428 seed integers scanned, 0 hits). Every committed file that holds one of the reused REF seeds
  under a seed-named key belongs, by name, to the task that first played it (M140 / M141 / M142) or to M144; nothing else.
- Identities exact on every field (20 each, incl. the comb record): ARM S3H 48600 / 174300 vs M143 CP1 SHORT; REF S4H 48600 / 169300
  vs M144 CP1.
- SHORT pipelines on the two rows it had never played (S4N 175990, S3L 175991, lineage 48600; stage and difficulty right at every step)
  and their open-loop replays, both digest-equal. Both episodes are genuine clears; they are plumbing and are not counted.

## Preregistration

Ledger event "M145 preregistration" (criteria above), committed and pushed before any counted episode and before any M143 CP2 output was
read. Specs: m145-cp1-20261216-a … -d (shards 0–11, one job_id). Read before it: the committed REF numbers in the table, M143 CP1
(other seeds) and the single check episodes above.

## Result — H145 **SUPPORTED** (final; review_required)

Fan-out runs **49636629864 / 49636639957 / 49636650213 / 49636662035** (12 shards, 59.8–131.1 min); 384/384 episodes, rc 0, nothing cut,
no crash, no relaunch; **5,244,320 decisions**. `collect` → `cp1.json`; `recompute` reproduced; a separate raw recount (no driver import) gives
the same clears, means, D and R. All 201 ARM clears genuine; stage and difficulty right at every step; the lowest-seed ARM clear of every
row replays digest-equal (S3H 169201 / 48500, S4H 169300 / 48600, S4N 168000 / 48500, S3L 180201 / 48500; 65,755 decisions).

**D = +26** (bar +20; 201 vs 175 of 384) and **R = 1.0477** (bar 1.04).

| Row | REF (LATEH-125) clears of 96 (48500 / 48600 / 48700) | ARM (SHORT-143) clears | D | Mean value REF → ARM (ratio) | Seed-paired ARM-only / REF-only (sign p) | Deaths REF → ARM | Row claim |
|---|---|---|---|---|---|---|---|
| S3H | 44 (14 / 14 / 16) | 51 (17 / 20 / 14) | +7 | 14,490.5 → 15,027.8 (1.037) | 29 / 22 (0.40) | 229 → 221 | tied |
| S4H | 37 (16 / 10 / 11) | 39 (16 / 12 / 11) | +2 | 15,261.6 → 15,187.0 (0.995) | 26 / 24 (0.89) | 237 → 236 | tied |
| S4N | 77 (26 / 23 / 28) | 79 (28 / 23 / 28) | +2 | 18,810.7 → 18,768.2 (0.998) | 14 / 12 (0.85) | 132 → 132 | tied |
| **S3L** | 17 (8 / 3 / 6) | **32** (12 / 14 / 6) | **+15** | 10,888.8 → 12,640.5 (1.161) | 27 / 12 (0.024) | 270 → 252 | **SHORT-143 holds** |
| All four | 175 (64 / 50 / 61) | 201 (73 / 69 / 59) | +26 | R 1.0477 | 96 / 70 (0.052) | 868 → 841 | |

**How strong is it?** Both bars are met, but not by much, and the gain is narrow:
- **Most of it is Stage 3 Lunatic**, a row the added phases never trained (they were S3H, S5E, S4H, S6E). Without S3L (post hoc) D is +11 of 288 and R is
  1.010: Stage 4 does not move, S3H gains 7 clears.
- **Most of it is lineage 48600** (+19 of +26; 48500 +9, 48700 −2). 48600 was LATEH-125's weakest lineage on these rows.
- The seed-cluster bootstrap 95 % interval of D (report only) is **0 to +52**; the pooled sign test is p ≈ 0.052 (post hoc).
- So: plain extra training still helps on average, mainly by lifting the weak lineage on Stage 3; it is not shown to help Stage 4.

**Consequence.** The preregistration says SUPPORTED → SHORT-143 is the base of the next training task. While these shards were playing and
before any outcome was read, the supervisor replaced that rule (Cycle 105, brief 20261216-b): M146 trains from LATEH-125 whatever M145 says, and
SHORT-143 serves as its matched comparison arm. M145 therefore decides only which model holds its own four rows: SHORT-143 holds S3L, the other three
are tied. The criteria and the verdict are unaffected.

Report only, REF → ARM:

| Row | Life losses per 10k decisions before / after frame 10,000 | Stock empty at the life loss | Confirmed Bombs rule / learned / both | Shield override rate |
|---|---|---|---|---|
| S3H | 2.19 / 1.18 → 2.24 / 0.83 | 194/470 → 184/462 | 78 / 376 / 18 → 104 / 332 / 14 | 5.1 → 4.7 % |
| S4H | 1.24 / 2.96 → 1.36 / 2.66 | 190/486 → 150/478 | 118 / 307 / 5 → 135 / 224 / 8 | 4.7 → 4.4 % |
| S4N | 0.64 / 1.33 → 0.77 / 1.16 | 60/284 → 52/286 | 115 / 161 / 1 → 118 / 140 / 0 | 4.4 → 4.3 % |
| S3L | 3.04 / 1.54 → 2.73 / 1.20 | 212/554 → 230/522 | 100 / 379 / 9 → 113 / 377 / 16 | 5.6 → 5.2 % |

**Limits.** As preregistered: H145 was formed after seeing M143 CP1 val; the REF outcomes were known; 32 seeds per row shared by 3 lineages; runner CPUs
differ between the arms. One of four row claims fired; S3L's p ≈ 0.024 is not corrected for four rows. The pooled SUPPORTED means it needs no separate recheck by
the brief, but a new-seed check would be cheap insurance before a milestone rests on it.

**Used:** 5,402,198 decisions (checks 92,123 + 5,244,320 + replays 65,755) of 6M.
