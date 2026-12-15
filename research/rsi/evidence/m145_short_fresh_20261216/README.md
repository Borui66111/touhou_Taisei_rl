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
