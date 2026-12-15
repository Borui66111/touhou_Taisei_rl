# M144 — Does LATEH-125 move the rest of the hard frontier? (lane B, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261215-d.md`, lane B (supervisor Cycle 102). LONG, run 1 of ≤ 2. Driver
`research/rsi/m144_frontier_map.py` (thin wrapper over the pinned `m139_hard_eval.py` 3d64f190 and `fresh_eval_common.py` bd8d40e5),
tests `test_m144_frontier_map.py` (16).

**Why.** LATEH-125 (M139) has been measured only on S3H, S4H, S5E and S6E, on val and on the much-reused dev seeds. Fresh-seed
episodes of the current holders are already committed for six hard rows, so most of the test needs only the ARM half.

**H144:** LATEH-125 in the M121 ARM stack clears more than the current holder across the hard rows, on seeds that played no part
in making or choosing it.

## Design

**ARM** = LATEH-125 in the M121 ARM stack, exactly M139's ARM child (model gate: M139's committed sha and T-20261128-456).
**REF** = the current holder of the row. 3 lineages (48500 / 48600 / 48700) × 32 seeds = 96 episodes per arm and row;
deterministic, wall mask on, Bombs allowed, 20k cap (S5N 30k); difficulty and stage checked at every step.

| Row | Holder (REF) | Seeds | REF genuine clears | REF source |
|---|---|---|---|---|
| S3H | M121 stack (LATE-107) | 169200–169231 | 33/96 | committed, M141 CP2 |
| S4H | M121 stack | 169300–169331 | 27/96 | committed, M141 CP2 |
| S4N | M121 stack | 168000–168031 | 71/96 | committed, M140 |
| S3L | M121 stack | 180200–180231 | 11/96 | committed, M142 |
| S4L | B89-COMBO | 180100–180131 | 18/96 | committed, M142 |
| S2L | B89-COMBO | 180000–180031 | 8/96 | committed, M142 |
| S2H | B89-COMBO | **181000–181031 (new)** | played here at CP2 | this task |
| S5N (30k, probe) | none (0/24 val for both stacks, M136) | **181100–181115 (new)** | — | ARM only, 48 episodes |

Pipelines 181990–181995 (step 0 only). The ARM plays the committed REF seeds on purpose (paired). No dev seed outside the two
step-0 identity re-runs; no sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted episode)

Value = cap if cleared else alive frames. D = ARM − REF genuine clears. R = the mean over the rows of (ARM mean value / REF mean
value).

**CP1** (S3H, S4H, S4N, S3L; ARM only, 384 episodes).
- **PASS → self-continue to CP2:** D ≥ **+16** of 384 AND R ≥ **1.04** AND every reported clear genuine.
- **FALSIFIED (final):** D ≤ 0 OR R < 1.00.
- Else borderline → END, wake the supervisor. (Both bars met with a non-genuine clear = integrity stop → END, wake.)

**CP2** (S4L, S2L ARM; S2H ARM + REF; S5N ARM; 432 episodes) **= final.** Over the seven rows with a REF (672 pairs, CP1 rows
included):
- **SUPPORTED** iff D ≥ **+34** AND R ≥ **1.05** AND every clear genuine AND the lowest-seed ARM clear of each row with a clear
  (S5N included) replays digest-equal.
- **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
- **Row claims (separate):** the ARM becomes the row's holder iff D ≥ **+10** of 96 AND row value ratio ≥ 1.03; the old holder
  stays iff D ≤ −10; otherwise tied. **S5N first capability** iff ≥ **3/48** genuine clears.

**Power** (supervisor simulation): no effect → CP1 pass ≈ 9 %, D ≥ +34 ≈ 1 %, a single row ≥ +10 ≈ 1–7 %; clear odds × 1.5 →
CP1 ≈ 83 %, final ≈ 75 %; odds × 2 → ≈ 99 %.

**Report:** per lineage clears and deaths; seed-paired counts per row; Bombs rule / learned; stock empty at the life loss; life
losses before / after frame 10,000; for S5N the furthest boss phase; a seed-cluster bootstrap interval for D (report only).

**Budget:** ≤ 12M decisions, hard 15M. 12 shards per checkpoint (CP1 32 episodes each; CP2 32 + 4 S5N), an even mix of rows and
lineages in each. Every shard's stop = that shard's own worst case (CP1 640,480; CP2 ≤ 760,540, lower if the budget share is);
jobs ≤ 330 min. An episode cut by a stop would make the checkpoint INCOMPLETE, never silently shorter.

**Limits (disclosed in advance).** On S4L, S2L and S2H the ARM changes both the model and the stack, so a win is a stack win, not
an ablation. The S4N holder was picked on the same M140 seeds (this favours REF). With seven row claims, about one in four
no-effect runs would show at least one false "new holder": a row win without the pooled SUPPORTED needs its own recheck. 96
episodes per row share 32 seeds across 3 lineages. REF and ARM ran on different runner CPUs (pinned math env). M139 itself is
waiting for audit 28.

**Fallback:** FALSIFIED → LATEH-125 stays the holder only on S3H / S4H / S5E; the next lane-B task is a diagnosis of the Lunatic
deaths.

## Step 0 checks — PASS (196,492 decisions ≤ 350,000; local 2 cores, pinned math env; library 3facd33a…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and the six model gates OK (LATEH-125 shas = T-20261128-456; B89 = M112's gate).
- Committed REF recount, all 96 episodes per row present, every clear genuine: S3H 33, S4H 27, S4N 71, S3L 11, S4L 18, S2L 8 = brief.
- Seed block 181000–181999 free (86,450 seed integers, 0 ledger hits). Every committed file that holds one of the reused REF
  seeds under a seed-named key belongs to the task that played it (M140 / M141 / M142), nothing else.
- Identities exact on every field (20 each): ARM S3H 48600 / 42152 vs M139 CP2 (incl. the comb record); B89-COMBO S2H 48600 /
  42152 vs M136 CP2 (no fork record).
- ARM pipelines on the six row × stack pairs never run before (S4N, S2H, S2L, S3L, S4L, S5N; stage and difficulty right at every
  step) and their six open-loop replays, all digest-equal. These single episodes are plumbing and are not counted.

## Preregistration

**T-20261128-467** (criteria above; committed and pushed before any counted episode). Specs: m144-cp1-20261216-a … -d (shards 0–11, one
job_id). Read before the preregistration: the committed REF numbers in the table and the single pipeline episodes above.
