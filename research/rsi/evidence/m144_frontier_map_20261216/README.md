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

## CP1 — PASS → self-continue to CP2

Fan-out runs **49585901337 / 49585927834 / 49585948037 / 49585971240** (12 shards, 61.4–101.9 min); 384/384 rc 0, nothing cut,
**5,151,434 decisions**. `collect` → `cp1.json`; `recompute` reproduced; a separate raw recount (no driver import) gives the same
clears, means and D / R. All 175 ARM clears genuine. Measurement **T-20261128-468**.

**D = +33** (bar +16; 175 vs 142 of 384) and **R = 1.0683** (bar 1.04).

| Row | REF clears of 96 (48500 / 48600 / 48700) | ARM clears | D | Mean value REF → ARM (ratio) | Seed-paired ARM-only / REF-only | Deaths REF → ARM |
|---|---|---|---|---|---|---|
| S3H | 33 (6 / 14 / 13) | **44** (14 / 14 / 16) | +11 | 13,128.6 → 14,490.5 (1.104) | 25 / 14 | 246 → 229 |
| S4H | 27 (3 / 13 / 11) | **37** (16 / 10 / 11) | +10 | 14,297.7 → 15,261.6 (1.067) | 27 / 17 | 257 → 237 |
| S4N | 71 (21 / 28 / 22) | **77** (26 / 23 / 28) | +6 | 18,425.9 → 18,810.7 (1.021) | 22 / 16 | 168 → 132 |
| S3L | 11 (6 / 0 / 5) | **17** (8 / 3 / 6) | +6 | 10,071.1 → 10,888.8 (1.081) | 16 / 10 | 276 → 270 |

Row claims are decided at CP2 only. Report only: seed-cluster bootstrap 95 % interval of D = +9 to +57. Much of the gain comes
from lineage 48500 (64 vs 36 clears over the four rows; 48600 50 vs 55; 48700 61 vs 51): 48600 does not gain.

Report only, REF → ARM. Life losses per 10k decisions before / after frame 10,000: S3H 2.37 / 1.71 → 2.19 / 1.18; S4H 1.43 / 3.51 →
1.24 / 2.96; S4N 0.71 / 1.64 → 0.64 / 1.33; S3L 3.06 / 2.71 → 3.04 / 1.54. Stock empty at the life loss: S3H 106/252 → 97/235, S4H
107/259 → 95/243, S4N 62/168 → 30/142, S3L 125/284 → 106/277. Confirmed Bombs rule + learned + both: S3H 96 + 359 + 3 → 78 + 376 +
18; S4H 151 + 299 + 2 → 118 + 307 + 5; S4N 121 + 201 + 2 → 115 + 161 + 1; S3L 134 + 351 + 10 → 100 + 379 + 9. Shield override rate
6.8 → 5.1 %, 5.6 → 4.7 %, 4.8 → 4.4 %, 7.7 → 5.6 %.

CP2 launch check: used 5,347,926; stop 760,540 per shard (its own worst case), projection 570,810; worst total 14,644,526 ≤ 15M.

## CP2 delivery — one crashed episode, ruled on before any CP2 outcome was read

Fan-out runs **49612207052 / 49612228053 / 49612251328 / 49612274743** and **49614489715** (unchanged relaunch of shard 11, whose first
job died in the apt step, packages.microsoft.com 403, before the simulator was built: 0 episodes; allowed by the
preregistration). An outcome-blind audit (`cp2_delivery_audit_blind.json`: manifests, return codes, file names and decision
totals only) finds **431 of 432 episodes** delivered, nothing cut, nothing twice.

**The missing one:** shard 8, S5N probe, ARM 48700, seed 181106: rc −4 after 13.6 s. Taisei's own resource loader hit
`resource/resource.c:931: assertion !thread_current_is_main() failed` while Stage 5 was loading; no episode record was written. It is
a thread race, the only non-zero return code among 4,228 runner episodes checked in the M13x / M14x budgets. The preregistration
does not name this case. **Ruling** (supervisor, brief `claude/taisei-rsi-worker-brief-20261216.md`, lane B): re-run exactly that
episode once, unchanged; if it completes, use it and disclose the crash; if it crashes again, count it as not cleared; never drop or
replace the seed. S5N is not part of D or R. Recorded as **T-20261128-470**, pushed before the re-run and before any CP2 outcome was read.

## CP2 (= final) — H144 INDETERMINATE: more clears, but the value bar is missed

The re-run of the crashed episode completed (local, rc 0, 17,438 decisions; `crash_rerun/`) and is used. `collect` → `cp2.json`, `recompute`
reproduced for both checkpoints; a separate raw recount (no driver import) gives the same clears, means, D and R. All reported
clears genuine. The lowest-seed ARM clears of all eight rows replay digest-equal (126,488 decisions). Measurement **T-20261128-472**, result
**T-20261128-473**.

**Pooled, seven rows, 672 pairs: D = +38 (bar +34, met; 242 vs 204) and R = 1.0110 (bar 1.05, missed) → INDETERMINATE.**

| Row | Holder (REF) | REF clears of 96 (48500 / 48600 / 48700) | ARM clears | D | Value ratio | Seed-paired ARM-only / REF-only | Row claim |
|---|---|---|---|---|---|---|---|
| S3H | M121 stack | 33 (6 / 14 / 13) | **44** (14 / 14 / 16) | **+11** | 1.104 | 25 / 14 | **ARM holds** |
| S4H | M121 stack | 27 (3 / 13 / 11) | **37** (16 / 10 / 11) | **+10** (exactly at the bar) | 1.067 | 27 / 17 | **ARM holds** |
| S4N | M121 stack | 71 (21 / 28 / 22) | 77 (26 / 23 / 28) | +6 | 1.021 | 22 / 16 | tied |
| S3L | M121 stack | 11 (6 / 0 / 5) | 17 (8 / 3 / 6) | +6 | 1.081 | 16 / 10 | tied |
| S4L | B89-COMBO | 18 (0 / 7 / 11) | 20 (8 / 1 / 11) | +2 | 1.007 | 17 / 15 | tied |
| S2L | B89-COMBO | 8 (1 / 5 / 2) | 7 (1 / 3 / 3) | −1 | **0.790** | 7 / 8 | tied |
| S2H | B89-COMBO | 36 (4 / 18 / 14) | 40 (5 / 14 / 21) | +4 | 1.007 | 25 / 21 | tied |

**S5N (30k probe): 7/48 genuine clears (0 / 4 / 3), bar 3 → first capability SUPPORTED.** The re-run episode (48700 / 181106) is one of the
seven: counting it as not cleared gives 6/48, so the claim does not depend on it. Mean value 14,712; 141 deaths. Furthest boss
phase (episodes): 6 in 14, 5 in 13, 4 in 1, 3 in 2, 2 in 7, 1 in 9, no boss 2.

**Reading.**
- LATEH-125 helps where its own stack was already the holder (S3H, S4H, S4N, S3L: +33 of 384). Against B89-COMBO it adds almost
  nothing (S4L, S2L, S2H: +5 of 288).
- **S2L gets worse in survival**: mean value 7,836 vs 9,919, lower in all three lineages. The ARM loses 169 lives outside a boss
  fight (REF 86), 14 of 96 episodes never reach a boss (REF 1), and it confirms 137 Bombs (REF 270). The cause is not tested here.
- S2L is not the only reason R misses: without it the mean over the other six rows is 1.048, still below 1.05 (post hoc).
- The gain is uneven by lineage: 48500 78 vs 41 clears over the seven rows, 48700 96 vs 78, **48600 68 vs 85**.
- The S3H and S4H row claims come without the pooled SUPPORTED, so by the preregistration they need their own recheck. M139's dev
  result on the same two rows is separate evidence in the same direction.

Report only: seed-cluster bootstrap 95 % interval of D +8 to +68; seed-paired clears 139 vs 101 over the seven rows. Deaths REF → ARM:
S4L 278 → 270, S2L 277 → 277, S2H 238 → 234. Life losses per 10k decisions before / after frame 10,000: S4L 1.87 / 3.60 → 1.78 /
3.62; S2L 2.89 / 3.77 → 3.82 / 3.63; S2H 2.07 / 2.07 → 2.09 / 2.12; S5N ARM 1.96 / 3.50. Confirmed Bombs rule + learned + both: S4L 70 +
467 + 4 → 147 + 369 + 3; S2L 33 + 235 + 2 → 15 + 118 + 4; S2H 26 + 152 + 1 → 25 + 122 + 1; S5N ARM 139 + 95 + 23. Stock empty at the life
loss: S4L 121/280 → 130/271; S2L 36/277 → 14/277; S2H 22/238 → 6/234; S5N ARM 62/151.

**Decisions M144: 10,339,818** (checks 196,492 + CP1 5,151,434 + CP2 4,847,966, which charges the crashed attempt at its worst case
30,015, + re-run 17,438 + replays 126,488) ≤ 12M. One worker run. No dev episode beyond the two identity re-runs; no sealed seed.
