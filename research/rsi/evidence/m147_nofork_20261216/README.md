# M147 — Is it the fork or the model that loses Stage 2 Lunatic? (lane B, eval only, single run)

Brief `claude/taisei-rsi-worker-brief-20261216-b.md`, lane B 2 (supervisor Cycle 105). Driver `research/rsi/m147_nofork.py` (thin wrapper
over the pinned `m144_frontier_map.py` 8c1314b1), tests `test_m147_nofork.py` (8).

**Why.** On S2L / S4L / S2H, M144 changed two things at once, the model and the comb fork. Three of the four cells of the 2 × 2 exist for a
decision; the missing one is LATEH-125 **without** the comb fork, the stack it was trained in.

**H147:** LATEH-125 in the plain stack (v1 fork, exactly B89-COMBO's M112 child with only the model swapped; **NOFORK**) beats
B89-COMBO on S2L + S4L + S2H.

## Design

NOFORK only, 288 episodes, paired on the committed seeds, 3 lineages × 32 seeds per row, 20k cap. Nothing committed is re-played except
one step-0 identity.

| Row | Seeds | B89-COMBO (M142 / M144) | LATEH-125 + comb fork (M144 ARM) |
|---|---|---|---|
| S2L | 180000–180031 | 8/96 | 7/96 |
| S4L | 180100–180131 | 18/96 | 20/96 |
| S2H | 181000–181031 | 36/96 | 40/96 |

## Criteria (brief, verbatim in substance; fixed before any counted episode)

Value = cap if cleared else alive frames. D = NOFORK − B89 genuine clears. R = mean of the three row ratios of mean value.
- **SUPPORTED** iff D ≥ **+16** of 288 AND R ≥ **1.04** AND every clear genuine AND the lowest-seed clear of each row replays digest-equal.
- **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
- **Cause claim on S2L (separate; mean-value ratios):** *fork* iff NOFORK / ARM ≥ **1.15** AND NOFORK / B89 ≥ **0.92**; *model* iff
  NOFORK / ARM ≤ **1.08** AND NOFORK / B89 ≤ **0.90**; else *unresolved*.

**Power** (supervisor): no effect → D ≥ +16 in ≈ 4 %; odds × 1.5 → ≈ 49 %; × 2 → ≈ 91 %. Weak for small effects; the cause claim is the
main use. **Consequence:** *fork* → a per-stage fork switch becomes a candidate test; *model* → the Stage 2 phases of M146 are the right fix.

**Limits (disclosed in advance).** The comparators' outcomes are known; 32 seeds shared by 3 lineages; REF and NOFORK ran on different
runner CPUs (pinned math env).

**Budget:** ≤ 3.6M decisions, hard 4.5M. 6 shards of 48 episodes; the six worst cases (960,720 each) do not fit the hard budget together, so
each stop = min(own worst case, an equal share of the hard budget after step 0 and the replay reserve). An episode cut by a stop makes the
task INCOMPLETE, never silently shorter. Jobs ≤ 330 min. Relaunch and crash rules as M146.

## Step 0 checks — PASS (56,756 decisions ≤ 150,000; local 2 cores, pinned math env; library a919f67c…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and the six model gates OK. Committed recount, every clear genuine: B89-COMBO 8 / 18 / 36, LATEH-125 + comb fork 7 / 20 / 40 of 96.
- Pipeline seeds 183980–183985 free. Every committed file that holds one of the paired seeds under a seed-named key belongs to M142, M144
  or M146 (step 0), excused by name.
- B89 identity exact on every field vs M136 CP2 S2H 48600 / 42152.
- One NOFORK pipeline per row (48600; stage and difficulty right at every step; no fork record) and its open-loop replay, all digest-equal.
  Plumbing only, not counted.

## Preregistration

**T-20261128-476** @ b78f445b, pushed before any counted episode. Specs m147-cp1-20261216-a (shards 0–2) and -b (shards 3–5), one job_id.

## Result — H147 SUPPORTED; the S2L cause claim is *fork*

Runs **49649878417** (shards 0–2) and **49659444272** (shards 3–5), 27.7–36.7 min per shard; 288/288 rc 0, nothing cut; 3,293,633
decisions. `collect` → `cp1.json`; `recompute` reproduced; a separate raw recount (no driver import) gives the same clears, means, D and
R. All 88 reported clears genuine. The lowest-seed clear of each row replays digest-equal (3/3, 46,286 decisions). Result **T-20261128-478**.

**D = +26 of 288 (bar +16; 88 vs 62) and R = 1.0427 (bar 1.04, met narrowly).**

| Row | B89-COMBO clears of 96 (48500 / 48600 / 48700) | NOFORK clears | D | Mean value B89 → NOFORK (ratio) | Seed-paired NOFORK-only / B89-only | LATEH-125 + comb fork: clears, NOFORK value ratio to it |
|---|---|---|---|---|---|---|
| S2L | 8 (1 / 5 / 2) | **17** (5 / 4 / 8) | +9 | 9,919.3 → 10,001.6 (1.008) | 15 / 6 | 7, **1.276** |
| S4L | 18 (0 / 7 / 11) | **24** (8 / 2 / 14) | +6 | 13,059.7 → 13,881.6 (1.063) | 20 / 14 | 20, 1.055 |
| S2H | 36 (4 / 18 / 14) | **47** (10 / 16 / 21) | +11 | 13,816.0 → 14,601.4 (1.057) | 28 / 17 | 40, 1.050 |

**Cause claim on S2L: fork.** NOFORK / (LATEH-125 + comb fork) = 1.276 (bar ≥ 1.15) and NOFORK / B89 = 1.008 (bar ≥ 0.92). Taking the comb
fork away gives back the whole value gap that M144 found on S2L.

**Reading.**
- On these three rows the same model does better without the comb fork: 88 vs 67 clears, and the higher mean value on every row. That
  comparison was not a preregistered test; only the S2L ratio was.
- The fork is not the whole story on Stage 2 Lunatic. Life losses outside a boss fight: B89 86, with the comb fork 169, NOFORK 133.
  Episodes that never reach a boss: 1 / 14 / 8. Confirmed Bombs: 270 / 137 / 150. So the model still loses more lives before the boss
  than B89-COMBO does; it makes up for it later (losses per 10k decisions after frame 10,000: 3.77 → 2.36).
- Uneven by lineage: clears over the three rows 48500 23 vs 5, 48700 43 vs 27, **48600 22 vs 30** (worse).

**Limits.** The comparators' outcomes were known when the task was written, and these rows were picked because of them. The seeds are the
same as in M142 / M144, so this is not a fresh-seed result. 96 episodes per row share 32 seeds. R passes by 0.003. Report only: seed-cluster
bootstrap 95 % interval of D +10 to +42.

**Decisions M147: 3,396,675** (checks 56,756 + CP1 3,293,633 + replays 46,286) ≤ 3.6M. One run.
