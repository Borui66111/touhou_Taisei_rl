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
