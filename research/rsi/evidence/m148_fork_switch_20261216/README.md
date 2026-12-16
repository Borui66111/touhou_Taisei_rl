# M148 — On which stages should the comb fork be off? (lane A, eval only, single run)

Brief `claude/taisei-rsi-worker-brief-20261216-c.md`, lane A 2 (supervisor Cycle 106). Driver `research/rsi/m148_fork_switch.py` (thin
wrapper over the pinned `m144_frontier_map.py` 8c1314b1), tests `test_m148_fork_switch.py` (9).

**Why.** M147 points to the fork, not the model, as what costs Stage 2 Lunatic, and the same model was better without it on all three rows.
M123 saw the fork cost B89-COMBO clears on S4N. The fork was built for Stages 5 and 6. A per-stage switch would be a free gain for every
later model.

**H148:** with SHORT-143, the plain stack (v1 fork; **NOFORK**) clears more than the M121 ARM stack (**COMB**) on Stages 2 and 4.

## Design

SHORT-143 plays both arms, three lineages (48500 / 48600 / 48700). COMB = M139's ARM child (the M121 ARM stack). NOFORK = M147's child (the same
sequence without `m121.install_comb`) with only the model swapped. Bombs allowed, deterministic, wall mask on, 20k cap.

| Part | Row | Seeds | COMB clears | Played here |
|---|---|---|---|---|
| Primary | S4H | 169300–169331 | 39/96 (M145, committed) | NOFORK |
| Primary | S4N | 168000–168031 | 79/96 (M145, committed) | NOFORK |
| Primary | S2L | 175000–175023 (new) | — | both arms |
| Primary | S2H | 175100–175123 (new) | — | both arms |
| Primary | S4L | 175200–175223 (new) | — | both arms |
| Secondary | S3H | 169200–169231 | 51/96 (M145, committed) | NOFORK |
| Secondary | S3L | 180200–180231 | 32/96 (M145, committed) | NOFORK |

Primary 408 pairs, secondary 192 pairs, 816 episodes played. Pipelines 175900–175902. No dev seed, no sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted episode)

Value = cap if cleared else alive frames. D = NOFORK − COMB genuine clears. R = mean of the five primary row ratios of mean value.

- **SUPPORTED** iff D ≥ **+18** of 408 AND R ≥ **1.02** AND every clear genuine AND the lowest-seed NOFORK clear of each row with a clear
  replays digest-equal. **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
- **Stage 3 claim (separate):** fork off on Stage 3 iff D ≥ **+12** of 192 AND R ≥ **1.03** (with the same two integrity conditions on the Stage 3
  rows); otherwise it stays on.
- **Consequence, fixed now:** SUPPORTED → the standard stack has the fork **off on Stages 2 and 4** (and on Stage 3 iff its own claim holds), on for
  Stages 5 and 6. Otherwise the M121 stack stays everywhere. M146 is not affected.

**Power** (supervisor simulation): no effect → D ≥ +18 in ≈ 5 %; odds × 1.25 → 36 %; × 1.5 → 74 %; × 2 → 99 %.

**Report:** Stage 2 and Stage 4 apart, and the new-seed rows apart; life losses outside boss fights; override rate with and without the fork;
which half of the fork triggers the overrides that NOFORK does not make. The last one comes from the COMB episodes' fork records, which
count on the same states the overrides of the plain v1 guard, of fork2 alone (accelerating-bullet paths) and of the full comb fork. The
second half (comb − fork2) holds the telegraphs AND the exported constant-velocity paths that the union keeps next to fork2's; it is split
by whether the episode ever showed a telegraph.

**Budget:** ≤ 12M decisions, hard 14M; 18 shards of 45–46 episodes, stop 765,816 each = the equal share of the hard budget (below the own worst
case of ≈ 0.9M; the projection from the committed means is ≤ 0.59M per shard). Jobs ≤ 330 min. An episode cut by a stop makes the task
INCOMPLETE, never silently shorter. A runner job that fails before any counted episode may be relaunched unchanged, disclosed. A crashed
episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).

**Limits (disclosed in advance).** The COMB outcomes on four rows are known; H148 was formed after M147 (which shares no seed with the three new
rows); seeds shared by three lineages; one model family.

## Step 0 checks — PASS (75,205 decisions ≤ 200,000; local 2 cores, pinned math env; library 0a1eba21…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and the seven model gates OK; M145 and M147 evidence manifests OK.
- COMB recount from the committed M145 files, 96 episodes per row, every clear genuine: S4H 39, S4N 79, S3H 51, S3L 32 = brief.
- Seed blocks 175000–175023, 175100–175123, 175200–175223, 175900–175909 free (95,894 seed integers scanned, 0 hits). M149 (same lane, same brief)
  names this range only as reserved, so its own ledger events are excused like this task's. Every committed file that holds one of the reused
  seeds belongs, by name, to the tasks that play them by design.
- Identities exact on every field: COMB S4N 48600 / 168000 vs the committed M145 episode; NOFORK S2L 48600 / 180000 (LATEH-125) vs the committed M147
  episode, no fork record on either side.
- NOFORK pipelines, lineage 48600: S2L 175900, S3H 175901, S4H 175902 (stage and difficulty right at every step) and their open-loop replays, all
  digest-equal. Plumbing only, never counted.

## Preregistration

Ledger event **T-20261128-483** ("M148 preregistration", criteria above), committed and pushed before any counted episode. Specs: m148-cp1-20261216-a … -f (shards
0–17, one job_id). Read before it: the committed COMB numbers in the table, M147's result (LATEH-125) and the single check episodes above. No M146 outcome
was read.

## Result — H148 **FALSIFIED** (final; review_required): the fork stays on, on every stage

Fan-out runs **49693308109** (shards 0–2), **49696998970 / 49697006400 / 49697013723 / 49697019747 / 49697026200** (3–17); 816/816 episodes, rc 0, nothing cut, no
crash, no relaunch, 40.7–66.1 min per shard; **10,129,180 decisions**. `collect` → `cp1.json`; `recompute` reproduced; a separate raw recount (no driver
import) gives the same clears, means, D and R. Every clear genuine in both arms; stage and difficulty right at every step; the lowest-seed NOFORK clear of
all seven rows replays digest-equal (111,858 decisions).

**Primary: D = −35 of 408** (NOFORK 181 vs COMB 216; bar +18) **and R = 0.9508** (bar 1.02). Both falsification conditions hold (D ≤ 0; R < 1.00).
**Stage 3 claim: FORK_STAYS_ON.** D = −28 of 192 (55 vs 83; bar +12), R = 0.8716 (bar 1.03).
**Consequence (as preregistered):** the M121 stack stays everywhere, so M149 CP2 plays both arms in the M121 ARM stack.

| Row | Pairs | COMB clears (48500 / 48600 / 48700) | NOFORK clears | D | Mean value COMB → NOFORK (ratio) | Seed-paired NOFORK-only / COMB-only (sign p) | Deaths |
|---|---|---|---|---|---|---|---|
| S4H | 96 | 39 (16 / 12 / 11) | 38 (21 / 12 / 5) | −1 | 15,187.0 → 14,559.8 (0.959) | 23 / 24 (1.00) | 236 → 241 |
| S4N | 96 | 79 (28 / 23 / 28) | 75 (25 / 26 / 24) | −4 | 18,768.2 → 18,654.9 (0.994) | 14 / 18 (0.60) | 132 → 151 |
| **S2L** (new seeds) | 72 | 29 (14 / 7 / 8) | 11 (6 / 1 / 4) | **−18** | 12,781.3 → 10,191.8 (0.797) | 6 / 24 (0.001) | 176 → 204 |
| S2H (new seeds) | 72 | 42 (16 / 13 / 13) | 40 (17 / 15 / 8) | −2 | 15,423.7 → 15,752.9 (1.021) | 13 / 15 (0.85) | 149 → 155 |
| S4L (new seeds) | 72 | 27 (10 / 10 / 7) | 17 (10 / 4 / 3) | −10 | 14,229.6 → 13,979.4 (0.982) | 10 / 20 (0.10) | 192 → 201 |
| **Primary** | 408 | 216 | 181 | **−35** | R 0.9508 | 66 / 101 (0.008) | 885 → 952 |
| S3H | 96 | 51 (17 / 20 / 14) | 38 (12 / 15 / 11) | −13 | 15,027.8 → 13,403.1 (0.892) | 17 / 30 (0.08) | 221 → 240 |
| S3L | 96 | 32 (12 / 14 / 6) | 17 (8 / 5 / 4) | −15 | 12,640.5 → 10,760.6 (0.851) | 11 / 26 (0.02) | 252 → 269 |
| **Stage 3** | 192 | 83 | 55 | **−28** | R 0.8716 | 28 / 56 (0.003) | 473 → 509 |

Seed-cluster bootstrap 95 % interval of D (report only): primary −59 to −11, Stage 3 −47 to −9.

**Parts (report only).** Stage 2 alone D −20 of 144, R 0.909; Stage 4 alone D −15 of 264, R 0.978; the new-seed rows D −30 of 216, R 0.934; the committed-seed primary
rows D −5 of 192, R 0.976. No part favours NOFORK.

**This disagrees with M147, and I cannot explain it fully.** M147 (LATEH-125, S2L seeds 180000–180031) had NOFORK 17 vs COMB 7 of 96 on S2L; here (SHORT-143, seeds
175000–175023) it is 11 vs 29 of 72. NOFORK clears a similar share in both (18 % and 15 %); what changed is COMB, from 7 % to 40 %, up in all three lineages. Two things
differ at once, the model and the seeds, so this run cannot say which one moved it. Either way M147's "the fork costs Stage 2 Lunatic" does not carry over to the current
base model.

**Mechanism (report only).**

| Row | Life losses outside a boss fight COMB → NOFORK | Override rate COMB → NOFORK (own states) | On the COMB states: v1 / fork2 / full fork override rate | Extra overrides: accelerating half / other half | COMB episodes that ever show a telegraph |
|---|---|---|---|---|---|
| S2L | 73 → 88 | 4.9 → 3.9 % | 3.9 / 4.6 / 4.9 % | 5,735 / 2,643 | 0 of 72 |
| S2H | 49 → 58 | 4.0 → 3.2 % | 3.0 / 3.7 / 4.0 % | 6,124 / 2,497 | 0 of 72 |
| S4H | 54 → 66 | 4.4 → 3.8 % | 3.5 / 3.7 / 4.4 % | 2,714 / 9,973 | 96 of 96 |
| S4N | 33 → 33 | 4.3 → 3.5 % | 3.4 / 3.6 / 4.3 % | 3,229 / 9,634 | 96 of 96 |
| S4L | 77 → 62 | 5.5 → 4.6 % | 4.6 / 4.7 / 5.5 % | 1,526 / 7,508 | 72 of 72 |
| S3H | 115 → 122 | 4.7 → 3.3 % | 3.3 / 3.8 / 4.7 % | 6,562 / 10,926 | 63 of 96 |
| S3L | 140 → 136 | 5.2 → 3.8 % | 3.8 / 4.3 / 5.2 % | 5,012 / 9,778 | 47 of 96 |

"Accelerating half" = fork2 − v1 (accelerating-bullet paths). "Other half" = full fork − fork2 (telegraphs plus the exported constant-velocity paths). **Stage 2 never shows a
telegraph**, so the extra overrides there come from bullet paths only, mostly the accelerating ones. On Stage 4 the other half dominates. These are net counts on the states
COMB visited; they say what the fork does, not which override saved a life.

**Limits.** As preregistered. H148 was motivated by M147 and went the other way, so the sign of the fork effect is not stable across (model, seeds) pairs: the claim is for
SHORT-143 only, and a later base model may need its own check. Runner CPUs differ between arms on the four committed rows.

**Used:** 10,316,243 decisions (checks 75,205 + 10,129,180 + replays 111,858) of 12M.
