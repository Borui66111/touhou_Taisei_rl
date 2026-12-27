# M182 — a cheap refit on whole late-stage games, with labels that see moving lasers (LONG, lane B, run 1 of ≤ 4)

Brief `claude/taisei-rsi-worker-brief-20261221-b.md`, lane B item 3 (supervisor Cycle 142). **Base = LATE-251** (decided by M181, T-20261128-612).

**H182.** The policy alone fails late in Stages 5–6 and mostly to lasers. A supervised refit on its own complete late-stage games, with the safe set taken from the
moving-laser hit times, cuts those hits without new PPO.

**Evidence for:** the same safe-set loss as an offline refit cut hits by 30 % and took clears from 42 to 85 of 144 (M169 CP1), 101 v 53 of 240 on fresh seeds (M171).
**Evidence against:** the base has already been trained on this loss; M175's inputs alone gave −10 %; hits without any free move cannot be fixed this way.

## Design

* **Drivers:** `m182_late_refit.py` (data, G0, fits, G1), `m182_cp1_eval.py` (CP1, over the pinned `m174_cp2_eval.py`). No pinned file edited.
* **Data:** greedy games of the base alone to their natural end (M169's evaluation child with a read-only recorder), 30 training seeds per lineage, 90 different seeds:
  48500 187610–187639, 48600 187640–187669, 48700 187670–187699; in this order 5 S5E, 8 S5N, 5 S5H (cap 30,000), 8 S6E, 4 S6N (40,000). Recorded per decision: M175's 18
  moving-laser hit times (`new`), the 18 hit times the policy reads (`old`, static lasers), wall mask, alive, invulnerable, move, skill; sha256 of the 612 inputs.
  **Split by game:** every fourth game of a row is held out (23 fit, 7 held-out games per lineage).
* **Safe set S (M168):** allowed by the wall mask and first predicted hit none or later than 30 frames. **Counting** decision: alive, S not empty, some allowed move not in S.
* **The 612 inputs are not committed** (≈ 4 GB). The fit job replays the 90 games open loop from their committed actions; native digest, inputs, masks and hit times must equal
  the committed record. These replayed decisions count against the budget.
* **Fits** (runner, one job per lineage): M168's loop. Start = base + its Adam state, lr 1e-4, clip 0.5, 18,816 updates; loss = cross entropy to the label on 64 uniform rows +
  1.0 × L_safe on 64 counting rows. **Label = the shield's S30F answer on the played move** (M106's rule, as in every training phase of this recipe), from the arm's own hit times.
  * **MOVE:** S and label from `new`, + M175's zero-initialised input layer (630 inputs).
  * **STATIC** (attribution, offline only): the same rows and label-loss draws, S and label from `old`, no new input. The 64 safe-set rows use the same random stream, but from
    each arm's own counting rows (the two sets differ, so the rows cannot be identical).

## Gates and criteria (fixed before the first data game)

* **G0 (diagnosis, before any fit; rule of T-20261128-611).** The brief's first bar (≥ 40 % of late hits with an ignored free move) sat at the base rate M180 measured (38–45 % of
  windows without a hit); the supervisor replaced it before this preregistration. *Unsafe decision* = alive, moving-laser safe set not empty, played move outside it.
  **p_hit** = share of hits from decision 10,000 on with ≥ 1 unsafe decision among the last 30 alive decisions up to the hit. **p_base** = the same share over disjoint blocks of 30
  consecutive alive decisions from 10,000 on with no life loss in the block or in the 30 decisions after it, per row, weighted by the rows' share of the hits.
  **PASS iff p_hit ≥ 0.40 AND (p_hit − p_base) / (1 − p_base) ≥ 0.40**, lineages pooled; else stop, H182 FALSIFIED at G0, no fit. Report: static hit times, by killer, row and lineage,
  unsafe decisions per window (hit v base).
* **G1 (offline, read once, held-out games pooled):** counting decisions whose masked best move is not in the moving-laser safe set: **MOVE ≤ 0.75 × base from decision 10,000 on
  AND ≤ 1.05 × base before.** A miss → FALSIFIED at the gate; no other weight, size or arm.
* **CP1 (policy alone, MOVE v base, both played):** S4L 182680–182695 (20,000), S5N 182696–182711, S5H 182712–182727 (30,000), S6E 182728–182743 (40,000), 192 pairs.
  **SUPPORTED** iff D ≥ +15 AND R ≥ 1.05 AND no lineage below base − 3 AND every clear genuine AND the lowest-seed MOVE clear of each row with a clear replays equal.
  **FALSIFIED** iff D ≤ 0 or R ≤ 1.00. Else INDETERMINATE. Separate line: first Stage 6 clears by a policy alone **SHOWN** iff MOVE has ≥ 5 of 48 genuine S6E clears.
* **Budget:** soft 9M, hard 11M. Data ≤ 3 × 1,020,450 (own worst case), replays = the data's own count, CP1 12 shards with an equal share of what is left.
  My estimate is ≈ 9–9.5M, a little above the soft line, because of the replays.
* **Seeds:** 187610–187709 free. CP1's block is M179's never-played CP2 block, released by the supervisor: M179's own events are left out of its scan (listed by ID); no file and no
  other event names it (`checks/cp1_seed_scan.json`).

## Smoke (local, 187700, S5N, 48600; not counted as data)

**PASS, 32,782 decisions** (`checks/checks.json`; `validate_rebuilt_sim` PASS, torch 2.9.1, pinned math environment):

* stored 612 inputs = the policy's own inputs on every decision; the stored static hit times and moves = the pinned observer's record; swept inputs recomputed independently, 0 mismatches;
* open-loop replay: native digest, inputs (sha256), masks and hit times equal;
* the three base models equal their state, manifest and M181's sha.

**Disclosed:** while M181 played, this one seed was also played with SAFE-251 as a stand-in base to test the code (uncounted). G0's measure and a short fit were tried on that single game,
so its numbers (3 late or early hits, a base rate of 37 % of blocks from 10,000 on) were seen before this preregistration. No bar was set or changed by me from it.

## Data and G0 (2026-12-21) — **G0 PASS**

90 games (run 50809678195, three jobs rc 0, no cut, 1,690,040 decisions, longest job 2.3 h; `DATASET_CARD.json`): S5E 14 of 15 cleared, S5N 19 of 24, S5H 3 of 15, S6E 0 of 24, S6N 0 of 12;
435 hits, 261 of them from decision 10,000 on (142 by lasers).

| hits from 10,000 on | p_hit | p_base | corrected | bar |
|---|---|---|---|---|
| **moving-laser times (gate)** | **0.843** (220 of 261) | 0.283 (blocks 25,543) | **0.781** | 0.40 and 0.40 |
| static times (report) | 0.287 (75 of 261) | 0.104 | 0.204 | — |

`g0.json`; the separate raw recount gives the same counts. By lineage (corrected) 0.74 / 0.84 / 0.77; by row 0.58 (S5H) to 0.87 (S6E); by killer lasers 0.70 (111 of 142), projectiles
0.88 (85 of 93), swept-only 0.87, body 5 of 5. Unsafe decisions per window: 11.0 before a hit, 2.1 in a block without one. Before 10,000: 0.65.

**Reading (association only).** Most late hits follow several decisions in which the policy played a move that the final stack's shield would have called unsafe while a free one existed. The
static hit times the policy was trained on see only a third of that. The new times also carry the shield's combined fork and body contact, not only moving lasers: the gap is as large for
projectile hits as for laser hits. It does not prove that another move would have avoided the hit.

## Fits and G1 (2026-12-22, run 2) — **G1 PASS**

Fit job m182-fit-20261221 (run 50839970511): three jobs rc 0, manifests OK, every open-loop replay equal (1,690,040 decisions), longest job 2.0 h. G1 was read once with the preregistered
driver (601d6059); the separate raw recount gives the same counts.

| held-out games (21), counting decisions | base | MOVE | ratio | bar | STATIC (report) |
|---|---|---|---|---|---|
| from decision 10,000 on (140,706) | 15,145 | 5,330 | **0.352** | ≤ 0.75 | 11,783 (0.778) |
| before decision 10,000 (154,595) | 7,036 | 3,340 | **0.475** | ≤ 1.05 | 5,321 (0.756) |

MOVE by lineage, late 0.416 / 0.328 / 0.320, early 0.490 / 0.445 / 0.484; late by row 0.27 (S5E) to 0.46 (S5N). MOVE changes the best move in 59,864 of 408,345 alive decisions (15 %) and the
masked best skill (Bomb or not) in 5,343 (1.3 %), although the fit has no skill loss.

**Reading.** The gate opens CP1 and claims nothing about play. It is an easy test for MOVE: its 18 new inputs are the hit times that define the safe set. The states are the base's own, not
MOVE's. Earlier offline gates did not predict play (M172 / M175, M168 / M169).

## Amendment B (2026-12-22, before any CP1 game) — budget only

Supervisor Cycle 145, brief 20261222 item 3: **soft 11M, hard 13M** (was 9M / 11M), because the feature replays (1.69M) were not in the brief's plan. In the code only
`TOTAL_HARD_STOP` changes (11,000,000 → 13,000,000; the soft line is not enforced by code, and the older numbers in the drivers' header texts are left as they were). Rows, seeds, bars,
arms and models are unchanged. `m182_late_refit.py` 601d6059 → 3420495a; `m182_cp1_eval.py` 79a4b7a0 unchanged.

## CP1 step 0 (2026-12-22, Intel, local) — **PASS**, 33,344 of 150,000 decisions

`cp1/checks/checks.json`: the identity episode (S3H 175374, SAFE-215) equals the committed one on every field and row; the uncounted MOVE pipeline game (S5H 187701, 48600; lost at decision
9,151) has 0 mismatches in 9,152 independent recomputations of the swept inputs and an equal open-loop replay; all six model files pass their gates; the CP1 seeds are free (M179's released
events listed). Launch: 12 shards with equal stops, `cp1/shard_stops.json` (M182 used at most 3,600,379 before the launch; total if every shard stops below the 13M hard stop).

## CP1 result (2026-12-22) — **SUPPORTED**; first Stage 6 clears by a policy alone **SHOWN** (6 of 48, bar 5). Not counted before an audit

384 games on 12 shards (runs 50873975294, 50874018508, 50874062911, 50874107427; all rc 0, no cut, longest 1.5 h). `cp1/result.json`; recompute and the separate raw recount equal.

| condition | value | bar | |
|---|---|---|---|
| D (clears, MOVE − LATE-251) | 85 − 61 = **+24** of 192 | ≥ +15 | met |
| R (mean value ratio over rows) | **1.0670** | ≥ 1.05 | met |
| lineages 48500 / 48600 / 48700 | +10 / +1 / +13 | none < −3 | met |
| every clear genuine | 146 of 146 | all | met |
| lowest-seed MOVE clear of each row replays equal | 4 of 4 | all | met |

| row (of 48) | MOVE | base | only MOVE / only base | value ratio | hits per 1,000 alive, MOVE v base |
|---|---|---|---|---|---|
| S4L | 42 | 26 | 19 / 3 | 1.114 | 0.146 v 0.299 |
| S5N | 33 | 30 | 14 / 11 | 1.033 | 0.161 v 0.273 |
| S5H | 4 | 5 | 4 / 5 | 0.969 | 0.258 v 0.361 |
| S6E | **6** | 0 | 6 / 0 | 1.152 | 0.143 v 0.230 |

**The gain is uneven.** 22 of the 24 net clears come from S4L and S6E; S5N is not separated (p 0.69) and S5H does not gain. 48600 gains one clear. Without 48700, D is +11 of 128 and R 1.046. Five of the
six Stage 6 clears are 48700's, one is 48600's; 48500 has none.

**Mechanism (report): it is not shown that MOVE dodges better.** Hits fall by 40 % (919 → 571; ratio 0.604, seeds resampled 0.568–0.641; lasers 373 → 232), but lives lost only by 8 % (515 → 473; per
1,000 alive 0.159 → 0.141). `cp1/report/bomb_split.json` (post hoc, written after the verdict) shows why:

| per arm, 192 games | hits | death-bombs | Bombs cast before any hit | hits + such Bombs per 1,000 alive | Bomb in stock and allowed at the hit |
|---|---|---|---|---|---|
| base | 919 | 404 | 1,003 | 0.592 | 405 of 919 |
| MOVE | 571 | 98 | 1,433 | 0.599 | 99 of 571 |

MOVE casts 43 % more Bombs before a hit, and then usually has none left when it is hit. Hits and such Bombs together are as frequent as in the base (S4L lower, S5N and S5H higher, S6E equal). So the
fewer hits may come from earlier Bombs, from better moves, or from both; these games cannot separate them. The fit had no skill loss, so the change of the Bomb head is a side effect. The early
Stage 6 hits, which LATE-251 had learned to take, are gone (before decision 10,000: 9 v 85).

**Limits.** One base, three lineages that share the 16 seeds of a row. Pooled claim only. MOVE differs from the base in the safe set, the label, the inputs and, unintended, its Bomb use. Its 18 new inputs
come from the moving-laser hit times, which read simulator values that are not on screen (a laser's `death_time`, `timespan`, `time_shift`, `speed`; QA-20): "policy alone" = no shield and no rule, not
"screen only". STATIC was never played.

**Decisions:** CP1 6,659,689 + step 0 33,344 + replays 75,595; M182 in all at most 10,335,663 (soft 11M, hard 13M).
