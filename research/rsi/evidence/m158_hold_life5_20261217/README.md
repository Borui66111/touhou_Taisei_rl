# M158 — HOLD1 on top of the free Stage 5 life (lane A, single run, eval only)

Brief `claude/taisei-rsi-worker-brief-20261217.md`, lane A §2 (supervisor Cycle 114). Files: driver `research/rsi/m158_hold_life5.py` (thin wrapper over the pinned `std_stack.py`),
tests `test_m158_hold_life5.py`.

**Why.** M152 showed that keeping the last Bomb for a death-bomb (HOLD1) raises clears on Stages 3, 4 and 6, but gave nothing on Stage 5 Normal (29 v 29). M156 showed that taking the free
Stage 5 life (LIFE5) raises clears there a lot. The two were only tested apart. This test decides whether the standard stack uses both on Stage 5.

**H158.** On Stage 5, keeping the last Bomb for a death-bomb (HOLD1) still raises genuine clears when the free life is taken.

| Row | Role | Seeds (new) | Pairs |
|---|---|---|---|
| S5H (30k) | primary | 178620–178643 | 72 |
| S5L (30k) | primary | 178650–178673 | 72 |
| S5N (30k) | guard | 178680–178695 | 48 |

**Arms** (SHORT-143, lineages 48500 / 48600 / 48700, old shield): REF = DB + LIFE5; ARM = DB + LIFE5 + HOLD1. Both are played here: 384 episodes, 12 shards of 32. No dev seed, no sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted episode; final)

Value = cap if cleared else alive frames; D = ARM − REF genuine clears; R = mean over the rows of the mean-value ratio; both on S5H + S5L.
- **SUPPORTED** iff D ≥ **+14** of 144 AND R ≥ **1.03** AND S5N D ≥ −5 of 48 AND every clear genuine AND the lowest-seed ARM clear per row replays digest-equal.
- **FALSIFIED** iff D ≤ 0 OR R < 1.00. Else INDETERMINATE.
- **First-capability claims on new seeds (separate, REF arm alone):** S5H ≥ 5 of 72, S5L ≥ 5 of 72.
- **Consequence, fixed now:** SUPPORTED or INDETERMINATE → the standard stack is DB + HOLD1 + LIFE5 on every stage. FALSIFIED → HOLD1 is switched off on Stage 5 only.
- **Integrity:** pairs are equal up to the first cancelled request; more than 5 % mismatches = failure (then not SUPPORTED).

**Report only:** hits, death-bombs and real life losses per episode, share of losses with an empty stock, life collected, clears after three or more lost lives.

**Budget:** ≤ 7M decisions, hard 8.4M; each shard stops at the smaller of its own worst case and its equal share of what is left. Crashes: rule T-20261128-470.

**Limits (disclosed in advance).** The three lineages share seeds. The old shield is used; M155 may replace it. An INDETERMINATE result still adopts HOLD1 on Stage 5 (the brief's rule), so adoption there is
not by itself evidence of a gain. The S5H and S5L capability claims use the arm that M156 already showed to clear these rows on known seeds; here the seeds are new.

## Step 0 checks — PASS (99,804 decisions; library 73f38c8e…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and model gates OK; all four seed blocks free. `std_stack.py` fe281b1c… reproduces one committed episode each for DB, HOLD1 and LIFE5 on every field (`evidence/std_stack_20261217/`).
- One pipeline of the ARM per row (lineage 48600; plumbing only, not counted), each with a digest-equal open-loop replay in a fresh process:

  | Row / seed | Decisions | Requests cancelled by HOLD1 | Actions changed by LIFE5 | Life collected | Hits / saved by a death-bomb | Cleared |
  |---|---|---|---|---|---|---|
  | S5H 175960 | 16,948 | 12 | 249 | yes | 8 / 5 | genuine |
  | S5L 175961 | 17,174 | 8 | 281 | yes | 10 / 6 | genuine |
  | S5N 175962 | 15,780 | 21 | 305 | yes | 7 / 4 | genuine |

## Preregistration

**T-20261128-515**, pushed before any counted episode. Specs m158-cp1-20261217-a … -d (3 shards each), one job_id, stop per shard 684,179 (equal share of the hard budget). Runs 49867702780 / 49867729898 / 49867757423 / 49867783763.

## Result — H158 SUPPORTED (final): T-20261128-523

12/12 shards, 384/384 episodes rc 0, 6,325,831 decisions (81–144 min per shard) + 51,698 replayed; 6,477,333 in total. Collected 2026-12-17 by the next lane-A session.
Genuine clears; REF = DB + LIFE5, ARM = + HOLD1.

| Row | REF → ARM | Value ratio | ARM per lineage 48500 / 48600 / 48700 (REF) | ARM-only / REF-only |
|---|---|---|---|---|
| S5H (72) | 51 → **61** | 1.0797 | 20 / 20 / 21 (15 / 19 / 17) | 16 / 6 |
| S5L (72) | 29 → **36** | 1.0797 | 13 / 16 / 7 (11 / 13 / 5) | 17 / 10 |
| **Primary (144)** | 80 → **97**: **D +17 (bar +14), R 1.0797 (bar 1.03)** | | | 33 / 16 |
| S5N, guard (48) | 46 → 47: D +1 (bar ≥ −5) | 1.0119 | 15 / 16 / 16 (16 / 15 / 15) | 2 / 1 |

- All clears genuine; 0 pairing mismatches of 192; the lowest-seed ARM clears (178620, 178650, 178680; all 48500) replay digest-equal; `recompute` and a separate raw recount from the
  runners' files reproduce every number. Seed bootstrap of D (report only): +3 to +31, so the size of the gain is uncertain.
- **First-capability claims on new seeds (REF arm alone, bar 5 of 72 each): S5H 51 of 72 and S5L 29 of 72, both SUPPORTED.** They confirm M156's row numbers on fresh seeds (there 29 and 15 of 48).
- **Mechanism:** the same trade as in M152. More hits (S5H 410 → 531, S5L 444 → 587), but many more of them saved by a death-bomb (176 → 318, 179 → 332), so real life losses fall
  (S5H 234 → 213, S5L 265 → 255). The life was collected in 384 of 384 episodes, with no hit while seeking.
- **Consequence, as fixed before:** the standard stack is DB + HOLD1 + LIFE5 on every stage.
- **Limits:** old shield (M155's SWEPT+BODY is not in either arm); three lineages share the seeds of a row; S5N has no headroom (46 of 48).
