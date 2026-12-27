# M171 — Is the safe-set refit the best policy alone, on fresh seeds? (lane A, single run, eval only)

Brief `claude/taisei-rsi-worker-brief-20261218-c.md`, lane A 1 (supervisor Cycle 124). Driver `research/rsi/m171_fresh_refit.py`, a thin wrapper over lane B's pinned `m169_safe_eval.py` (8ebf80a9…, not edited). ≤ 10M decisions, hard 12M.

**H171.** The SAFE+SKIP refit of OWN-215 (M169's three committed models) clears more than OWN-215 when both play alone, on seeds nobody has used.

**Disclosed first.** This task was designed **after M169 CP1 was read**: on M163's seeds the refit beat OWN-215 85 v 45 of 144. Nothing is refitted or chosen here; the three refits are M169's committed files, checked by sha256 (48500 79dd84f4…, 48600 aa584406…, 48700 d03c88c2…). This is not M169 CP3, which tests SAFE-215 (trained with rollouts).

## Design (fixed before any counted game)

**Child** = M169's evaluation child, unchanged: policy argmax, native wall mask, skill head unforced under the native skill mask, **no shield, no rule**, swept contact test in the 18 time-to-impact inputs, read-only killer record, the skip loader. Three lineages.
Value = cap if cleared, else alive frames. D = refit − OWN-215 genuine clears. R = mean over the primary rows of the mean-value ratio.

| Part | Row · seeds · cap | Games |
|---|---|---|
| Primary, 240 pairs | S3H 175700–175715 (20k), S4H 175716–175731 (20k), S5E 175732–175747 (30k), S5N 175748–175763 (30k), S3L 175764–175779 (20k) | 480 |
| Guard, 48 pairs (early stages are not in the refit's data on purpose) | S1H 175780–175787, S2H 175788–175795 (20k) | 96 |
| Map, refit only | S6E 175796–175811 (40k) | 48 |

**Criteria (brief, verbatim in substance).**
- **SUPPORTED** iff D ≥ **+20** of 240 **and** R ≥ **1.05** **and** guard D ≥ **−4** of 48 **and** every clear genuine **and** the lowest-seed refit clear of each primary row replays digest-equal.
- **FALSIFIED** iff D ≤ **+6** or R < **1.00**. Else INDETERMINATE.
- **Separate claims, refit alone (first capability without shield and rules):** S5N, S3L, S6E, each ≥ **5 of 48** genuine clears (the lowest-seed clear of each replayed too).

**Report.** Hits per 1,000 alive by killer, real lives lost per 1,000 alive, share of hits after a visible alarm, unsafe share in play, death-bomb recall (it fell on S4H in M169 CP1: 0.839 → 0.682), by row and lineage; alive frames per lost life on every row; games alive when cut; seed-resampled hit ratio.

**Queue and budget.** `main` = the primary rows, 9 shards (both arms of a pair side by side, seed-major); `side` = guard + map, 3 shards; jobs ≤ 330 min, ≤ 3 per spec; primary rows pushed first. Shard stops from `shard-stops` (main = equal shares of what is left below 12M after step 0, the replay reserve and 3 × 0.9M for `side`). An episode cut by a stop is played later, unchanged, from what is left (`m171-rest`), inside the hard stop; if that is not possible the test is INCOMPLETE. A runner job that fails before any episode may be relaunched unchanged, disclosed (failed outputs moved first, T-20261128-538); crashes follow T-20261128-470.

**Limits, known in advance.** Three lineages share the seeds. OWN-215 and the refits were chosen on other seeds (M165, M169); the refits start from OWN-215. Policy alone = no shield and no rule; its inputs are the swept test of M157 (projectiles; lasers static). A one-frame reaction is not human-like. Nothing here speaks about the full stack.

## Step 0 — PASS (68,069 decisions, limit 100,000; `checks/checks.json`)

Local 2-core Intel session (Xeon @ 2.30GHz), library de3bf5d2… (validate_rebuilt_sim PASS), torch 2.9.1, pinned math env, every child under `LANG=C.UTF-8` without Python's UTF-8 mode.
- **Models:** the three refits are M169's exported files with the pinned sha256 (= `models.json`, logits equal to the fits); OWN-215 = M165's gated files.
- **Identity, both made on Intel runners, equal on every row and every field, nothing excused:** M169 CP1's refit episode S5E 48600 / 175429 (16,746 decisions, cleared) and M165's OWN-215 episode S3N 48600 / 187333 (13,023 decisions).
- **Stage 6 in this child (new):** one refit pipeline game on S6E 48600 / 175452 (cap 40,000, not counted): 19,150 decisions, lost (3 lives; laser, two end-point hits, one swept-only); the 18 inputs equal the independent recomputation on all 19,151 calls; replay digest-equal.
- **Seeds:** 175700–175811 free. My first pipeline block 175446–175459 was not: 175451 is in M167's step-0 record, so the pipeline seed is 175452 and the block scanned 175452–175459 (free).

**Shard stops** (`shard-stops --used 68069`): main 1,007,982 each (9 shards), side 900,000 each (3 shards), replay reserve 160,090; 11,999,997 if every stop were reached.

## Result — H171 SUPPORTED (final; review_required): the safe-set refit clears about twice as often as OWN-215 alone, on fresh seeds

624 games, 12 of 12 shards clean (runs 50183351377, 50183383410, 50183417088, 50183450923; main-s0 ran 81 min on a slower runner, the rest 25–47 min), 0 cut, 0 crashed, `rest` not needed. `result.json` (recompute equal); a separate recount straight from the runner files agrees (`recount/raw_recount.py`, `recount/recount.txt`). Every clear genuine. Lowest-seed refit clear of each primary row replayed digest-equal (5 of 5; S6E has no clear).

| Condition | Number | Bar |
|---|---|---|
| **D (primary, 240 pairs)** | **+48** (101 v 53; paired 63 v 15) | ≥ +20 |
| **R** | **1.1551** | ≥ 1.05 |
| **Guard D (S1H, S2H, 48 pairs)** | **0** (48 v 48: both rows full) | ≥ −4 |
| All clears genuine / replays | yes / 5 of 5 | |

| Row (48 pairs) | OWN-215 → refit | ratio | by lineage 48500 / 48600 / 48700 |
|---|---|---|---|
| S3H | 17 → 36 | 1.167 | 5/4/8 → 8/14/14 |
| S4H | 23 → 29 | 1.041 | 11/2/10 → 10/3/16 |
| S5E | 10 → 21 | 1.210 | 2/5/3 → 3/10/8 |
| S5N | 1 → 10 | 1.277 | 0/1/0 → 3/6/1 |
| S3L | 2 → 5 | 1.082 | 0/2/0 → 0/1/4 |

**Separate claims, refit alone (no shield, no rule):** **S5N 10 of 48 SUPPORTED** (Wilson 0.12–0.34), **S3L 5 of 48 SUPPORTED, exactly at its bar** (0.05–0.22), **S6E 0 of 48 NOT_SHOWN** (40k cap; nobody alive when cut).

**Mechanism (report; primary rows):**

| | OWN-215 | refit |
|---|---|---|
| Hits per 1,000 alive (ratio 0.632, seeds resampled 0.601–0.666) | 0.377 | 0.238 |
| … end point / laser / body / swept only | 0.251 / 0.086 / 0.019 / 0.021 | 0.140 / 0.068 / 0.013 / 0.017 |
| Real lives lost per 1,000 alive | 0.206 | 0.179 |
| Alive frames per lost life | 4,845 | 5,573 |
| Unsafe share in play | 3.32 % | 1.62 % |
| Hits after a visible alarm (last 30 decisions) | 74 % | 57 % |
| Death-bomb recall | 0.927 | 0.844 |

- **The end-point hits halve; lasers fall only by a fifth.** On S5E lasers are now 102 of the refit's 181 hits, on S5N 83 of 198, on S6E 65 of 202. This is what M172 aims at.
- **Recall falls again on S4H (0.909 → 0.738) and on S5E / S5N.** Fewer hits are saved by a death-bomb; the movement changes the states in which a Bomb is asked for. The net is still fewer real lives lost.
- **Frames per lost life (policy alone, by row):** S3H 6,721, S3L 4,212, S4H 6,657, S5E 5,819, S5N 5,062, S6E 6,796. A whole game takes about 110,000 frames; at 5–7k frames per life the policy alone would lose 16–22 lives. The parked whole-game test for the policy alone is still far off.
- The guard rows are full for both (24 of 24 each), so the guard says only that the refit does not break S1H / S2H.

**Decisions:** 68,069 (step 0) + 9,090,109 (games) + 76,818 (replays) = **9,234,996** of ≤ 10M. Longest job 81 min.

**Limits.** Designed after M169 CP1 was read; the refits start from OWN-215. Three lineages share the seeds (S4H's gain is mostly 48700). S3L holds its claim at exactly 5. Inputs = M157's swept test (lasers standing still). A one-frame reaction is not human-like. Nothing here speaks about the full stack.
