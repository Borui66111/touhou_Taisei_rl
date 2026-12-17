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
