# M183 — a second training round with the long caps (LONG, lane A)

Brief `claude/taisei-rsi-worker-brief-20261222.md`, lane A 2 (supervisor Cycle 144). **H183:** 36 more phases with the long training caps, from the best policy alone (base X),
make a policy that clears more than X.

## Status

Code only. The base is not fixed, nothing is preregistered, nothing has been played.

## Files

| File | What it does |
|---|---|
| `m183_long_round.py` | training 252..287: X's own phase child at new indices; step 0 (`identity`, `round`) |
| `m183_avg.py` | copies the phase-end weights of 276..287 and averages them (AVG-287) |
| `m183_report.py` | integrity report, export of AVG-287, DATASET_CARD |
| `m183_cp1_eval.py` | CP1: LAST-287 and AVG-287 v X, policy alone |
| `recount/cp1_raw_recount.py` | separate recount, no project imports, committed before any game |
| `m183_base.json` (later) | the base chosen by the brief's rule, with its model shas |

## Disclosed

- The driver and its tests were written before M180's verdict, for both possible bases (LATE-251, SAFE-M-251). The base is chosen by the brief's rule only.
- Seed scan: the only hit in 190000-190599 is the number 190271, the counter `seed_integers_scanned` in M177's own scan record. It is not a seed. `excuse_counters` excuses
  exactly that key and keeps the strict result as `free_strict`.
