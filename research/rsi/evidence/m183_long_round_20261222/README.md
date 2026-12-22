# M183 — a second training round with the long caps (LONG, lane A)

Brief `claude/taisei-rsi-worker-brief-20261222.md`, lane A 2 (supervisor Cycle 144). **H183:** 36 more phases with the long training caps, from the best policy alone (base X),
make a policy that clears more than X.

## Base

**X = LATE-251** (`m183_base.json`), by the brief's rule: M180's CP1 is SUPPORTED (T-20261128-622), but SAFE-M-251 v LATE-251 on the panel has D −7 < 0; audit 38 counted M181.

## Step 0: PASS (476,672 decisions; local, Intel Xeon @ 2.10 GHz, lineage 48600, math env as always)

| Part | Result |
|---|---|
| identity (`--round x`: the same child at LATE-251's own indices) | window 208..215 digest-equal; LATE-251's committed step-0 phase (index 216, S6 Easy, 40,000 cap) = **this child's on all 15 comparisons** (steps, labels, skill rows, every record incl. killers179, every update statistic); 225,792 decisions |
| round (M183's own wiring) | window 244..251 of LATE-251's chain digest-equal, every window phase at its own cap; start = LATE-251's index-251 model (badab42d…) + Adam; index 252, S3 Hard and S6 Easy: every record holds, the S6 one runs 21,804 decisions in one episode (past frame 10,000), the saved weights are the phase-end model; 250,880 decisions |

## Preregistration

In the ledger (`M183 preregistration`). Training 252..287 in one job per lineage (`m183-train-20261222`, stop 1,104,000 each), CP0 integrity, CP1 as in the brief.

## CP0: PASS (integrity; held-key rule preregistered in T-624)

Training job `m183-train-20261222` (run 50922734977), one job per lineage, rc 0, no wall stop (48500 3.2 h on AMD EPYC 7763; 48600 / 48700 1.8 h on AMD EPYC 9V45), 1,103,872 decisions each (stop 1,104,000), 3,311,616 in all.
`m183_report.py audit` (local Intel Xeon @ 2.10 GHz, pinned math env; library acbd4216…, torch 2.9.1): phases 255 / 259 / 260 replayed, 0 digest mismatches, inputs / frames / time-to-impact equal, 3 of 3 (75,264 decisions).
`m183_report.py cp0` -> `train/train.json` `pass_all: true`: 108 of 108 phases hold every condition (complete, manifests, windows at their own caps, first parent = LATE-251's pinned index-251 sha, links, stops, phases, seeds once, saved weights, model sha).

| Lineage | model sha (LAST-287) | AVG-287 sha | strict labels | held-key labels |
|---|---|---|---|---|
| 48500 | 55ad6237… | a34f7ae5… | not clean: phase 286 | 7 (phase 286 only; rule: <= 10, <= 2 phases) |
| 48600 | dcf5c87c… | e73764c0… | clean | 0 |
| 48700 | 9dfe7ad8… | 98fc730f… | clean | 0 |

All seven 48500 labels lie in one unbroken run of requests (decisions 24232..24249 of phase 286) that began masked, the request alive and mask-valid, the Bomb stock unchanged, no Bomb in the run: the held-key case, which passes by the rule written into the preregistration. The clean-lineage condition of CP1 rests on 48600 + 48700 (as preregistered).
Report only, rollouts (moves sampled, so this decides nothing): hits per 1,000 alive by 12 phases 0.393 / 0.384 / 0.411; late (from frame 10,000) laser hits per 1,000 0.205 / 0.155 / 0.206; before / from frame 10,000 S4 0.395 / 0.768, S5 0.334 / 0.567, S6 0.163 / 0.342.
Files: `train/train.json`, `train/audit/<p>.json`, `train/avg/avg287_of_<p>.pt`, `train/DATASET_CARD.json`.

## CP1 step 0: PASS (46,542 decisions <= 100,000; local Intel Xeon @ 2.10 GHz, pinned math env, library acbd4216…)

`m183_cp1_eval.py step0` -> `cp1/checks/`: nine model gates (X = LATE-251's committed index-251 files, LAST-287 = the phase-287 models, AVG-287 = the exported means, shas as in CP0);
identity: M181's committed LATE-251 game S3L 48600 / 182777 (Intel-made) equal on every field and row (14,960 decisions, cleared); pipeline: AVG-287 on S5N 48600 / 190600 (cleared, 15,791 decisions),
the 18 time-to-impact inputs recomputed independently on 15,792 of 15,792 calls with 0 mismatches, replay digest-equal; seed scan of 173888-173983 + 190600-190619 free.
Shards: `shard-stops --used 3,910,094` (step 0 + training + audit + CP1 step 0) -> 18 stops of 882,765 (total if all stop 19,999,984, replay reserve 200,120). Job `m183-cp1-20261222`, specs a-f, 3 shards each.

## CP1: PRIMARY FALSIFIED, SECONDARY INDETERMINATE (result T-20261128-634)

Games: 18 shards `m183-cp1-20261222` (all rc 0 or a cut; `cp2-s2` relaunched once after an infra failure before any game, outputs of the failed run kept unchanged in
`fanout/results/m183-cp1-20261222-failed1/cp2-s2`, outside the collector's folder) + one rest job `m183-rest-20261222` (run 51107119773, AMD EPYC 9V74, the 5 games refused by the
shard stops: S5H 48500 / 173967 x 3 arms, S5N 48700 / 173947 base + LAST; 74,333 decisions, no cut). 864 games (240 pairs + 48 S6E report games per arm), 14,040,863 decisions.
`m183_cp1_eval.py collect` (local Intel Xeon @ 2.30 GHz, pinned math env, torch 2.9.1, library ca5eb781…) -> `cp1/result.json`; `recompute` equal; `recount/cp1_raw_recount.py` -> `cp1/raw_recount.txt`, equal.

| | LAST-287 | AVG-287 | X = LATE-251 |
|---|---|---|---|
| clears of 240 | 105 | 126 | 119 |
| S3L / S4L / S5N / S5H (of 60) | 36 / 40 / 21 / 8 | 36 / 43 / 39 / 8 | 38 / 34 / 32 / 15 |
| by lineage 48500 / 48600 / 48700 (of 80) | 29 / 28 / 48 | 46 / 30 / 50 | 43 / 38 / 38 |
| S6E report row (of 48) | 0 | 0 | 0 |
| hits per 1,000 alive | 0.299 | 0.261 | 0.288 |
| lives lost per 1,000 alive | 0.177 | 0.166 | 0.170 |

- **PRIMARY LAST-287 v X: FALSIFIED** (D -14, bar +18; R 0.9367 < 1.00). Lineages -14 / -10 / +10; clean lineages (48600 + 48700) D 0. 0 non-genuine clears; 4 of 4 lowest-seed LAST clears replay digest-equal.
- **SECONDARY AVG-287 v X: INDETERMINATE** (D +7, bar +22; R 1.0033, bar 1.04; lineage 48600 -8 breaks the guard; clean lineages D +4). 0 non-genuine; 4 of 4 AVG replays equal.
- Report: AVG v LAST D +21, R 1.0744. S6E hits before / from frame 10,000: X 114 / 148, LAST 72 / 190, AVG 98 / 167.
- By the preregistration, further rounds of this recipe (long caps included) are retired.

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
