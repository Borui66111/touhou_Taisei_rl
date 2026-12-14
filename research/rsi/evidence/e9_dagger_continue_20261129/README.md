# E9 — continued on-policy DAgger (ON) + compute-matched teacher-driven control (OFF) (brief M6)

Preregistration: ledger `T-20261128-76` (commit 3807623). Result: `T-20261128-77`.
Driver: `research/rsi/e9_dagger_continue.py` (`g0` / `run` → `train` / `eval-episode` child processes;
`finalize` / `recompute` are pure and need no simulator or torch).

**Verdicts (preregistered rules): H9a FALSIFIED, H9b SUPPORTED.**

## H9b — on-policy states matter (OFF vs E8 child, dev seeds 42152–42159)

OFF = E7 parent + 6 iterations at **beta = 1** × 25k = 150k teacher-driven decisions, with E8's seed
sequence, optimiser state and settings. The only difference from E8 is beta.

| parent | E8 child (T-73) | OFF | E8 advantage | seeds OFF < E8 |
|---|---:|---:|---:|---:|
| 48500 | 5085.0 | 1179.9 | +331% | 8/8 |
| 48600 | 5909.4 | 1349.5 | +338% | 8/8 |
| 48700 | 5616.3 | 1549.9 | +262% | 8/8 |

The E8 child wins all 3 pairs. The mean advantage is **+310%** (threshold +10%) → SUPPORTED.
The OFF policies are also far **below their own E7 parents** (T-66 16-seed means 2160.8 / 3827.3 / 4128.3).
Teacher-only data on teacher states made the students worse. They fit those states well: training
accuracy is about 0.91, against 0.84 for ON. The teacher-driven rollouts averaged 5.6k–9.9k alive
frames, but the students did not transfer that to their own states.

## H9a — continued improvement (ON grandchildren, dev seeds 42152–42167)

ON = E8 child + 4 iterations at beta = 0 × 20k = 80k new on-policy decisions.

| parent | E8 child (T-73) | grandchild | relative | seeds up / down |
|---|---:|---:|---:|---:|
| 48500 | 5173.8 | 5950.7 | +15.0% | 11 / 5 |
| 48600 | 5547.1 | 4853.5 | **−12.5%** | 5 / 11 |
| 48700 | 5392.3 | 6098.7 | +13.1% | 9 / 7 |

* The mean relative change is +5.2%, above the +2% plateau line.
* 2 of 3 grandchildren beat their E8 child.
* The mean of grandchild means is 5634.3, below the 5900 SUPPORTED bar.
* **The 48600 grandchild regressed by more than 10%**, so H9a is **FALSIFIED** by the preregistered
  rule. The gains do not keep accruing reliably: two seeds improve by about 14%, and one
  regresses by 12.5%.
* The ON training rollouts swing sharply. For 48500, iteration 1 averaged 1,498 alive frames
  against about 5–7k in the other iterations.

## Guardrails and reporting (all 6 candidates)

* Bombs 0.
* Fatal outward-wall commands: 0 for every candidate (limit 2/16 for ON, 1/8 for OFF).
* Every evaluated episode is a 3-death game over: 0 clears, 0 10k timeouts.
* F2: within each candidate, the divergence step from the E8 child is the same on every seed:
  * 353 / 355 / 355 for OFF and for ON 48500 / 48700;
  * 377 for ON 48600.
* The first ~350 decisions are seed-independent, so the 16 (or 8) seeds are correlated samples.
* Mechanism (report only): grandchild of 48700 on 42152–42154, high-regret rate (regret > 5, alive
  & vulnerable).

  | | overall | away from hits | 60 decisions before hits |
  |---|---:|---:|---:|
  | E8 child (T-73) | 0.1098 | 0.0958 | 0.515 |
  | grandchild | 0.1065 | 0.0908 | 0.528 |

  Essentially unchanged.

## Budget (T-69, ≤ 250k per candidate incl. failed attempts and G0)

| candidate | decisions |
|---|---:|
| OFF 48500 / 48600 / 48700 | 161,039 / 162,396 / 163,999 |
| ON 48500 / 48600 | 178,411 / 160,856 |
| ON 48700 | 186,523 (incl. G0 5,744) |

No seed was skipped and no job failed. The longest job took 114 s, and the whole run 20 min
(2026-11-29 00:21–00:41 UTC).

G0 (pipeline check, run before the preregistration): the E8 child-48700 on seed 42152 gave
5544 alive frames, and its per-action trace is identical to the committed T-73 trace.

## Files

* `e9_{on,off}_of_<parent>/` holds the following. `model.pt` is not promoted.
  * `model.pt` and `train.jsonl` (with the training episode seeds).
  * Per dev seed: the report, the audit-v2 per-action trace, and shadow `steps`. The steps hold
    the teacher's scores and the E8 child's argmax on every state.
* `g0/` and `g0.json`: the pipeline check.
* `run_meta.json`: provenance and per-job wall times.
* `run.stdout.txt`: the run's stdout.
* Steps compaction: outside the mechanism episodes, the 18 teacher scores were replaced by
  the 3 values derived from them. The original sha256s are in `compaction.json`. `finalize`
  refuses if this changes any number.
* Library sha256 is `ee01fdd5…` (a fresh build in this session); torch 2.9.1+cu128 CPU on 2 cores.

## Limits

* There is one training seed per parent, and the dev seeds are correlated (F2).
* Neither arm could reuse the earlier DAgger data, so both trained on new data only.
* OFF is matched in decisions, seed start and optimiser, but not in episode count. That
  difference is the treatment.
* The H9a falsification rests on one candidate, 48600 at −12.5%. The other two improved.
