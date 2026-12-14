# E8 — on-policy (beta = 0) DAgger fine-tune of the E7 parents (brief M4)

Preregistration: ledger `T-20261128-72` (commit 514cbc7). Result: `T-20261128-73`.
Driver: `research/rsi/e8_dagger_finetune.py` (`run` → `train` / `eval-episode` child processes;
`finalize` / `recompute` are pure and need no simulator or torch).

**Verdict (preregistered rules): INDETERMINATE.** Survival rose sharply for all three
children, but the mechanism criterion failed.

| | parent mean (T-66) | child mean | relative | seeds improved | fatal outward | Bombs |
|---|---:|---:|---:|---:|---:|---:|
| 48500 | 2160.8 | 5173.8 | +139.4% | 15/16 | 1 | 0 |
| 48600 | 3827.3 | 5547.1 | +44.9% | 11/16 | 2 | 0 |
| 48700 | 4128.3 | 5392.3 | +30.6% | 11/16 | 0 | 0 |

* Mean of child means **5371.0** (≥ 4500 ✓); every child beats its parent ✓; mean relative gain +71.7%
  (FALSIFIED needs < +5% or a > 10% regression: not met).
* Mechanism: child-48700 high-regret rate (regret > 5, alive & vulnerable) on 42152–42154 =
  **0.1098** vs T-70 0.1153 (−4.7%); the threshold was ≤ 0.0807 (−30%) ✗ → not SUPPORTED.
  Exact agreement on its own states rose 0.513 → 0.634 and regret > 1 fell 0.245 → 0.204, but
  away from hits the high-regret rate is unchanged (0.0948 → 0.0958); in the 60 decisions
  before hits it fell 0.626 → 0.515.
* Every child episode is a 3-death game over (48/48 per child); 0 clears, 0 timeouts, 0 Bombs.
* F2: within each child the divergence step from its parent is identical on all 16 seeds
  (353 for 48500, 355 for 48600 and 48700): the first ~350 decisions are seed-independent.
* F1: 0 of 89,477 evaluated frames of child 48700 had `laser_count > 0`.

Budget (T-69, ≤ 250k per candidate): 235,980 / 241,953 / 239,477 decisions (150,000 training
each); no seed was skipped, no job failed. Plus one pipeline check G0 before preregistration
(parent 48700, seed 42152, 4,997 decisions, reproduced T-66's 4797 and M1's trace exactly).

Files: `e8_child_of_<parent>/` holds `child.pt` (not promoted), `train.jsonl`, and per dev seed the
report, the audit-v2 per-action trace and shadow `steps` (teacher scores and the parent's argmax on
every state). Outside the mechanism episodes the 18 teacher scores were replaced by the three
values derived from them (`compaction.json` keeps the original sha256s); `finalize` refuses if
this changes any number. `run_meta.json` has provenance and per-job wall times (max 147 s).
Note: the run's own final aggregation crashed on a `KeyError` (per-seed `status`); the
aggregation code was fixed and `finalize` was run on the unchanged native outputs. The training
and evaluation code is as preregistered at 514cbc7.

Reproduce the numbers: `python research/rsi/e8_dagger_finetune.py recompute research/rsi/evidence/e8_dagger_finetune_20261129`
