# E22a / M38 — DAgger distillation of the v3-m3 teacher (brief 2026-11-30-d)

Preregistration T-20261128-139 (commit d8fe497); result event cites M38. Driver: `research/rsi/e22a_v3m3_dagger.py`.

**Single factor = the label function.** E8 recipe exactly (E7 parents 48500/48600/48700 + their Adam state, 6 x 25k on-policy
DAgger at beta = 0, E8 training seeds, lr 1e-3, batch 512, 4 epochs, `e7_dagger.fit` unchanged, unmasked student); the
movement label is v3-m3 = first argmax of `risk_aware_scores_geom(obs, m36.raw_enemy_bullets(env, obs), margin=3)` instead
of the E2 `risk_aware_action`. Control = the committed E8 children (T-73).

**Verdict: H38 INDETERMINATE** (preregistered rule). Survival criteria all met, one guardrail failed:

| parent | E8 child (16 seeds) | E22a | change | seeds better | fatal outward-wall | Bombs |
|---|---|---|---|---|---|---|
| 48500 | 5173.75 | 6508.19 | +25.8% | 10/16 | 1 | 0 |
| 48600 | 5547.06 | 7289.13 | +31.4% | 14/16 | **3** (limit 1) | 0 |
| 48700 | 5392.31 | 6482.56 | +20.2% | 10/16 | 1 | 0 |

Mean +25.8% (>= +10%), 3/3 improve, none < -10%; SUPPORTED is blocked only by E22a-48600's 3 fatal outward-wall commands.
Mean of means 6760.0; beyond the E2 teacher (T-66 per seed) on 5 / 7 / 7 of 16 seeds.

Checks: iteration-0 rollouts identical to E8 on 3/3 parents (`it0check/`, before prereg; re-verified on the run's own iteration
0); eval pipeline reproduces E8 child-48700 seed 42152 = 5544 (`pipecheck/`). 145 jobs, 0 failed.

Report only: training accuracy on v3-m3 labels 0.84 / 0.84 / 0.85 at iteration 5 (E8 on E2 labels 0.825 / 0.824 / 0.802) — the
v3-m3 label is at least as predictable from the 546 features. v3-m3 vs E2 label change 13.6 / 14.5 / 13.9% of each aggregate;
stay share of labels 0.53 / 0.53 / 0.55 (E2 0.49 / 0.48 / 0.51). Students stay 0.69-0.71 of vulnerable decisions; gate v2 FAIL 3/3
on unjustified stay (0.059 / 0.072 / 0.056; 48600 also stay excess). Dataset cards (100 uniform states, M25_BESTOF_H120):
v3-m3 label oracle-fatal 0.03 / 0.00 / 0.00, E2 label 0.03 / 0.00 / 0.01. F2: divergence step vs the E8 child is constant per
candidate (353 / 355 / 355).

Decisions 392,741 / 405,647 / 401,284 per candidate (hard stop 600k) = 1,199,672 incl. the 75,000 it0check; plus pipecheck 5,744
and a 513-decision card smoke before prereg. Size control after the native work (`compaction.json`): eval step logs keep the 3
derived floats instead of the 18 E2 scores (traces keep them for gate v2) and `aggregate_labels.npz` drops the E2 score vectors;
finalize verified the aggregate unchanged. `python3 research/rsi/e22a_v3m3_dagger.py recompute <this dir>` reproduces result.json
and the three cards. Checkpoints are not promoted.
