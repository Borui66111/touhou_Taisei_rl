# M30 / E21 — budget scaling of the anchored PPO recipe (both arms)

Preregistration **T-20261128-158** (commit 4cead18, 2026-11-30; launch not before 00:00 SGT 2026-12-01).
Brief: claude/taisei-rsi-worker-brief-20261201.md (M30 reserve, T-158 unchanged + one report-only QA-14 addition).
Run: lane B, launched 2026-12-01 04:07 SGT (20:07Z), native work finished ≈ 05:05 SGT; 426 jobs, 0 failed,
longest 632 s. Driver `research/rsi/e21_budget_scaling.py` (native code unchanged since 4cead18).

## Design (as preregistered)
- TEACHER arm: continue the committed E17 AUX-TEACHER model.pt (T-112) — PPO v2.1 + constant aux CE (λ 1.0, E2
  teacher labels), entropy 0.01, policy_loss_coef 1.0.
- ONLY arm: continue the committed E19 AUX-ONLY model.pt (T-123) — same, policy_loss_coef 0, entropy 0.
- Both: model + Adam state restored (`init_optimizer`), no critic warm-up, no KL anchor, no regret weights,
  12 × 25,088 = 301,056 PPO decisions, wall mask on (W-1 fixed), skills NONE, rollout 512, γ 0.999; aux buffer
  at the start = every decision of the starting run, rebuilt by replay (digest + teacher-label checks: 0
  mismatches); FIFO cap 200k.
- Primary: 16 dev seeds 42152–42167, mask on, deterministic, 10k cap. Rule per arm: SUPPORTED iff mean change vs
  own start ≥ +5% AND ≥ 2/3 improve AND none < −10%; FALSIFIED iff mean ≤ 0; else INDETERMINATE.

## Result
| candidate | start (committed) | continued | change | seeds better |
|---|---|---|---|---|
| TEACHER 48500 | 6509.69 | 7506.25 | +15.3% | 10/16 |
| TEACHER 48600 | 5125.69 | 6664.56 | +30.0% | 13/16 |
| TEACHER 48700 | 6102.56 | 6851.56 | +12.3% | 10/16 |
| ONLY 48500 | 5763.63 | 5866.88 | +1.8% | 8/16 |
| ONLY 48600 | 5703.13 | 6798.19 | +19.2% | 11/16 |
| ONLY 48700 | 5865.31 | 5689.38 | −3.0% | 4/16 |

- **H30-TEACHER SUPPORTED**: mean +19.2%, 3/3 improve, min +12.3%. Arm mean 7007.5 (start 5912.6) — the best
  verified mean of the 546-input anchored students (E22b 6451.6; the TSKILL3 students E23/E22c are higher).
- **H30-ONLY SUPPORTED**: mean +6.0% (≥ +5%), 2/3 improve, min −3.0% (> −10%). Arm mean 6118.2 (start 5777.4).
- Bombs 0 (96 episodes); fatal outward-wall 0 (mask on); 0 clears; timeouts at the 10k cap 2/1/0 (TEACHER),
  0/2/0 (ONLY); mask intervention ≤ 0.004 of decisions.

Report only (not criteria):
- Gate v2 FAIL 6/6 on unjustified stay (0.033–0.060) and stay excess vs the E2 shadow (0.21–0.27); jitter
  0.016–0.028 passes (v2 flag = disagreement with E2, no oracle precision per M33).
- Mask-off (42152–42159): alive TEACHER 7203 / 7187 / 7235, ONLY 6628 / 6235 / 5751; outward rate ≤ 0.0053;
  fatal outward 0 / 3 / 0 and 1 / 1 / 0.
- Learning curve (42152–42155, 4 seeds, start / +100k / +200k / final): TEACHER 5272 / 4565 / 6858 / 8239,
  6309 / 6566 / 6060 / 7495, 6865 / 7508 / 6156 / 5251; ONLY 5669 / 4436 / 5014 / 6432, 5523 / 7173 / 4934 / 8950,
  6760 / 3907 / 6695 / 5457 — non-monotone and noisy at 4 seeds; the gain is not a smooth trend.
- Critic EV last-10 0.66 / 0.65 / 0.66 (TEACHER), 0.56 / 0.58 / 0.71 (ONLY) — the −7.9 / −3.2 EV seen for
  48500 in E19/E20 does not recur.
- QA-9 telemetry (`qa9` per candidate): clip factor median TEACHER 0.110, ONLY 0.146 (binding on 100% of
  minibatches); `effective_aux_step_median` TEACHER 0.364, ONLY 0.478. **That field is the clipped-gradient
  magnitude, not Adam's step** (QA-14).
- DATASET_CARD per candidate (100 uniform continuation states, M16 oracle H 60): label oracle-fatal 0.02 / 0.00 /
  0.01 (TEACHER), 0.02 / 0.04 / 0.01 (ONLY); labels = E2 teacher everywhere; stay share 0.55–0.57.

## Post-hoc, report-only addition (brief 2026-12-01): QA-14 Adam-preconditioned aux step
`qa14_posthoc/` — `research/rsi/m30_qa14_posthoc.py` (M52(b)'s method, reused function by function): the same
1,024-state batch (M52(b)'s selection on the start run's buffer, replayed with digest checks) for the START and the
FINAL checkpoint of each candidate; step = ‖lr · g_aux / (√v̂ + eps)‖ from each checkpoint's own Adam state.
Start values equal M52's committed qa14 JSONs on 6/6 (consistency check).

| candidate | start step | final step | final/start |
|---|---|---|---|
| TEACHER 48500 / 48600 / 48700 | 0.0775 / 0.1034 / 0.0609 | 0.0569 / 0.1176 / 0.0725 | 0.73 / 1.14 / 1.19 |
| ONLY 48500 / 48600 / 48700 | 0.0768 / 0.0731 / 0.0905 | 0.0743 / 0.0743 / 0.0961 | 0.97 / 1.02 / 1.06 |

Arm means: start 0.0806 (TEACHER) vs 0.0801 (ONLY); final 0.0823 vs 0.0816. ONLY/TEACHER per parent at the
final checkpoints 1.31 / 0.63 / 1.33. So under Adam the two arms take aux steps of the same size on average; the
1.31× ratio of the clipped-gradient metric does not translate into a larger Adam step for ONLY. Replay cost
41,475 decisions (+ 6,806 engineering check), outside the preregistered per-candidate totals.

## Deviations / limits
- **Aggregation-only fix after the native run.** The first `finalize` crashed (KeyError in `e17._card`): the 200k
  FIFO cap removed the oldest continuation states (0–75,967) from the final buffer, but the card sample is drawn
  over all 275,968 labelled continuation states. `e17._card` gained an opt-in `label_of_dropped` (default None =
  unchanged for E17/E19/E20/E22b/E23), and E21 passes the state's E2 teacher label (E21 never relabels; final ==
  teacher on every kept state, asserted). Then `finalize` was re-run on the unchanged outputs. The cards'
  `states` / `episodes` / histograms describe the final 200k buffer; the oracle sample spans all continuation states.
- The 200k FIFO cap binds (disclosed in T-158): the start run's states left the aux buffer during the run.
- Decisions per candidate 953,233 / 918,101 / 929,579 (TEACHER), 906,608 / 918,519 / 890,234 (ONLY), total
  5,516,274 (hard stop 1M each, 6M total) — incl. buffer replay 120–141k and the card sample 273–283k.
- Single run per candidate; the learning-curve snapshots show large swings, so the size of the gain is uncertain.
- Evidence 132 MB (model.pt + two learning-curve snapshots per candidate, eval traces).

`python research/rsi/e21_budget_scaling.py recompute research/rsi/evidence/e21_budget_scaling_20261201`
reproduces result.json and the 6 cards; `python research/rsi/m30_qa14_posthoc.py summarize <dir>` reproduces
`qa14_posthoc/summary.json`.
