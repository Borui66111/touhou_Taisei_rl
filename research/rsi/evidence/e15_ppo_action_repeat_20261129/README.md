# E15 / M18 — PPO action repeat (k = 4) vs every-frame PPO (E14 shared control)

Brief `claude/taisei-rsi-worker-brief-20261129-h.md` task M18; preregistration **T-20261128-98** (commit fedcabf); result event T-20261128-99.
Script: `research/rsi/e15_ppo_action_repeat.py` (`recompute <this dir>` reproduces `result.json`). Tests: `research/rsi/test_e15_ppo_action_repeat.py`.

## Verdict: H18 FALSIFIED

Mean alive frames on dev 42152–42159 (deterministic argmax, wall mask on, skills NONE):

| training seed | control (E14 shared, k = 1) | k4 | paired Δ |
|---|---|---|---|
| 48800 | 1585.25 | **2086.88** | +501.6 (8/8 seeds better) |
| 48900 | 2012.88 | 1596.75 | −416.1 |
| 49000 | 2689.88 | 1932.13 | −757.8 |
| arm mean | 2096.0 | 1871.9 | ratio **0.893** |

k4 loses on 2/3 seeds and the ratio is ≤ 1.05 → FALSIFIED by both preregistered rules. Bombs 0; every episode a 3-death game over.

FREEZE gate v2 (per-frame action sequence): **FAIL 3/3** — per-frame jitter 0.148 / 0.131 / 0.130 vs teacher shadow 0.006 / 0.025 / 0.003 (+0.10 margin); k4_48900 also unjustified stay 0.131. Per-decision reversal rate 0.595 / 0.527 / 0.522: the policy still reverses direction on more than half of consecutive decisions; holding for 4 frames only dilutes it per frame.

## Mechanism / telemetry (report only)

- EV last-10: 0.79 / 0.71 / 0.69 (E14 shared 0.70 / 0.65 / 0.69). Last-25 % slope (alive frames per 100k env frames): +124 / −30 / −14.
- Shaping share 5.8–6.2 %.
- QA-2 grad telemetry: global clip active on 99.5 % of minibatches, mean clip factor 0.39–0.44; actor-only and critic-only pre-clip norms are similar (critic/actor ratio 0.96 / 0.99 / 1.08) — at v2.1 reward scale the critic does not dominate the clip.
- QA-5 mask-intervention rate at evaluation (unmasked argmax points into the wall): **0.38 / 0.63 / 0.43** of decisions. Consistent with defect W-1 (below): the policy was never masked during training.
- Inside a 4-frame hold the mask is not re-evaluated: per-frame outward rate 0.13–0.17 (`mask_violation` true; not a gate reason); fatal outward decisions 0 / 2 / 2.
- Reference: E2 teacher deciding every 4th frame = **8787.4** (5797, 9658, 9739, 6648, 9223, 9929, 9929, 9376; two 10k timeouts) vs 6978.1 at k = 1 on the same seeds; gate v2 PASS. Repeat does not hurt the teacher here.

## Control validity

Determinism check (`detcheck.json`, before preregistration): E14 shared_48800 re-trained with the current code for 40 rollouts (20,480 decisions) — all 40 log rows identical to the committed E14 `train.jsonl`. Control = committed E14 shared (T-20261128-94).

## Known defect W-1 (found during M18; unchanged here)

`torch_ppo.train()` never assigns `obs = next_obs`, so the rollout wall mask (and skill mask) is computed on the run's first reset observation (player at (240, 496), all moves valid) at every step: the wall mask has been effectively **off during training** in E11 v2, E12, E14 and this run; it is applied only at evaluation. Both arms here share it, so action repeat stays the single factor.

## Budget

Env frames (counted as decisions): k4 1,018,298 / 1,014,376 / 1,017,058 per candidate (cap 1.2M), teacher_k4 71,641; total 3,121,373 + 26,250 engineering before preregistration. 35 jobs, all rc 0; training jobs 861–877 s; longest job 877 s.

## Files

`detcheck.json` + log; `provenance.json` (library sha256, torch, head); `jobs.json`; per candidate `model.pt` (not promoted), `train.jsonl` (incl. grad telemetry), `eval_<seed>.trace.jsonl.gz` (per-frame rows with decision_index / repeat_index / pre-mask argmax) and `.report.jsonl.gz`; native stderr logs; `result.json`; `SHA256SUMS`.
