# M31 / E20 — regret-weighted aux CE against unjustified stays (lane A, 2026-11-30)

Preregistration: ledger T-20261128-124 (commit 6ef82c4). Result: ledger T-20261128-125.
Driver: `research/rsi/e20_regret_aux.py` (E17 AUX-TEACHER training path verbatim; only the aux CE per-sample
weights change: w = 1 + min(r, 20)/5, r = S(label) − S(argmax of the wall-masked logits), normalised to mean 1
per aux minibatch). Control: committed E17 AUX-TEACHER (reused after lane B's C0, `e17_control_detcheck_20261130`).

**Verdict: H31 FALSIFIED** — unjustified-stay rate not lower than the paired AUX-TEACHER on 2/3 parents
(0.0518 / 0.0472 / 0.0506 vs 0.0562 / 0.0471 / 0.0433); the unjustified-stay rule (≤ 0.02) passes on 0/3.
Survival (not part of FALSIFIED): 6051.25 / 5689.06 / 6941.19, mean 6227.2 = 1.053 × 5912.65; Bombs 0.

Layout: `regret_aux_<parent>/` = model.pt (not promoted), train.jsonl (incl. grad_telemetry), steps.jsonl.gz,
boundaries.json, buffer_labels.npz, buffer_scores.npz (teacher scores of every buffer state, float32),
weight_stats.json (r histogram, weights on stay vs move labels, weighted vs unweighted aux grad norms — QA-9),
arm_config.json, eval_<seed>.{trace,report}.jsonl.gz (16 dev seeds, mask on), maskoff/ (42152–42159, report only),
card_sample/ + DATASET_CARD.json (§6). `jobs.json`, `logs/`, `result.json`, `SHA256SUMS`.

Reproduce the aggregate: `python3 research/rsi/e20_regret_aux.py recompute research/rsi/evidence/e20_regret_aux_20261130`.
