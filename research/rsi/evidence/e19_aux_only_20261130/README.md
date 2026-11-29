# E19 / M29: does the PPO policy gradient contribute to E17's gain?

Brief claude/taisei-rsi-worker-brief-20261130-b.md, task M29. Preregistration: ledger T-20261128-122 (commit 34ac34a).
Driver: `research/rsi/e19_aux_only.py`. Tests: `research/rsi/test_e19_aux_only.py`.
Recompute: `python research/rsi/e19_aux_only.py recompute research/rsi/evidence/e19_aux_only_20261130`.
Control check C0: `research/rsi/evidence/e17_control_detcheck_20261130/` (276/276 train rows identical, all tensors equal).

## Verdict (preregistered rules)

**H29 INDETERMINATE.** change = (AUX-TEACHER − AUX-ONLY) / AUX-ONLY = +12.9% / −10.1% / +4.0%, mean **+2.3%**
(SUPPORTED needs ≥ +5% and AUX-TEACHER better on ≥ 2/3; it is better on 2/3 but the mean is short; FALSIFIED needs ≤ 0).
Bombs 0 in both arms; all candidates complete (128 jobs, 0 failed).

16-seed means (42152–42167), deterministic, mask on, skills NONE:

| parent | masked parent (E12) | AUX-ONLY (this run) | AUX-TEACHER (E17, committed) | change (AT vs AO) |
|---|---|---|---|---|
| 48500 | 5171.6 | 5763.6 (+11.4%) | 6509.7 (+25.9%) | +12.9% |
| 48600 | 5320.3 | 5703.1 (+7.2%) | 5125.7 (−3.7%) | −10.1% |
| 48700 | 5314.5 | 5865.3 (+10.4%) | 6102.6 (+14.8%) | +4.0% |

AUX-ONLY alone (no surrogate, no entropy bonus; aux CE + value loss on on-policy rollouts) beats the masked parents
on 3/3 (mean **+9.7%**), i.e. most of E17's +12.3% is reproduced by on-policy imitation through the PPO pipeline;
the policy-gradient terms add a small, parent-dependent amount at 100k PPO decisions that 3 parents cannot resolve.

## Mechanism (report only; AUX-ONLY / AUX-TEACHER)

| parent | KL to parent last / max | aux acc last-10 | unjustified stay | jitter | stay rate | M2 high-regret | EV last-10 |
|---|---|---|---|---|---|---|---|
| 48500 | 0.53 / 1.88 vs 0.05 / 1.56 | 0.672 vs 0.689 | 0.0565 vs 0.0562 | 0.022 vs 0.031 | 0.712 vs 0.686 | 0.115 vs 0.128 | **−7.91** vs 0.32 |
| 48600 | 0.34 / 2.28 vs 0.68 / 1.78 | 0.746 vs 0.698 | 0.0488 vs 0.0471 | 0.030 vs 0.030 | 0.688 vs 0.701 | 0.112 vs 0.118 | 0.60 vs 0.41 |
| 48700 | 0.37 / 2.17 vs 0.33 / 1.77 | 0.743 vs 0.717 | 0.0376 vs 0.0433 | 0.032 vs 0.031 | 0.691 vs 0.682 | 0.108 vs 0.115 | 0.49 vs 0.49 |

- Gate v2 FAIL 3/3 (as E17): unjustified stay 0.038–0.057 (limit 0.02); AUX-ONLY-48500 also fails the stay-excess rule (0.213 > 0.20). Jitter passes 3/3.
- Mask-intervention 0.001 / 0.004 / 0.003; fatal outward-wall (mask on) 0; beyond-teacher seeds 5 / 5 / 5 (E17 AUX-TEACHER 6 / 3 / 4); AUX-TEACHER better on 8/16 seeds for each parent; 0 clears, 0 timeouts.
- Without the surrogate, the student fits the aux labels about as well or better on 2/3 parents (no policy-gradient term pulling away), and its KL to the parent still reaches ~2 nats: the drift comes from the aux CE toward teacher labels on its own states.
- AUX-ONLY-48500's critic EV over the last 10 updates is −7.9 (the warm-up extension fired, as in E17); this is reported, not explained.
- Single-factor check: the critic-warm-up train.jsonl rows of every AUX-ONLY candidate are identical to E17 AUX-TEACHER's (79 / 40 / 40 rows).
- Mask-off (report only, 42152–42159): mean alive 4730.9 / 5839.4 / 5630.8, outward-command rate 0.004 / 0.004 / 0.002, fatal outward deaths 0 / 0 / 1; gate v2 FAIL on unjustified stay only.

## Data quality (§6)

`aux_only_<parent>/DATASET_CARD.json` per final aux buffer (teacher labels everywhere). 100-state uniform sample
(full 18-action lookahead, H = 60): final-label oracle-fatal 0.01 / 0.02 / 0.02 (= teacher label; no relabelling).

## Decisions

Per candidate 469,159 / 447,531 / 452,750 (training 140,832 / 120,832 / 120,832 + mask-on eval + mask-off eval +
card sample; hard stop 800,000). Total 1,369,440 + C0 140,832 + smoke 3,072 before preregistration. Longest job 336 s;
run 22:01–22:18 UTC (06:01–06:18 SGT). Library sha256 fecd9e76… (validate_rebuilt_sim 5/5 PASS), torch 2.9.1+cu128 CPU,
nothreads shim a8e7beee….

## Files

- `jobs.json` (provenance + 128 jobs, all rc 0), `logs/`.
- `aux_only_<parent>/`: `arm_config.json` (the injected policy_loss_coef 0.0 / entropy_coef 0.0), `model.pt` (not promoted),
  `train.jsonl`, `boundaries.json`, `steps.jsonl.gz`, `buffer_labels.npz`, `DATASET_CARD.json`, `card_sample/`,
  `eval_<seed>.trace|report.jsonl.gz` (16 mask-on), `maskoff/` (8 mask-off).
- `result.json`, `SHA256SUMS`.
