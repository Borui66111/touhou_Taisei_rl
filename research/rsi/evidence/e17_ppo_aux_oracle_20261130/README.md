# E17 / M23: PPO v2.1 warm start with a constant oracle-label auxiliary loss

Brief claude/taisei-rsi-worker-brief-20261129-i.md, task M23. Preregistration: ledger T-20261128-108 (commit 1f17498).
Driver: `research/rsi/e17_ppo_aux_oracle.py`. Tests: `research/rsi/test_e17_ppo_aux_oracle.py`.
Recompute: `python research/rsi/e17_ppo_aux_oracle.py recompute research/rsi/evidence/e17_ppo_aux_oracle_20261130`.

## Verdict (preregistered rules)

- **H23a SUPPORTED**: AUX-ORACLE beats its masked E8 parent on 3/3 parents. Changes are +20.4% / +1.3% / +18.0%, mean +13.2% (at least +5% needed). None is below −10%, the gate v2 jitter rule passes 3/3, and Bombs = 0.
- **H23b INDETERMINATE**: AUX-ORACLE minus AUX-TEACHER is +0.9 points in mean change (at least +5 needed). ORACLE is better on 2/3 parents. The mechanism check fails: the student's pre-hit oracle-fatal rate is 0.23 for ORACLE and 0.19 for TEACHER.

16-seed means (42152–42167), deterministic, mask on:

| parent | masked parent (E12) | E12 child | AUX-ORACLE | AUX-TEACHER |
|---|---|---|---|---|
| 48500 | 5171.6 | 3888.8 | 6227.3 (+20.4%) | 6509.7 (+25.9%) |
| 48600 | 5320.3 | 5451.6 | 5390.3 (+1.3%) | 5125.7 (−3.7%) |
| 48700 | 5314.5 | 4612.4 | 6270.4 (+18.0%) | 6102.6 (+14.8%) |

## Files

- `fidelity.json`, `fidelity/`: pre-relabelling spot-check against M16, 12/12 PASS.
- `jobs.json`: provenance and all 228 jobs (all rc 0), plus `logs/`.
- `aux_<arm>_<parent>/` contains:
  - `model.pt` (not promoted) and `train.jsonl` (per rollout: aux loss/accuracy, KL to the parent on the rollout, training-time mask activity, label boundaries);
  - `boundaries.json` and `steps.jsonl.gz` (every training decision: seed, k, move, alive, digest, teacher label);
  - `buffer_labels.npz` (final aux-buffer labels: teacher and final);
  - `relabel/` (ORACLE only: replays, targets, oracle label outputs);
  - `DATASET_CARD.json` and `card_sample/` (oracle-fatal rate on 100 uniform buffer states);
  - `eval_<seed>.trace|report.jsonl.gz`;
  - `mech/` (48600 only: M16 audit protocol).
- Features are not saved because they exceed 60 MB. They can be reproduced by replaying `steps.jsonl.gz` (digests are checked).
- `SHA256SUMS`.
