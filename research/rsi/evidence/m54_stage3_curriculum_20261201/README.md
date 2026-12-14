# M54 / E24 — Stage 3 curriculum step: v3.1-label DAgger from the E22c children (lane B)

Brief: `claude/taisei-rsi-worker-brief-20261201.md` task M54 (carried unchanged by brief 2026-12-01-b).
Preregistration: ledger **T-20261128-169** (commit 77112c2, pushed before the native run). Driver:
`research/rsi/m54_stage3_curriculum.py` (unchanged since the preregistration). Result: ledger T-20261128-173.

## Verdict: H54 **SUPPORTED**

| parent | zero-shot S3 R_p | child S3 | change | S3 seeds better | child S1 (20k) | M51 ref | retention | S1 clears (M51) |
|---|---|---|---|---|---|---|---|---|
| 48500 | 4,134.1 | **7,564.8** | +83.0% | 7/8 | 12,431.4 | 12,598.2 | 0.987 | **16/16** (13) |
| 48600 | 2,965.4 | **6,910.6** | +133.0% | 8/8 | 12,701.9 | 12,463.9 | 1.019 | 13/16 (15) |
| 48700 | 3,331.5 | **5,438.9** | +63.3% | 6/8 | 11,755.1 | 12,390.7 | 0.949 | 14/16 (14) |

- Mean Stage 3 change **+93.1%** (≥ +50%), 3/3 improve, arm Stage 3 mean **6,638.1** (≥ 3,802.25 E2 teacher; = 0.90 of
  the v3.1 teacher's 7,367.25; 48500 alone 1.03×), every retention ≥ 0.90, Bombs 0, fatal outward-wall 0 over all 72
  child episodes (and the 24 zero-shot episodes).
- Stage 1 clears 43/48 (16 / 13 / 14) vs the parents' M51 42/48.

## Report only
- Stage 3 deaths 24 per candidate (3 lives × 8 seeds; every episode ends in a game over below the 10k cap), first hit
  after decision 635 on 8/8 for every arm (the parents too), distinct first-hit decisions 8 / 7 / 8 (parents 7 / 7 / 7),
  every episode reaches a collision-active laser; laser-proximate deaths 0 / 2 / 2 of 24 (parents 0 / 0 / 0).
- Agreement with v3.1 on own Stage 3 vulnerable states: 0.29 / 0.19 / 0.31 (parents) → 0.51 / 0.51 / 0.60.
- Mask intervention on Stage 3: 0.070 / 0.022 / 0.014 (parents) → 0.025 / 0.012 / 0.003.
- Training: Stage 3 rollouts mean alive 3,040 → 3,482 → 5,843 (48500), 2,440 → 3,304 → 6,365 (48600),
  3,939 → 3,582 → 6,456 (48700); the Stage 1 iteration after the first Stage 3 iteration dropped (5,550 / 8,088 /
  9,964) and recovered by iteration 3 (10,000 / 10,000 / 9,894; 10k training cap). Final train accuracy 0.858 / 0.843 /
  0.850.
- DATASET_CARDs (`e24_s3cur_of_*/DATASET_CARD.json`): 150,000 states each (75k per stage); v3.1 ≠ v3-m3 on 6.9 / 5.5 /
  5.4% of Stage 3 states and 0% of Stage 1; NOMOVE-override states 18,447 / 17,776 / 17,763 (Stage 3 only); labels
  mask-invalid 329 / 154 / 80; QA-12 collapsed near-tie (< 0.01) 0.0079 / 0.0078 / 0.0081 (old field < 1: 0.72 / 0.72 /
  0.75). Oracle-fatal sample (M25_BESTOF_H120, n = 100, 54 / 52 / 48 Stage 3 states): v3.1 label fatal 5 / 2 / 0
  (Stage 3: 4 / 2 / 0), E2 label fatal 4 / 2 / 1.

## Decisions
1,669,063 charged (zero-shot + training 150,000 + evaluation + card 121,897 / 126,984 / 124,830; per candidate
568,088 / 563,803 / 537,172 ≤ 900,000) + checks 16,896 + card-label smoke ~1,620. 0 failed or skipped jobs.

## Files
`checks/` (pre-registration checks, SHA256SUMS.prereg), `run_meta.json` (jobs, charges, library and shim sha256),
`e24_s3cur_of_<p>/` (`model.pt` — not promoted; `train.jsonl`, `steps/it0..5.steps.jsonl.gz`, `aggregate_labels.npz`,
`DATASET_CARD.json`, `card_sample/`, `zero_shot/`, `eval_s3/`, `eval_s1/` with compact traces, reports, observer rows,
laser logs, fatal classification and the `.tsr` of every won episode, `train_it*.log`), `result.json`, `SHA256SUMS`.
`python3 research/rsi/m54_stage3_curriculum.py recompute research/rsi/evidence/m54_stage3_curriculum_20261201` →
`result_reproduced`, `cards_reproduced`, 0 manifest mismatches.

## Limits
One training run per parent; dev seeds share opening prefixes (F2). The parents' R_p was measured in this run (no
committed Stage 3 reference for the E22c children). The children got 150k more teacher-labelled decisions than the
parents, so "curriculum vs more data" is not separated (the Stage 3 data is the point of the task). v3.1 still
mis-extrapolates curving trails at long horizons; TSKILL3 v1 laser TTI keeps the visual radius (QA-13). The best-of
oracle's continuations were developed on Stage 1, so Stage 3 card numbers are a weaker lower bound.
