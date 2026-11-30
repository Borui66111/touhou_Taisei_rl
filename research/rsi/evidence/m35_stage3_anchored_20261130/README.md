# M35 — anchored E17 AUX-ORACLE students on Stage 3 Easy (zero-shot)

Brief 2026-11-30-c, task M35. Preregistration **T-20261128-135** (commit 0328c81); result **T-20261128-136**.
Driver: `research/rsi/m35_stage3_anchored.py` (unchanged between preregistration and run).

## Verdict: H35 FALSIFIED

| candidate | per-seed alive frames (42152–42159) | mean | > 1897.875 |
|---|---|---|---|
| aux_oracle_48500 | 756, 756, 2548, 756, 756, 756, 756, 756 | 980.0 | no |
| aux_oracle_48600 | 2369, 3060, 1244, 1594, 1244, 1048, 1958, 1976 | 1811.6 | no |
| aux_oracle_48700 | 870, 1014, 837, 875, 870, 1065, 833, 883 | 905.9 | no |
| **arm** | | **1232.5** (0.68 × R) | 0/3 |

R = mean of M7's E8 children = 1816.875. The rule is FALSIFIED if the arm mean is ≤ R; here it is 1232.5.
Bombs 0, clears 0, timeouts 0, and 72/72 episodes end in a 3-death game over.

## Mechanism (report only)
- Laser-proximate deaths **0 / 72**, so no candidate is laser-blind by the H7 rule. M7's teacher share was also 0.0.
- Fatal classes (bullet_only / neither): 48500 24/0, 48600 19/5, 48700 22/2.
- Most episodes end before the first laser. M7 measured the teacher's first collision-active laser at logical frame 1179.
  - Episodes with at least one active-laser frame: 48500 1/8, 48600 6/8, 48700 1/8.
- **The first death comes at a fixed decision index on nearly every seed.**
  - 48500: 358 (7/8 seeds); 48600: 648 or 651 (8/8); 48700: 321 (8/8).
  - For comparison (M7, wall mask off): E8 child-48600 869–872, E8 child-48700 617–644, heuristic 415, teacher 1357–2657.
  - Stage 3's opening wave is seed-independent early on. The anchored students fail it deterministically, earlier than the E8 DAgger children they were fine-tuned from.
  - One reading (hypothesis, not tested): PPO + aux fine-tuning on Stage 1 over-specialised the policy to Stage 1's patterns.
- Mask intervention 0.009 / 0.056 / 0.000; fatal outward-wall commands 0.

## Validity
- Pipeline check before preregistration: M7's E8 child-48600 on Stage 3 Easy seed 42152 (m7 code unchanged) gave alive 1786 = committed, and its trace is identical to M7's.
- `validate_rebuilt_sim.py` 5/5 PASS on this build (lib sha256 18c42423…).
- Checkpoint sha256 equals E17's SHA256SUMS for every episode.
- 24 jobs, rc 0, longest 14.2 s.
- `python3 research/rsi/m35_stage3_anchored.py recompute research/rsi/evidence/m35_stage3_anchored_20261130` reproduces result.json.

## Decisions
- Pipeline check: 1,986. Evaluation: 34,380. **Total 36,366** (cap 150,000).

## Files
- `pipecheck/`: the pipeline-check episode and `pipecheck.json`. `SHA256SUMS.prereg` covers it.
- `eval/<candidate>/<seed>.{trace,report,lasercount}.jsonl.gz` and `.tsr` (replay) for each episode, plus `eval/jobs.json`.
- `result.json`, `SHA256SUMS`.
