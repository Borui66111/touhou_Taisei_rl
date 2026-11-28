# E8a: E7 student–teacher gap diagnosis (brief M2; plan T-20261128-68, result T-20261128-70)

Checkpoint E7 DAgger seed 48700, no training. Rebuilt simulator, Stage 1 Easy, deterministic argmax.
Metrics are over alive, vulnerable decisions. Regret is measured in teacher-score units.
Recompute with no simulator: `python research/rsi/e8a_imitation_gap.py --recompute research/rsi/evidence/e8a_imitation_gap_20261128`.

**Validity gate: passed.** Student-driven alive frames were 4797 / 2035 / 6211 and teacher-driven 3184, identical to T-66. The refactored `risk_aware_action` matched the pre-refactor loop on all 17,027 native states.

## Preregistered verdict: GENERALISATION_OR_CAPACITY, sub-label GENERALISATION

| | student-driven (3 ep, n=12,146) | teacher-driven (1 ep, n=2,885) |
|---|---|---|
| (a) exact 18-way agreement | 0.513 | 0.812 |
| (b) 9-direction agreement | 0.528 | 0.818 |
| (c) mean regret / p90 / p99 | 4.26 / 7.2 / 80.0 | 1.55 / 0.6 / 46.6 |
| (c) frac regret > 1 / 5 / 20 | 0.245 / 0.115 / 0.059 | 0.089 / 0.049 / 0.023 |
| (e) teacher top-2 margin median; frac < 1 | 0.06; 0.842 | 0.00; 0.936 |

(d) Student-driven, 60 decisions ending at each of 9 hits (n=468) vs the rest (n=11,678):

| | pre-hit | rest |
|---|---|---|
| exact agreement | 0.256 | 0.523 |
| frac regret > 5 | **0.626** | 0.095 |
| mean regret | 33.9 | 3.07 |

How each rule came out (thresholds were fixed before the run):
- **R1 label ambiguity: not met, narrowly.** 0.496 of disagreements had regret < 1 (needed ≥ 0.5), with median margin 0.44 (needed < 1). However, the 24% of disagreements with regret > 5 carry 91% of total regret.
- **R2 compounding before hits: not met.** The pre-hit high-regret rate is 6.6× the rate elsewhere (needed ≥ 3×), but the rate elsewhere is 0.095, above the 0.05 ceiling, so the rest is not "fine".
- **R3: GENERALISATION.** The teacher-driven high-regret rate is 0.42× the student-driven rate, outside 0.5–2×. Agreement on teacher-driven states (0.81) matches the training accuracy (0.77–0.78), and on the student's own states it drops to 0.51. That pattern is covariate shift, not a capacity ceiling.

## Implication for E8 (as preregistered)

Do not run the width sweep (E8b) yet. The next step is more on-policy data or better generalisation to the student's own states.

Secondary findings, not verdicts, to inform the design:
- The near-tie labels are real: 84% of vulnerable states have a teacher margin below 1. They inflate disagreement counts but contribute little regret, so soft targets would mainly stop the network spending effort on ties.
- Costly errors cluster before hits (63% high-regret). DAgger weighted toward the pre-hit window is a plausible addition.

## Limits

- Pilot N: one checkpoint, 3 student-driven episodes and 1 teacher-driven episode, 12 hits in total. R1 missed its threshold by 0.4 percentage points.
- The teacher is a heuristic, so low regret does not mean low risk.
- An earlier attempt crashed after the student-driven arm (13,643 decisions, nothing saved; see T-20261128-69). Total M2 compute was 30,670 decisions, within the amended ≤250k budget.
