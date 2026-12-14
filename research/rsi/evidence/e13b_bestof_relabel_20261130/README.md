# M27 / E13b — hindsight-oracle DAgger with the best-of H = 120 oracle

Brief `claude/taisei-rsi-worker-brief-20261130.md` task M27 (lane A). Preregistration **T-20261128-115**
(commit d267b89); result event **T-20261128-117**. Driver `research/rsi/e13b_bestof_relabel.py`.

**Verdicts (preregistered): H27a INDETERMINATE, H27b INDETERMINATE.**

| parent | E13b (best-of H = 120) | E13 ORACLE (M16 oracle) | Δ vs ORACLE | E13 CONTROL | Δ vs CONTROL |
|---|---|---|---|---|---|
| 48500 | 6202.0 | 6384.25 | −2.9% | 5950.69 | +4.2% |
| 48600 | 5722.75 | 5720.94 | +0.03% | 4853.50 | +17.9% |
| 48700 | 5703.69 | 5436.00 | +4.9% | 6098.69 | −6.5% |
| mean | | | **+0.7%** (needed ≥ +5%) | | **+5.2%** (needed ≥ +10%) |

16 dev seeds 42152–42167, deterministic, unmasked, skills NONE (M17's evaluation). Bombs 0 in 48 episodes;
all 3-death game overs. Gate v2 FAIL 3/3 on unjustified stay only (0.057 / 0.063 / 0.054; jitter passes).
Fatal outward-wall 1 / 0 / 0 (E13 ORACLE 0 / 1 / 6). Beyond-teacher seeds 5 / 5 / 4 (E13 ORACLE 4 / 3 / 5).

Mechanism (final E13b-48600 student, M16 audit protocol, seeds 47000–47003, 100 pre-hit + 100 uniform):
student pre-hit oracle-fatal **0.19 under the M16 oracle** (E13 ORACLE 0.141, E13 CONTROL 0.280; 14/19 are
stays) and **0.13 under M25_BESTOF_H120** (report only); uniform 0.00 under both.

Relabelling (48500 / 48600 / 48700): hits 59 / 43 / 38; relabelled 7,080 / 5,160 / 4,560 (none dropped);
changed 579 / 539 / 762; QA-4 split of changed labels: teacher dies within the hold 308 / 254 / 233, after
271 / 285 / 529; empty best-of safe set 19 / 9 / 50. Iteration 0 rollouts are identical to E13 ORACLE's on
3/3 parents; on those same states 138 / 170 / 72 labels differ from E13 ORACLE's.

Checks before the preregistration (`lazycheck/`, `fidelity/`, `g0/`, `SHA256SUMS.prereg`): lazy best-of label
= full best-of label on M25's 200 states 200/200 (289 evaluated continuations equal the committed outcomes);
fidelity 12/12 (fork vs fresh); G0 5544.

Decisions per candidate 1,585,964 / 1,738,830 / 1,608,818 (hard stop 7M; relabel lookahead 1.08M / 0.89M /
1.10M) + pre-registration checks 89,934 = **5,023,546**. 165 jobs, 0 failed, longest 812 s, run 27 min.

Recompute: `python3 research/rsi/e13b_bestof_relabel.py recompute research/rsi/evidence/e13b_bestof_relabel_20261130`
(result.json and the 3 DATASET_CARD.json reproduce; manifest checked). Aggregate features are not saved
(`aggregate_features_not_saved.json`; reproducible by replay of `relabel/it*.steps.jsonl.gz`, digests checked).
model.pt files are not promoted. Their `training_state.labels` text is inherited from e13 ("pruned oracle");
the DATASET_CARDs are authoritative.
