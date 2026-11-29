# M25 — best-of-continuation oracle (teacher v3 step 1)

Brief 2026-11-29-i, task M25; preregistration T-20261128-110 (commit a70ffb3); lane A.
Module: `research/rsi/m25_best_of_continuation.py` (opt-in; oracle_lookahead.py M16 defaults and m19_oracle_horizon.py unchanged).

**H25 SUPPORTED** (preregistered rule: flip share >= 10%).

| quantity (200 M16/M19 audit states, H = 120, K_HOLD = 8) | value |
|---|---|
| teacher-continuation-fatal outcomes on danger states (175 states) | 658 |
| ... witnessed safe by the E13 ORACLE-48500 student continuation | **275 (41.8%)** |
| ... of which teacher death inside the hold (unflippable) | 127 (0 flips) |
| flip share after the hold | 275 / 531 = 51.8% |
| teacher-safe but student-fatal outcomes (student alone is not better) | 337 |
| mean safe-set size teacher / student / best-of | 14.71 / 14.40 / 16.09 |
| empty safe sets (any) | 0 |
| teacher label pre-hit oracle-fatal: teacher cont. / best-of | 0.34 / 0.22 (within hold 0.08, after 0.14) |
| E8 child-48600 label pre-hit oracle-fatal: teacher cont. / best-of | 0.38 / 0.21 |
| K = 0 policy hit within 120 frames, pre-hit: teacher / student | 0.37 / 0.38 |
| oracle (full) label changes best-of vs teacher cont. | 22 / 200 (pruned 21; pruned vs full 0) |

Validity: replay digests = M16 pass 1 on 4/4 seeds; teacher identity 12 states x 19 outcomes = 228/228 equal M19 (all fields incl. 60-frame prefix);
fresh-process fidelity 12/12 (10 student-hold + 2 K = 0); 1 thread at every fork after loading the student.

Decisions 546,110 (replay 18,662 + lookahead 477,908 + fidelity 49,540) + 4,650 engineering before preregistration; hard stop 1M. 16 jobs, all rc 0, run 3.3 min.
Library sha256 6c38384a... (validate_rebuilt_sim 6/6 PASS), shim a8e7beee..., torch 2.9.1+cu128 CPU, student model.pt cec33e93....

Interpretation: the two continuations fail on largely different outcomes, so about a third of M19's H = 120 "teacher label fatal" pre-hit verdicts
(0.34 -> 0.22) were artefacts of the teacher continuation. By the preregistered rule, future oracle labelling uses best-of-{teacher, best student}
at H = 120 as an opt-in config named `M25_BESTOF_H120` (not yet wired into a labeller; M16 defaults unchanged so M13/M16/M17/M19/M23 evidence still recomputes).

Files: `labels/*.student_h120.jsonl.gz` (student outcomes + recomputed teacher outcomes on the identity states), `fidelity/`, `identity_selection.json`,
`fidelity_selection.json`, `oracle_labels_bestof_h120.jsonl.gz` + `DATASET_CARD.json`, `M19_DATASET_CARD_ADDENDUM.json`, `jobs.json`, `result.json`, `SHA256SUMS`.
Recompute: `python3 research/rsi/m25_best_of_continuation.py recompute --out-dir research/rsi/evidence/m25_best_of_continuation_20261130`.
