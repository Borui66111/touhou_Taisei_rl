# M36 — teacher v3 candidate: true collision geometry, scored by the oracle (brief 2026-11-30-c)

Preregistration **T-20261128-132** (commit 4d929a0). Driver `research/rsi/m36_teacher_geom.py`; scorer
`risk_aware_teacher.risk_aware_scores_geom` (E2 functions unchanged; bit-identity fuzz in `test_m36_teacher_geom.py`).

**Verdict: H36 FALSIFIED** by the preregistered rule: on set B the m3 teacher's pre-hit label oracle-fatal rate
equals E2's (24/99 = 0.242 vs 24/99 = 0.242; FALSIFIED iff m3 >= E2). Set A passes all three SUPPORTED checks
(pre-hit 0.15 vs 0.22 <= 0.165; uniform 0.02 vs 0.02; K0 pre-hit 0.05 vs 0.37).

| set / teacher | pre-hit label fatal | uniform label fatal | K=0 pre-hit hit | stay share | labels changed vs E2 |
|---|---|---|---|---|---|
| A e2 | 22/100 | 2/100 | 0.37 | 0.395 | — |
| A m0 | 15/100 | 2/100 | 0.02 | 0.485 | 0.36 |
| A **m3** | 15/100 | 2/100 | 0.05 | 0.46 | 0.305 |
| A m6 | 17/100 | 2/100 | 0.10 | 0.44 | 0.23 |
| B e2 | 24/99 | 1/100 | 1.00 | 0.51 | — |
| B m0 | 22/99 | 1/100 | 0.13 | 0.565 | 0.30 |
| B **m3** | 24/99 | 1/100 | 0.22 | 0.565 | 0.26 |
| B m6 | 25/99 | 1/100 | 0.22 | 0.555 | 0.235 |

Set B K=0 E2 = 1.00 by construction: set-B pre-hit states lie within 120 decisions before an E2 hit on E2's own
deterministic trajectory. No margin would pass post hoc (m0 fails set B pre-hit 0.222 > 0.75 x 0.242).

**Report only (dev 42152-42159, never used to choose):** the m3 teacher as a policy (deterministic, mask off) survives
the full 10,000-frame cap on 6/8 seeds (0 deaths), mean alive **9973.4** vs E2's committed 6978.125 (x1.43), 0 Bombs.

Reading: the oracle label metric scores the teacher's *first action* (held 8 frames, then the E2 teacher / E13 student
continue). Under it the true geometry does not reduce fatal labels on held-out set B. As a *policy* (K = 0) the
geometry teacher is far safer on both sets. The label metric and the policy metric disagree; see result.json `h36`.

## Validity
Precheck before prereg (checks/): fork-vs-fresh 12/12, identity vs committed M19/M25 outcomes 72/72. Set A: M16
digests + E2 scores/labels reproduced on all 18,662 replayed decisions; recomputed best-of safe sets = M25's on
200/200. Set B: digests checked at every replayed decision; post-run fork-vs-fresh 6/6; 1 thread at every fork.
`python3 research/rsi/m36_teacher_geom.py recompute --out-dir <this dir>` reproduces result.json, the labels file
and DATASET_CARD.json.

**Failed attempt 1 (infrastructure, not evidence; attempt1/jobs_attempt1.json):** the set-A label process aborted
after 5.2 s on its own fail-closed check, which compared double-rounded scores (round(round(x, 6), 4)) with M16's
round(x, 4). Fixed by checking the unrounded scores (no measurement code changed); charged an upper bound of 50,000.

## Decisions
Total 1,209,604 (hard stop 1.5M): set A replay 18,662 + K0 70,099; set B pass 1 35,719 + replay 35,719 + lookahead
and K0 826,645; dev reference 80,000; set-B fidelity 29,666; precheck 63,094; failed attempt 1 <= 50,000.
