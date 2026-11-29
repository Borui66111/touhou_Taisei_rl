# E13 / M17 — hindsight oracle relabelling DAgger (brief 2026-11-29-h)

Preregistration: ledger **T-20261128-97** (commit b2e5ca7). Script: `research/rsi/e13_oracle_relabel.py`.
`python3 research/rsi/e13_oracle_relabel.py recompute research/rsi/evidence/e13_oracle_relabel_20261129`
reproduces `result.json` and the six `DATASET_CARD.json` files from the committed outputs.

## Verdict: H17 **INDETERMINATE** (preregistered rule)

16 dev seeds 42152–42167, deterministic argmax, skills NONE, no wall mask (as E9).

| parent | CONTROL (fresh E9-ON) | ORACLE | paired rel. change | seeds ORACLE > CONTROL |
|---|---|---|---|---|
| 48500 | 5950.7 | 6384.2 | +7.3% | 10/16 |
| 48600 | 4853.5 | 5720.9 | **+17.9%** | 11/16 |
| 48700 | 6098.7 | 5436.0 | **−10.9%** | 6/16 |

Mean paired change **+4.8%** (SUPPORTED needs ≥ +10% and no parent < −10%; FALSIFIED needs ≤ 0) → INDETERMINATE.
Bombs 0 on all 96 episodes; 0 clears; all game overs.

**Mechanism check: PASS.** M16 audit protocol on the final 48600 students (training seeds 47000–47003,
100 pre-hit + 100 uniform states, full 18-action lookahead): student pre-hit oracle-fatal rate
ORACLE **0.141** (14/99) vs CONTROL **0.280** (28/100), relative reduction 49% (≥ 25% required).
Uniform stratum 0.01 vs 0.03. Fatal stays among the student's fatal actions: 3/14 vs 14/28.

**CONTROL reproduces committed E9-ON exactly** (5950.6875 / 4853.5 / 6098.6875, relative difference 0.0 on all
three parents; ORACLE-48600's iteration-0 rollout also equals E9-ON's). The E9 numbers are reproducible.

## Relabelling statistics (ORACLE)

| parent | hits | relabelled states | danger | label changed | changed: teacher dies ≤ 8 (hold) / > 8 | empty safe set |
|---|---|---|---|---|---|---|
| 48500 | 49 | 5,880 | 4,757 | 558 (9.5%) | 250 / 308 | 14 |
| 48600 | 40 | 4,800 | 4,261 | 598 (12.5%) | 208 / 390 | 42 |
| 48700 | 42 | 5,040 | 4,490 | 664 (13.2%) | 202 / 462 | 24 |

Per iteration (relabelled / changed share): 48500 960/0.24, 2760/0.06, 1440/0.09, 720/0.04;
48600 1800/0.18, 1080/0.10, 840/0.11, 1080/0.06; 48700 1200/0.15, 1080/0.04, 1320/0.13, 1440/0.18.
No target was dropped at the cap.

## Secondary (report only)

- FREEZE gate v2 (mask off): FAIL 6/6, all on the unjustified-stay rule (ORACLE 0.053 / 0.035 / 0.042;
  CONTROL 0.058 / 0.052 / 0.053; limit 0.02); CONTROL-48500 also stay excess 0.246. Jitter 0.02–0.05 (passes).
  Raw stay rate ORACLE 0.669 / 0.645 / 0.687 vs CONTROL 0.737 / 0.679 / 0.700.
- Fatal outward-wall commands (audit v2): ORACLE 0 / 1 / **6**, CONTROL 0 / 0 / 0 (not an M17 criterion;
  E9's guardrail would have been ≤ 2 per 16 episodes).
- Beyond-teacher seeds (vs T-66 teacher): ORACLE 4 / 3 / 5, CONTROL 4 / 4 / 4.
- Divergence step vs the E8 child: constant within each candidate (353–377).
- Training rollout mean alive per iteration: ORACLE-48500 6935 / 2483 / 4721 / 8568 (CONTROL 6935 / 1498 / 5111 / 6242);
  ORACLE-48700 5205 / 6230 / 4800 / 4406 (CONTROL 5205 / 6842 / 6135 / 6466).

## Data quality (strategy §6)

`<candidate>/DATASET_CARD.json` for each final aggregate (80,000 states). Oracle-fatal label rate on a uniform
sample of 100 alive vulnerable aggregate states (full lookahead): ORACLE final labels 0.00 / 0.01 / 0.01
(teacher labels on the same states 0.02 / 0.01 / 0.03); CONTROL 0.03 / 0.01 / 0.03. Labels + per-step moves and
digests are saved (`aggregate_labels.npz`, `relabel/`); features (175 MB) are not, as they exceed 60 MB — they are
reproducible by replay (digests checked).

## Integrity

- Fidelity spot-check before relabelling (`fidelity.json`): 12/12 fork-vs-fresh pairs identical and equal to M16's
  committed outcomes.
- Every label job replayed the training rollout with per-step digest equality and teacher-label equality (fail closed);
  no job failed (219 jobs, rc 0).
- Decisions per candidate (hard stop 5M): ORACLE 2,741,926 / 2,742,710 / 2,588,342; CONTROL 350,684 / 599,191 / 356,724;
  + fidelity check 66,220 → run total **9,445,797**. Engineering checks before preregistration 84,856 (disclosed in T-97).
- Longest job 1,941 s (ORACLE-48700 training); whole run 74 min (12:32–13:46 UTC) on 2 cores.
- Library sha256 a6522596… (this session's build, validate_rebuilt_sim 6/6 PASS); torch 2.9.1 (PyPI, CPU use).
- No sealed seed (43000–43099) used; no dev seed trained on. model.pt files are not promoted.
