# M19 — oracle horizon H = 120 vs H = 60, K = 0 teacher reference, QA-4 hold split

Brief 2026-11-29-h, task M19 (lane B). Preregistration **T-20261128-101** (commit 56f4a11); result event T-20261128-102.
Code: `research/rsi/m19_oracle_horizon.py` (opt-in; `oracle_lookahead.py` and its M16 defaults are unchanged).

**States:** M16's exact 200 audit states (`../m16_oracle_hitfix_20261129`, 100 pre-hit + 100 uniform, E8 child-48600 on
training seeds 47000–47003). M16's committed pass-1 rollouts were replayed; every per-step digest matched.

**Validity: PASS.**
- 3,600/3,600 H = 120 children reproduce M16's committed H = 60 outcome in their 60-frame prefix (alive, death frame,
  frames, final digest, digest-sequence hash, minimum bullet distance).
- Fresh-process fidelity 12/12 (10 hold actions + 2 K = 0 references).
- Labelling processes single-threaded (1 thread at every fork).

**H19 (H = 60 is long enough): FALSIFIED.** 26 of the 175 danger states (14.9% > 10%) have a different safe set at H = 120.
→ By the preregistered rule, future oracle labelling (after M17) uses **H = 120**.
- H = 120 safe sets are subsets of the H = 60 ones on all 200 states. Mean size 15.63 → 14.71; no empty safe set.
- 184 (state, action) outcomes flip from safe to fatal. Their hits fall at frames 61–80 (91), 81–100 (30) and 101–120 (63).
- The full oracle label changes on 16 states, and so does the pruned label. Pruned vs full at H = 120: 1/200.

| pre-hit stratum (100 states) | H = 60 | H = 120 |
|---|---|---|
| teacher label oracle-fatal | 0.20 | **0.34** |
| … death inside the 8-frame hold | 0.08 | 0.08 |
| … death after the hold | 0.12 | 0.26 |
| K = 0 reference: teacher policy from t = 1 is hit | 0.22 | **0.37** |
| E8 child-48600 (student) label oracle-fatal | 0.24 | 0.38 |

Uniform stratum: teacher 0.00 / 0.02, K = 0 reference 0.00 / 0.02, student 0.01 / 0.04.
Teacher-fatal labels whose K = 0 teacher policy also gets hit: 18/20 (H = 60), 32/34 (H = 120).

**Caveat (preregistered limit):** after the hold, the continuation is the E2 teacher. So frames 61–120 can add deaths that
the teacher's own continuation causes. H = 120 measures the oracle as it would be used, not true survivability.

Decisions: 507,198 (replay 18,662 + lookahead 451,193 + fidelity 37,343) + 2,370 engineering before prereg; hard stop 1M.
Library sha256 f02602b5…; shim a8e7beee…. Labelling took 2.5 min on 2 cores.

Files: `result.json`, `labels/<seed>.h120.jsonl.gz` (18 + K = 0 outcomes per state, each with its 60-frame prefix),
`oracle_labels_h120.jsonl.gz` (per-state safe sets / labels at both horizons), `DATASET_CARD.json`,
`M16_DATASET_CARD_ADDENDUM.json` (M16 card + the QA-4 hold caveat), `fidelity/`, `fidelity_selection.json`, `jobs.json`, `SHA256SUMS`.
Reproduce: `python3 research/rsi/m19_oracle_horizon.py recompute --out-dir research/rsi/evidence/m19_oracle_horizon_20261129`.
