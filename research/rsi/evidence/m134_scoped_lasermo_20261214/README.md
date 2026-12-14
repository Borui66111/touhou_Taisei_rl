# M134 — stage-scoped moving-laser hazard (S5/S6 only) in the combined fork (lane B)

Brief `claude/taisei-rsi-worker-brief-20261214-e.md`, lane B (supervisor Cycle 94). LONG, run 1 of ≤ 2.

**H134:** adding `tti_fork_lasermo` moving-laser hazards to the combined fork **only on Stages 5 and 6** raises
Stage 5 Easy survival and clears of the M121 ARM stack, with Stage 6 Easy held.

## 1. Step-0 declaration (committed before any step-0 metric on the declared sample)

- Script `research/rsi/m134_step0.py` (+ `test_m134_step0.py`), a thin rebinding of the pinned `m129_step0.py`
  (d8b03026…, unchanged: `frames_for`, `row_ok`, `within`, M128 R1 set, `coverage_block`, `select`); rebound constants
  only: members lm_fd1_m0 / lm_fd1_m1, increment line 2.5 points, coverage gate 0.50. Its child is m129_step0's comb-row
  'deaths' child extended to the full trace with the M134 guard accounting (re-stated; disclosed).
- `step0/declaration.json`: members, GUARD_S56 sample (48 spent M121 CP1 ARM val episodes, S5E 146000–146007 + S6E
  146100–146107 × 48500 / 48600 / 48700), exclusion = decisions k − 60 … k of every life loss k (trace pre-alive 1,
  post-alive 0), gated deaths = M128's 35 R1 life losses (k − 5 coverage), rule, exact cost.
- **Rule (brief, verbatim):** select the member with the highest coverage at k − 5 of M128's 35 R1 deaths whose
  increment (share of GUARD_S56 decisions where member+comb predicts a hit within 30 for the played action and comb does
  not) ≤ 2.5 points; ties → lower increment. Gate: selected coverage ≥ 0.50. No eligible member → **FALSIFIED at step
  0** (final).
- **Budget (disclosed, written reason):** the brief's step-0 line is ≤ 0.6M, but the briefed GUARD_S56 sample costs
  exactly its committed trace lengths, **944,166 decisions** (S5E 376,279 + S6E 567,887). The guard set is fixed by the
  brief and cannot be cut without changing the criterion; the whole M134 projection (step 0 0.94M + checks ≤ 0.25M +
  CP1 ≈ 1.9M + CP2 ≈ 1.0M + replays ≤ 0.06M ≈ 4.2M) stays inside the 4.5M task budget. Declared line 960,000.
- Plumbing smoke (outside the sample; computed before the declaration): `smoke/` = M126 CP1 ARM1 (= M121 ARM exactly)
  S5E 48500 / 162005: re-simulated 6,708 decisions, comb shield rows reproduced at every checked decision, v1 == the
  policy's TTI, pass.
