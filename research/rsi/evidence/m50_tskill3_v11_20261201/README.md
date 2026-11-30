# M50 — TSKILL3 v1.1 (velocity- and laser-correct time-to-impact), Stage 3 validation

Brief 2026-11-30-g, task M50 (lane B). **Preregistration only so far; the native run is not launched before
00:00 SGT 2026-12-01** (`m50_tskill3_v11_validate.py run` refuses earlier).

- Schema: `my_test/native_rl/obs_tskill3.py`, `schema='tskill3_v1.1'` (opt-in; `tskill3_v1` stays the default and
  bit-identical, fuzzed against a frozen copy in `research/rsi/test_m50_tskill3_v11.py`). Only the 18 TTI values change:
  PFLAG_NOMOVE bullets use `position - previous_position`; laser segments use `max(hw - 4, 2)` (QA-13).
- Driver: `research/rsi/m50_tskill3_v11_validate.py` (design, strata, predictors and criteria in its docstring and in
  the plan event).
- `precheck/`: pipeline check before preregistration — the rollout child (E2 teacher, Stage 3 Easy, 10k cap) on dev
  seed 42152 reproduces M37's committed `s3_e2/42152` (alive 3,929 = 3,929; 4,129 / 4,129 moves identical).
  Reproduction only; the per-decision hazard flags in these step rows are not used for anything.
- Engineering smoke before preregistration (not committed; training seeds outside the design): rollout on Stage 3
  47950 (2,700 decisions), label of 4 states (replay 608 + holds 3,903), one fresh-process hold (653, identical to the
  fork incl. the hit-cause record), regression child on Stage 1 47801 (2,000 decisions, v1.1 == v1 on 2,000 / 2,000).

Run (after 00:00 SGT 2026-12-01):

```
python research/rsi/m50_tskill3_v11_validate.py run --library <lib> --resource-path <res> \
  --out-dir research/rsi/evidence/m50_tskill3_v11_20261201/run --nothreads-shim <liboracle_nothreads.so> --nproc <nproc>
python research/rsi/m50_tskill3_v11_validate.py recompute --out-dir research/rsi/evidence/m50_tskill3_v11_20261201/run
```

## Result (run 2026-12-01 01:55–01:57 SGT, lane B)

Plan events: T-20261128-157 (design, criteria) + T-20261128-159 (supervisor Cycle 16 amendment: component verdicts
H50v / H50l, committed before any outcome). Evidence: `run/` (`result.json`, `SHA256SUMS`;
`m50_tskill3_v11_validate.py recompute --out-dir …/run` → identical, 0 manifest mismatches).

| | v1 | v1.1 | v1 + velocity | v1 + laser | E2 geometry |
|---|---|---|---|---|---|
| O (NOMOVE bullet ≤ 128 px, n = 100 states × 18) | 0.891 | **0.923** | 0.923 | 0.891 | 0.790 |
| L (collision-active laser ≤ 96 px, n = 30 × 18) | 0.893 | **0.896** | 0.893 | 0.896 | 0.883 |
| U (neither, n = 50 × 18) | 0.896 | 0.898 | 0.897 | 0.897 | 0.820 |

- **Overall verdict (T-157, verbatim): FALSIFIED** — v1.1 on L = 0.896 < 0.90.
- **H50v (velocity rule): INDETERMINATE** — v1.1 on O 0.923 (needs ≥ 0.95 for SUPPORTED) but ≥ v1 + 0.03 (+0.032);
  Stage 1 regression bit-identical (2,000 / 2,000 on 47800). Not FALSIFIED (v1.1 > v1).
- **H50l (laser radius, QA-13): FALSIFIED** — n_L = 30 (exactly the pool; ≥ 30 so evaluated), v1.1 on L 0.896 < 0.90.
  Note: v1 itself is 0.893 on L, so the absolute rule fails for both radii; the radius change does not hurt
  (+0.004) — the laser term's problem is elsewhere (see misses).
- **Adoption (amendment rule): nothing adopted.**
- O, v1 → v1.1: recall 0.84 → 0.93 (FN 133 → 62; NOMOVE-bullet FN 54 → 8), precision 0.918 → 0.910
  (FP 63 → 77; 46 FP now come from NOMOVE bullets predicted by v_fd), MAE of t (both hit) 4.0 → 2.6 frames,
  mean signed error +1.97 → +0.32.
- L misses (v1.1): FN 38, of which **28 are true laser hits that neither radius predicts** (v1: 30); FP 18 (16 bullet).
  Report only, not tested: the static laser-segment extrapolation, not the radius, limits laser TTI.
- Validity: pipeline check (dev 42152, Stage 3) 3,929 = 3,929 alive, 4,129 / 4,129 moves; selection reproduces;
  fidelity 6 / 6 fresh-process holds = fork; single thread at every fork; 4 distinct rollouts (first divergence at
  decisions 1,049–1,112); run status completed, 16 jobs rc 0.
- Decisions **202,552** (rollouts 14,574 + pipecheck 4,129 + regression 2,000 + replays 14,110 + holds 156,482 +
  fidelity 11,257); hard stop 400,000.
