# M52 — decision-time use of TSKILL3 (test-time mean ablation, E23 ×3) + QA-14 Adam-preconditioned aux step

Brief 2026-12-01, task M52 (lane B). Driver `research/rsi/m52_tskill3_ablation.py` (design in its docstring and in the
preregistration event). Tests `research/rsi/test_m52_tskill3_ablation.py`.

- `precheck/` (before preregistration): the ablation hook with the identity substitution (every TSKILL3 feature replaced
  by itself) on committed E23-48500, dev seed 42152, reproduces the committed eval exactly (trace 10,000/10,000 rows and
  report identical, alive 9,858). `SHA256SUMS.prereg` covers it.
- Engineering smoke before preregistration (not committed; training-seed replay only): part (b) child on E17
  AUX-TEACHER-48500 (episode 47015, 6,806 replayed decisions) and E23-48500 (episode 47013, 9,991), digests matched.

Run: `python research/rsi/m52_tskill3_ablation.py run --library <lib> --resource-path <res> --out-dir
research/rsi/evidence/m52_tskill3_ablation_20261201/run --nproc <n>`, then `recompute --out-dir …/run`.

## Result (run 2026-12-01 ≈ 02:19–02:52 SGT, lane B) — **H52 SUPPORTED** (decision-time use)

Evidence `run/` (`result.json`, `SHA256SUMS`; `recompute` → identical, 0 manifest mismatches). FULL / E22b = committed
8-seed means (42152–42159, 10k cap, mask on). f = (ABL − E22b) / (E23 − E22b).

| candidate | E22b_8 | E23_8 (FULL) | ABL_ALL | ABL_TTI | ABL_WALL | ABL_ITEM |
|---|---|---|---|---|---|---|
| 48500 | 6,793.75 | 9,937.875 | 6,400.9 (f −0.12) | 5,712.5 (−0.34) | 9,973.4 (1.01) | 9,877.5 (0.98) |
| 48600 | 6,139.5 | 9,937.875 | 6,446.8 (f 0.08) | 7,442.9 (0.34) | 9,869.2 (0.98) | 9,911.2 (0.99) |
| 48700 | 6,168.5 | 9,930.375 | 6,070.5 (f −0.03) | 5,125.9 (−0.28) | 9,876.5 (0.99) | 9,305.8 (0.83) |

- f_ALL ≤ 0.5 on 3/3 → **SUPPORTED**: replacing the 66 TSKILL3 features by their means removes the whole E23 gain
  (survival falls back to E22b's level). Report only: the **time-to-impact block alone** does the same (f_TTI −0.34 /
  0.34 / −0.28; deaths 24/24/24 per 8 episodes), while wall (f ≈ 1.0) and item (0.83–0.99) ablations barely matter.
  Bombs 0 in all 96 episodes; 0 clears (10k cap); mask intervention ≤ 0.004.
- Means pass (FULL policy, 47960–47963): 39,082–39,337 vulnerable decisions per candidate; FULL alive 9,858–10,000.
- **Part (b), Adam-preconditioned aux step (QA-14)**, ‖lr·ĝ_aux/(√v̂+eps)‖ on 1,024 replayed buffer states:
  E17 AUX-TEACHER 0.078 / 0.103 / 0.061; E19 AUX-ONLY 0.077 / 0.073 / 0.091; E20 0.066 / 0.072 / 0.070;
  E22b 0.073 / 0.153 / 0.089; E23 0.091 / 0.079 / 0.084. Ratios AUX-ONLY / AUX-TEACHER 0.99 / 0.71 / 1.49,
  E20 / AUX-TEACHER 0.85 / 0.69 / 1.14 — no consistent increase; with one batch per candidate (different episodes) the
  ratio varies more between parents than the ×1.15 QA-14 predicts, so this measurement does not resolve the confound.
- Decisions **1,001,640** (means 120,000 + evals 781,415 + part-b replay 100,225; hard stop 1.2M) + 26,797
  engineering before preregistration (precheck 10,000 + part-b smoke 16,797).
