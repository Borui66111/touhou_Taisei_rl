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
