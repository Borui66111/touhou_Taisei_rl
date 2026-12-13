# M124 — Stage 6 death anatomy under the combined fork (lane B; diagnosis)

Brief: `claude/taisei-rsi-worker-brief-20261213-d.md` (lane B follow-up M124; supervisor dispatch Cycle 86).
No SUPPORTED / FALSIFIED claim; one measurement ledger event (task M124).

## Declaration (committed before any sample life loss is classified)

- Script: `research/rsi/m124_comb_anatomy.py` — a thin wrapper over the pinned, unchanged `m122_s6_anatomy.py`
  (sha256 bf6ebd05…). It rebinds the sample, the smoke episodes, the child's student / active fork
  (M121 ARM = LATE-107-COMBO + S30F with `tti_fork_comb` 6711c4e3…, Bomb channel forced 0), the reading list
  (+ "B ≥ 30 % → Bomb timing", appended last), task id / output dir / pins and `m122.__file__` (so M122's
  orchestration spawns this wrapper's children). Tests: `test_m124_comb_anatomy.py`.
- `declaration.json`: sample = M121 CP1 ARM S6E 146100–146107 × 48500 / 48600 / 48700 (24 spent val episodes,
  **70 life losses**, T on every one); no report sample (no M121 CP2 dev episode is used); smoke = M121 CP1 ARM S5E
  48500 / 146005 and 48700 / 146005 (outside the sample, first life loss only).
- Classes, precedence (B → N → T → U → E-sel → E-pass), T search (M57 best_of_safe over m25 continuation_policy /
  fork_jobs at k − 15; K_HOLD 8, H 120, H_PREFIX 60, alive_drop; continuations {v3-m3, M121 ARM stack with Bomb 0}),
  U (combined fork, played action, j0 = k − 5, TOL 2) and fidelity checks = M122's declaration @ 4957a0d3.
- Reading (first that holds, in order): T ≥ 40 % "S6 needs earlier positioning"; E-sel ≥ 40 % "shield escape
  selection"; U ≥ 30 % "perception still blind"; B ≥ 30 % "Bomb timing"; else "mixed".
- Declared worst case **927,241** decisions ≤ 1.5M (hard stop 2.0M).
- Disclosed: M122's child writes a fixed `'fork': 'fork2'` label into each per-episode output; it is not used by any
  rule. The active fork here is the combined fork (`declaration.json` `active_fork`).
