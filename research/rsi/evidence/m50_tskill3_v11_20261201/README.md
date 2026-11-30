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
