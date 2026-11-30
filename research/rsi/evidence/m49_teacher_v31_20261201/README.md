# M49 — teacher v3.1 (finite-difference velocity for PFLAG_NOMOVE bullets)

Preregistration: ledger T-20261128-156 (lane A, 2026-11-30). **Launch not before 00:00 SGT 2026-12-01.**

Driver: `research/rsi/m49_teacher_v31.py` (docstring = design, phases, criteria, budget).
Scorer change: `risk_aware_teacher.risk_aware_scores_geom(..., velocity_mode='fd_nomove')` (opt-in; the
default path is bit-identical to v3-m3, see `test_m49_teacher_v31.py`).

## Before preregistration (2026-11-30)

`pipecheck/` — v3-m3 (this driver's `m3` child, modified risk_aware_teacher.py) on Stage 3 Easy dev seed 42152,
max_frames 650: decisions 0..647 identical to M37's committed `eval/s3_m3/42152` trace (648/648 rows; first hit 635,
first death 647). Hit-cause analysis: spawn 11105, 7x7, flags 16640 (PFLAG_NOMOVE), linear-extrapolation residual over
k <= 14 = 42.30 px with the exported velocity vs 0.34 px with v_eff (M45: spawn 11105, 42.3 px). The aux file also holds
v3.1 shadow actions on this m3 trajectory; not analysed before preregistration. Manifest: `SHA256SUMS.prereg`.

Run (after 00:00 SGT 2026-12-01):

    python research/rsi/m49_teacher_v31.py run --library <libtaisei_sim.so> --resource-path <share/taisei> \
        --out-dir research/rsi/evidence/m49_teacher_v31_20261201 --workers <nproc>
    python research/rsi/m49_teacher_v31.py recompute research/rsi/evidence/m49_teacher_v31_20261201

## Run (2026-12-01, lane A) — result: **H49 SUPPORTED**

Launched 01:29 SGT (after the brief's 00:00 gate), 2 workers, finished ≈ 01:43 SGT. 40 episodes, 0 failed, 0 skipped,
longest 55 s. Decisions **338,834** (eval 338,184 + pipecheck 650; hard stop 700,000).
`python research/rsi/m49_teacher_v31.py recompute research/rsi/evidence/m49_teacher_v31_20261201` → `result_reproduced`.

| Block | Arm | Mean alive | Deaths | Clears | First hit (decision) |
|---|---|---|---|---|---|
| P2 Stage 3 dev 42152–42159 (10k) | v3.1 | **7,367.25** (thr ≥ 4,562.7) | 24 | 0 | 2081–4180, > 635 on **8/8** |
| P2 Stage 1 held-out 42160–42167 (20k) | v3.1 | **12,564.375** (thr ≥ 11,936) | 3 | **8/8** | 6315, 6333, 6 no hit |
| P1 Stage 3 train 47900–47907 (10k) | v3-m3 | 2,297.9 | 24 | 0 | 635 on 8/8 (= M45) |
| P1 Stage 3 train 47900–47907 (10k) | v3.1 | 6,769.1 | 24 | 0 | 2286–4245 |
| P1 Stage 1 train 47920–47923 (20k) | v3-m3 / v3.1 | 12,630.0 / 12,630.0 | 1 / 1 | 4/4 / 4/4 | identical |

References (M37, T-138): E2 Stage 3 3,802.25; v3-m3 Stage 3 2,540.5; v3-m3 Stage 1 (42160–42167) 12,564.375.
Bombs 0 everywhere. Stage 3 dev v3.1 = 1.94 × E2 and 2.90 × v3-m3; still a 3-death game over on 8/8 seeds (no clear).

Report only (mechanism):
- **Stage 1 is untouched:** v3.1 and v3-m3 disagree on 0 decisions (shadow scores), and phase-2 v3.1 Stage 1 per-seed
  alive frames equal M37's committed v3-m3 values on 8/8 (as expected from M48: no inconsistent bullet on Stage 1).
- **Stage 3:** the opening-wave death at decision 635 is gone on 16/16 seeds (8 train, 8 dev). New first-hit causes on dev:
  6 moving bullets (mostly 12.6×12.6, exported velocity consistent), 2 PFLAG_NOMOVE bullets (42154, 42155) where v_eff
  extrapolates to 0.15 / 0.09 px over k ≤ 14 (exported 42 px), both with the player pinned at the left wall (x = 16) — a
  geometry/escape problem, not a velocity error. v3.1 vs v3-m3 action disagreement on its own Stage 3 trajectory 2.9–3.1%.
  Distinct prefixes to the first hit 8/8 (v3-m3: 1/8), so the effective sample is larger than M37's.
- Stay rate Stage 3 0.72–0.75 (v3-m3 0.82).

Provenance: `run_provenance.json`. **Note:** `result.json` `library_sha256` (3115901c…) is copied from the prep pipecheck;
the run used a fresh build of the same source, lib **3ebdd5a2…** (validate_rebuilt_sim 6/6 PASS, `validate_rebuilt_sim.log`);
equivalence is also shown by the 8/8 Stage 1 per-seed identity with M37 and the 8/8 first-hit-at-635 of phase-1 v3-m3.
