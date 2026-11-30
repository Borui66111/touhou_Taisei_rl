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
