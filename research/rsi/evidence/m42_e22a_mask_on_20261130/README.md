# M42 — E22a evaluated with the wall mask on (brief 2026-11-30-e)

Preregistration **T-20261128-144** (commit 8937f91); result event T-20261128-145. Driver `research/rsi/m42_e22a_mask_on.py`
(tests `research/rsi/test_m42_e22a_mask_on.py`). No training; committed checkpoints only; the committed M38 verdict
(H38 INDETERMINATE, T-141) is unchanged.

**Verdict: H42 INDETERMINATE** (preregistered rule). Ratio mask-on / committed unmasked 16-seed mean:
48500 0.988, 48600 **0.926**, 48700 0.968 → ≥ 0.95 on 2/3 only (SUPPORTED needs 3/3); < 0.90 on 0/3 (FALSIFIED needs ≥ 2/3).
The guardrail part holds: **0 fatal outward-wall commands in all 48 episodes** (unmasked: 1 / 3 / 1), **Bombs 0**.

| candidate | mask-on mean | unmasked (T-141) | ratio | seeds better / worse | mask-intervention | vs E22b (report only) |
|---|---|---|---|---|---|---|
| e22a_48500 | 6432.4 | 6508.2 | 0.988 | 3 / 6 | 0.0020 | −0.9% |
| e22a_48600 | 6749.8 | 7289.1 | 0.926 | 7 / 9 | 0.0039 | +4.5% |
| e22a_48700 | 6278.0 | 6482.6 | 0.968 | 6 / 7 | 0.0038 | −2.0% |

Arm mean 6486.7 (unmasked 6760.0; E22b 6451.6). Deaths 48 / 48 / 48, 0 clears, 0 truncations. Beyond the E2 teacher
(T-66, 10k cap) 5 / 6 / 7 of 16 seeds; beyond the v3-m3 teacher (M37 per seed, 20k cap) 0 / 0 / 0.

The mask changes the argmax on only 0.2–0.4 % of decisions, but every change alters the trajectory afterwards
(F2-type divergence), so per-seed outcomes move both ways; the survival loss on 48600 is a trajectory effect, not a
large mask dependence.

Gate v2 (report only, movement_mask=True): FAIL 3/3 with both shadows, on unjustified stay —
E2 shadow 0.058 / 0.068 / 0.055 (48600 also stay excess 0.247); **v3-m3 shadow 0.033 / 0.040 / 0.032** (no stay-excess
failure; v3-m3 shadow stay 0.58 / 0.56 / 0.60 vs student 0.71 / 0.73 / 0.70). Jitter 0.02–0.03 passes.

Pipeline check before the preregistration (`checks/`, `SHA256SUMS.prereg`): the same child, observer on, reproduced the
committed E22b v3m3_aux_48600 seed-42152 evaluation (alive 5781, report identical, 5981/5981 trace rows identical).

Decisions: checks 5,981 + run 320,963 = **326,944** (hard stop 0.5M). 48 jobs rc 0, longest ~25 s.
Library sha256 e7d4e2b19df3d75c43e55547b3f4c346052a0ed2c7a6d7e7377b168652a4657e (validate_rebuilt_sim PASS on all checks incl. replay_roundtrip), torch 2.9.1+cu128 CPU.

Files: `checks/`, `e22a_<parent>/eval_<seed>.{report,trace,v3m3}.jsonl.gz` (+ native stderr logs, benign), `jobs.json`,
`result.json`, `SHA256SUMS`. `python3 research/rsi/m42_e22a_mask_on.py recompute research/rsi/evidence/m42_e22a_mask_on_20261130` reproduces result.json.
