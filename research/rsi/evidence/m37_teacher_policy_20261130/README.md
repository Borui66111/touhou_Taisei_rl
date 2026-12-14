# M37 — v3-m3 teacher policy vs E2: held-out Stage 1 replication + Stage 3 Easy

Brief 2026-11-30-d, task M37 (lane A). Preregistration **T-20261128-137** (commit 1d89f8d); result event cites M37.
Driver: `research/rsi/m37_teacher_policy.py` (tests `test_m37_teacher_policy.py`). Measurement only, no training.

## Setup
- Teacher policies, deterministic, wall mask OFF, skills NONE, Reimu A, Easy, 1-frame actions, one process per episode
  (2 in parallel), via `native_rl.torch_ppo.evaluate` (planner path, `trace_scores=True`).
- `e2` = `risk_aware_teacher.risk_aware_action` (committed E2). `m3` = first argmax of
  `risk_aware_scores_geom(obs, raw_bullets, margin=3)` (M36), raw bullets from `m36_teacher_geom.raw_enemy_bullets`
  (fail-closed alignment). `m0` = margin 0 (report only).
- Part a: Stage 1, dev 42152–42167, `max_frames = 20,000`. **Primary seeds 42160–42167** (held out from M36).
- Part b: Stage 3 Easy, 42152–42159, M7 step-3 protocol (10k cap, `m7.classify_fatal` unchanged).
- Pipeline checks (before prereg, `pipecheck/`): E2 Stage 1 42152 at 10k → 3,184 alive / 3,384 decisions;
  Stage 3 42152 → 3,929 / 4,129; actions + post states identical to the committed M10 / M7 traces.

## Result
**H37a SUPPORTED** (primary 42160–42167, 20k cap):

| arm | mean alive | per-seed alive | deaths | clears | Bombs |
|---|---|---|---|---|---|
| e2 | 7,947.25 | 6219 / 9486 / 4446 / 6161 / 9518 / 9133 / 8277 / 10338 | 24 (3 each) | 0 | 0 |
| **m3** | **12,564.38 (×1.581)** | 12575 / 12800 / 12121 / 12236 / 12058 / 13103 / 12192 / 13430 | **3** (0,0,0,0,0,1,0,2) | **8/8** | 0 |
| m0 (report) | 12,505.5 | | 4 | 8/8 | 0 |

m3 deaths ≤ e2 on 8/8 seeds. The 20k cap never bound: every m3/m0 episode **cleared Stage 1** (~12k frames).
M36 seeds 42152–42159 (separate): e2 7,264.6 (24 deaths), m3 12,327.6 (5 deaths, 7/8 clears), m0 12,390.4 (3 deaths, 8/8).
All 16 seeds: e2 7,605.9 / 48 deaths; m3 12,446.0 / 8; m0 12,447.9 / 7.

**H37b FALSIFIED** (Stage 3 Easy, 42152–42159): e2 3,802.25 (reproduces M7's committed per-seed values exactly),
m3 **2,540.5 = 0.668 × e2**. Laser-proximate share 0.0 for both (e2 24 bullet-only; m3 23 bullet-only + 1 neither).
m3's first hit is at decision **635 on all 8 seeds** (first death 647), before the first laser (~logical frame 1179);
E2's first hit 1357–2657. So v3-m3 fails Stage 3's seed-independent opening wave, as M35's anchored students did.

Report only: gate v2 (E2-shadow rules) PASS for e2 by construction; m3/m0 FAIL on "unjustified stay" 0.029–0.036
(Stage 1) and 0.091 (Stage 3) — this measures disagreement with E2 (M33: no precision), not oracle-fatal stays.
Stay share Stage 1 e2 0.69–0.72, m3 0.72–0.73; Stage 3 e2 0.78, m3 0.81. Fatal outward-wall 0 everywhere.

## Budget
585,705 decisions (pipeline 7,513 + eval 578,192; hard stop 1.0M; no skip, no failure); + 600 engineering smoke
(seed 47900, not committed). 64 jobs, rc 0, longest 40.4 s. Library sha256 4d8749cc…, torch 2.9.1+cu128 CPU.

## Files
`pipecheck/` (+ `SHA256SUMS.prereg`), `eval/<part>_<variant>/<seed>.{trace,report,lasercount}.jsonl.gz` + `.tsr`,
`eval/jobs.json`, `result.json`, `SHA256SUMS`. Reproduce: `python3 research/rsi/m37_teacher_policy.py recompute <dir>`.
