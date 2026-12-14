# M79 (G6 LONG, lane B) — TSKILL3 schema v1.3: laser motion by physical correspondence

Brief: `claude/taisei-rsi-worker-brief-20261209-c.md` task M79 (rank 3). Driver `research/rsi/m79_laser_tti_v13.py`
(development tools + a thin rebinding of M77's committed driver `m77_laser_tti.py` for CP1); core module
`my_test/native_rl/obs_tskill3.py` gains opt-in `SCHEMA_V13` (→ auditor DEEP); tests `test_m79_laser_tti_v13.py`.

## Development (M77's committed CP1 states 112000–112019 only)

`dev/dumps/` — M77's committed rollouts re-simulated (every `digest_after` checked; no new seed, no fork, no new
label; 92,270 replayed decisions, `dev/dump_budget.json`), storing the laser / bullet geometry of each of the 400
selected states and of the two previous decisions, plus a report-only **future-laser oracle**: the rollout's actual
laser geometry at frames k+1..k+60 tested against the 18 held-action paths. `dev/dev_eval.json` recomputes M77's
committed v1.1 / v1.2 first-hit frames exactly (400 / 400) and scores the candidates against M77's committed hold-60
ground truth (7,200 pairs, 2,795 true hits):

| model | misses | false alarms | misses + FA |
|---|---|---|---|
| v1.1 (static) | 744 | 614 | 1,358 |
| v1.2 (index FD, M77) | 254 | 2,066 | 2,320 |
| explored: same-`time` match / nearest-point / same-`time` + consistency | 368 / 346 / 372 | 1,694 / 1,006 / 1,694 | 2,062 / 1,352 / 2,066 |
| explored: sliding window + quadratic extension | 600 | 714 | 1,314 |
| **final candidate phys_fd** | 719 | 663 | 1,382 |
| **final candidate snake (= v1.3)** | **614** | **526** | **1,140** |
| **final candidate snake_move** | 604 | 562 | 1,166 |
| oracle: v1.1 bullets + the actual future laser geometry | 356 | 287 | 643 |

**Physical finding:** the exported point `.time` is relative to the laser's age; a point of relative time τ now sits
where the previous decision's polyline had τ − speed·Δage. Under that correspondence ~95 % of collision-active points
are fixed in space (279,887 of 294,129 matched points = 95.2 % within 0.5 px): lasers are windows of length `timespan` sliding along a fixed path (τ = 0
trails and expires, τ = −timespan leads into new territory); a minority really move. The first three explored
matchers used τ ↔ τ (no age shift) and were mis-specified; they are reported, not candidates.
**Selection rule** (fixed in the preregistration, applied here): among the ≤ 3 final candidates with false alarms ≤
1.0 × v1.1 on the development states, fewest misses + false alarms → **snake** (FA 526 ≤ 614; 1,140).
**Ceiling:** even the actual future laser geometry gives misses 356 = **0.48 × v1.1** on these states, i.e. the CP1
miss threshold (≤ 0.5 × v1.1) sits at the oracle bound; v1.3 is at 0.825 × on development.

## Checks (pre-preregistration) — `checks/`

v1 / v1.1 bit-identical 300/300 on M77's fixture (generated with the pre-M77 module); v1.2 bit-identical 300/300 on
`checks/fixture_v12.json` (generated with the pre-M79 module 202d22d1…); v1.3 synthetic sliding-laser cases pass
(advancing laser first frame 28 analytic, v1.1 none; trailing / behind-the-tail cases frame 1); core
`sliding_laser_hazard` = development `snake` on 400 / 400 states; block 114000–114999 free; M77's pipeline check on
check seed 114500 (rollout 6,863 decisions, 2 labelled states, fresh-process fidelity 36 / 36).
`test_m77_laser_tti.py::test_schema_options` now checks the three older LASER_MOTION entries (v1.3 added).

## Preregistration

Ledger **T-20261128-241** (experiment_plan): CP1 thresholds as briefed (v1.3 misses ≤ 0.5 × v1.1; false alarms
≤ 1.10 × v1.1; hard stop 1.0M), CP2–3 = brief 2026-12-09 §M77 with v1.3, the selection rule and the development
numbers above, and the expectation written before any CP1 data that CP1 will most likely FAIL on misses
(development 0.825 ×, oracle bound 0.48 ×). (The driver's `PREREGISTRATION` constant stays a placeholder so the
preregistered driver sha256 6b163cf8… is unchanged; the ID is this event.)

## CP1 — FAIL (misses condition; false-alarm condition PASS) → stopped per the preregistration

Fresh ground truth exactly as M77 CP1 on **114000–114019** (E28r child 48500, Stage 3 Easy 10k; 400 laser-proximate
states by `default_rng(7900)`; 18 hold-60 fork children per state, alive_drop; 7,200 pairs, 2,742 true hits):

| model | misses | false alarms | mean |first-frame error| on true hits |
|---|---|---|---|
| v1.1 (static) | 771 | 615 | 6.98 |
| **v1.3 (sliding window)** | **643 (0.834 × v1.1; needs ≤ 0.5 ×) — FAIL** | **523 (0.850 × v1.1; ≤ 1.10 ×) — PASS** | 4.92 |
| v1.2 (index FD, report only) | 272 | 2,127 | 8.59 |

As written in the preregistration before any CP1 data, v1.3 reproduces its development behaviour (0.825 ×
misses, 0.857 × false alarms there): it is better than v1.1 on **both** error types and on first-frame accuracy, but
far from halving misses; on the development states even the actual future laser geometry reaches only 0.48 ×.
Brief fallback that applies: *CP1 FAIL with false alarms ≤ 1.10 × but misses > 0.5 × → motion features add little;
retire laser-motion TTI.* No CP2 (student) work.

Decisions: rollouts 147,569 + replays 112,075 + forks 343,819 = **603,463** ≤ 1.0M CP1 hard stop (native run 15:21–
15:41 SGT, 2 cores; `cp1/budget.json` `wall_s` 0.7 is the idempotent re-run below). M79 total incl. development
re-simulation 92,270 and checks 165,519 = **861,252** of 9M.
Post-preregistration fix (reporting only, disclosed in `cp1/cp1.json`): the first `cp1` call wrote every rollout and
label file, then crashed while rewriting `selection.json` (the seed-rebinding lambda has no docstring); fixed and
re-run — M77's driver skips existing rollout / label files, so nothing was re-simulated.
