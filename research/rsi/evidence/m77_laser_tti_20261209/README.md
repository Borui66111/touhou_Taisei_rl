# M77 (G6 LONG, lane B) — Stage 3 laser-motion TTI (TSKILL3 schema v1.2)

Brief: `claude/taisei-rsi-worker-brief-20261209.md` task M77 (rank 3, lane B queued; taken in the lane-B session after
M76 stopped at CP1, G7 2a). Driver `research/rsi/m77_laser_tti.py`; tests `research/rsi/test_m77_laser_tti.py`;
schema change in the core module `my_test/native_rl/obs_tskill3.py` (→ auditor DEEP before any M77 result counts).

## Preregistration (M77 preregistration; ledger experiment_plan citing M77)

**Hypothesis H77 (brief verbatim):** Stage 3 deaths are laser-limited and the radius fix failed because the TTI
features assume lasers are static over the 60-frame horizon (M54: "motion, not radius"). Extrapolating each
collision-active laser segment's endpoints with their finite-difference velocity makes TTI agree with the simulator's
ground truth, and a student given those values survives Stage 3 longer.

**Schema v1.2 (`obs_tskill3.SCHEMA_V12`, opt-in):** v1.1 (NOMOVE finite-difference bullet velocity, laser collision
radius max(hw − 4, 2)) plus laser motion: each collision-active segment (laser spawn_id, segment index k = points k →
k + 1) of the current snapshot is matched to the same (spawn_id, k) among **all** lasers of the previous decision's
snapshot (collision-active or not); a matched segment's endpoints move by a + (a − a_prev)·t, b + (b − b_prev)·t for
t = 1..60 (one decision = one frame); an unmatched segment, or no previous snapshot (first decision of an episode),
stays static. `tskill3_block(..., schema=SCHEMA_V12, prev_snapshot=...)`; same 66 / 612 features; only the 18 TTI
values can differ; bullets unchanged. v1 / v1.1 take the same code path as before (a moving segment is a 9-tuple and
only v1.2 produces it).

**Tests before this preregistration (`checks/checks.json`, all PASS):**
- **v1 / v1.1 bit-identical** on a committed regression fixture (`checks/fixture_v1_v11.json`: 300 random snapshots,
  `random.Random(7701)`, outputs generated with the **pre-change** module sha256 `7fc28350…` before it was edited):
  v1 300/300, v1.1 300/300, v1.1 with a previous snapshot passed 300/300; the existing M34 / M50 / M52 / E22c
  TSKILL3 tests (47) pass unchanged.
- **translating laser:** horizontal laser y 200 moving down 3 px/frame, radius 5, player (200, 300) staying → v1.2
  first frame **32** = ⌈(100 − 5)/3⌉ (v1.1: none); moving up into it → ⌈95/8.625⌉ = 12.
- **rotating laser:** a 4-point polyline on a ray from the pivot (240, 300) rotating 0.03 rad/frame, player at polar
  (80, θ0 + 0.3) → v1.2 first frame **9** = the closed-form first frame of the finite-difference model (quadratic
  root, computed independently in the test); the true rotation's analytic frame is 8 (FD extrapolation is a
  first-order approximation of rotation; within 1 frame at this angle, larger errors at larger angles — reported, not
  a test condition); v1.1: none.
- seeds: block 112000–112999 (lane B) collision-free (evidence seed-keyed integers except this task's dir, ledger seed
  keys, used / forbidden ranges incl. lane A 104000–109999 and M76's 110000–110999).
- **disclosed pre-prereg pipeline check** on check seed 112500 (not a CP1 seed, used by no criterion): E28r child 48500
  rollout (7,014 frames, 3 deaths, 316 eligible states); 2 states labelled (first and middle eligible); 18-action fork
  ground truth = a fresh plain-process replay (reset + replay with `digest_after` checked + the same hold continuation)
  on **36/36** (state, action) pairs. Checks decisions **162,654**.

**CP1 design (fixed here):**
- **States:** E28r child 48500 (M63 `e28r_s3ppo_of_48500/model.pt`, sha256 checked) plays Stage 3 Easy 10k on
  **112000–112019** through M54's evaluation path (TSKILL3 v1 switch, deterministic argmax, wall mask on, skill NONE;
  difficulty / stage checked at reset). **Eligible** decision states: alive, not invulnerable, not the episode's first
  decision, and a collision-active laser segment (centreline) within **100 px** of the player (pre-step snapshot).
  **400** states drawn without replacement with `numpy.random.default_rng(7700).choice` over the eligible list in
  (seed, decision) order.
- **Ground truth:** label processes run single-threaded (shim), replay each rollout (digest_after checked on every
  decision, fail closed) and at every selected state fork one child per action (`oracle_lookahead.fork_lookahead`
  unchanged, hit rule `alive_drop`; child policy = hold the action for 60 frames, bound via
  `oracle_lookahead.continuation`, native env stepped directly; stops at the first hit; an episode end without a hit
  = no hit). True hit within 60 = the child recorded a hit frame.
- **Predictions:** v1.1 and v1.2 first-hit frames (0 = none) from the same snapshot (v1.2 with the previous decision's
  snapshot), checked equal to `tskill3_block`'s encoded TTI values. Predicted hit = first-hit frame > 0.
- Over the 400 × 18 = 7,200 (state, action) pairs: **miss** = true hit, predicted none; **false alarm** = predicted
  hit, no true hit.

**Checkpoints (thresholds brief verbatim):**

| CP | Content | Pass threshold | Budget |
|---|---|---|---|
| 1 | Ground truth as above | v1.2 misses ≤ **0.5 ×** v1.1 misses **and** v1.2 false alarms ≤ **1.10 ×** v1.1's | hard stop **1.0M** |
| 2 | ARM = M68 CONTROL path verbatim (E28r children, indices 0–5, M68's rollout and torch seeds) with obs schema v1.2 for the student everywhere it computes obs, incl. the aux-buffer rebuild (teachers unchanged); CONTROL = M68's committed CONTROL p5 children; validate on 96200–96203 / 96300–96303 with M68's val code | M67 CP2 verbatim: ARM val score ≥ **10,879.0** (1.03 × 10,562.17) **or** ARM Normal val clears ≥ **11** (of 12); **and** each ARM lineage S3 val ≥ 0.80 × its parent (7,647 / 7,497.25 / 6,237) | ≤ 2.5M |
| 3 | Dev eval: ARM + CONTROL, Stage 3 Easy 16 dev 10k, Stage 1 Normal 16 dev 20k, Stage 1 Easy 16 dev 20k | final criteria | ≤ 4.8M |

**Final criteria (M68's verbatim + Easy guard):** Stage 3: ARM S16 ≥ 1.10 × CONTROL and ≥ 7,430.477 and ARM >
CONTROL on ≥ 2/3 → SUPPORTED; ≤ 1.02 × CONTROL or < 6,754.979 → FALSIFIED. Normal: ΣC_N ≥ CONTROL + 5 and ≥ 34 and
ΣD_N ≤ 79.9 → SUPPORTED; ≤ CONTROL or ≤ 29 → FALSIFIED. Easy guard ΣC ≥ 46/48 required for SUPPORTED. Else /
incomplete → INDETERMINATE.

- **G7 2a:** continue to CP2 only on an unambiguous CP1 pass (both ratio conditions clear by > 2 % relative); CP2
  needs the v1.2 previous-snapshot plumbing in the student's feature switch (e23's TSKILL3 observation switch), which
  is not built yet — CP2 starts only after that code and its tests are committed (no change to CP2's criteria).
- **Report only:** zero-shot E28r children with v1.2 on 96200–96203 (no training); error of the predicted first-hit
  frame on true hits (v1.1 vs v1.2); laser-proximate deaths per episode; share of states with moving segments.
- **Fallback (brief):** CP1 FAIL → finite-difference motion doesn't capture laser kinematics (rotation / curvature);
  next = second-order or angular extrapolation (not briefed). CP2 FAIL with CP1 PASS → the λ_aux 1 anchor to the
  static-laser v3.1 teacher likely overrides the feature (report label agreement on laser-proximate states).

**Budget:** M77 ≤ 9M decisions, ≤ 3 worker runs, by 2026-12-13 12:00 SGT. Seeds: states 112000–112019 (+ check seed
112500); nothing else new.

## CP1 result — FAIL (false-alarm condition); misses condition PASS → M77 stopped per the preregistration

Preregistration **T-20261128-235** (commit 6ada98b2). CP1 run 13:16–13:33 SGT (16.5 min, 2 cores; 20 rollouts + 20
label processes, all rc 0; every replayed decision's digest matched). `cp1/cp1.json`, `cp1/selection.json`
(7,951 eligible states → 400), report-only `cp1/mechanism.json`.

| 400 states × 18 actions = 7,200 pairs (2,795 true hits) | misses | false alarms | TP | TN | pair accuracy |
|---|---|---|---|---|---|
| v1.1 (static lasers) | 744 | 614 | 2,051 | 3,791 | 81.1 % |
| **v1.2 (FD laser motion)** | **254 (0.341×)** | **2,066 (3.365×)** | 2,541 | 2,339 | 67.8 % |

- v1.2 misses ≤ 0.5 × v1.1 misses → **PASS** (0.341×); v1.2 false alarms ≤ 1.10 × v1.1's → **FAIL** (3.365×).
  CP1 FAIL → no CP2 (the v1.2 student plumbing was not built).

**Mechanism (report only):** v1.2 turns 520 of v1.1's misses into hits (30 the other way) but adds 1,560 false
alarms (108 removed). The extra false alarms appear at every predicted horizon, already at frames 1–10 (117 vs 17;
precision 0.81 vs 0.96) and worst late (frames 51–60 precision 0.32 vs 0.65); mean absolute first-frame error on true
hits rises from 6.2 to 8.0 frames. Stage 3 lasers export ≈ 750 collision segments per state and 99 % of them match a
previous (spawn_id, index): a first-order extrapolation of every sampled point over 60 frames sweeps large areas. The
early-frame false alarms suggest that index correspondence between consecutive samplings is not always the same
physical point (points resampled / lasers growing) in addition to the curvature of rotating lasers — inferred, not
tested. Rollouts: E28r child 48500 lost 59 lives over the 20 episodes (mean alive 6,661 of 10,000 frames).

**Decisions:** checks 162,654 + CP1 **566,938** (rollouts 137,167 + label replays 91,434 + fork lookahead 338,337)
= **M77 729,592** of 9M; worker runs 1 of ≤ 3. No infrastructure failures.

**Fallback (brief, preregistered):** CP1 FAIL → finite-difference motion does not capture laser kinematics; next =
second-order or angular extrapolation (not briefed). From the mechanism above, a re-plan may also want physical point
correspondence (laser time parameter instead of the point index) or a shorter extrapolation horizon — untested.
