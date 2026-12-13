# M128 — Stage 5 death anatomy under the combined fork (lane B; diagnosis)

Brief `claude/taisei-rsi-worker-brief-20261214-b.md` lane B §1 (supervisor Cycle 91). No training, no new seed, no dev,
no sealed seed, no counted episode; no SUPPORTED / FALSIFIED claim.

## Declaration (committed before any sample life loss is classified)

- Driver `research/rsi/m128_s5_anatomy.py` = thin wrapper over pinned `m124_comb_anatomy.py` (0950addf…), itself over
  pinned `m122_s6_anatomy.py` (bf6ebd05…). Both unchanged. Stack = M124's CombNative = the M121 ARM (LATE-107-COMBO
  masked argmax → `shield_action_ext` on `tti_fork_comb.first_hit(…, tele=True)`; Bomb 0), stack identity at every
  replayed decision (fail closed).
- Rebinds: sample, smoke, task / out dir / pins, compute, declare, `m122.__file__` → this wrapper (children).
  In-process wrap of pinned `m118_fork_fidelity.extract` / `find_killer` (file unchanged): the snapshot and killer
  dicts are unchanged except that a laser killer gets the added key `laser_sub` from a side record of the exported
  laser arrays (spawn_id, points, collision_active) keyed by logical frame.
- **Sample:** M121 CP1 ARM S5E val 146000–146007 × lineages 48500 / 48600 / 48700 (24 episodes, **67 life losses**,
  T on all). Report sample: none.
- **Smoke:** M121 CP1 ARM S6E 146100 × 48500 / 48700 (spent M124 sample, outside this sample; first life loss). Not
  M126 ARM1 S5E 162000: M124's CombNative fails closed on any candidate other than `m121_comb_of_<p>` (disclosed).
- **Laser killer sub-class** (matched by exported spawn_id; F_k = killer snapshot frame): `laser_telegraph` (exists,
  not collision-active at F_k − 5; first) → `laser_other` (not collision-active at F_k) → `laser_moving` (some exported
  point moved ≥ 2.0 px over the collision-active frames of [F_k − 10, F_k], common point prefix) → `laser_static`;
  `laser_unresolved` if a frame is missing.
- **Readings** (first that holds; n = classified life losses): R1 "moving lasers" (U or E-sel with a `laser_moving`
  killer ≥ 25 %) → M129; R2 "linear grazes" (U with a `projectile/linear` killer ≥ 30 %) → no new lane-B task;
  R3 "trapped" (T ≥ 20 %) → stop; R4 "mixed" → stop.
- Declared worst case **739,637** decisions ≤ 1.5M (hard stop 2.0M).
- `declaration.json`, `SHA256SUMS.declaration`.

## Plumbing smoke — PASS (`smoke/`)

M121 CP1 ARM S6E 146100 × 48500 / 48700 (first life loss each): stack identity at every replayed decision (18,566 +
923), classes equal M124's committed records (U laser at k 18,565; B enemy at k 922), laser sub-class computed
(static, spawn_id match); fork-vs-fresh 4/4 equal (74,680 decisions).

## Result — reading **R1 "moving lasers"** → M129

Run 06:15–07:23 SGT, local 2 cores, single-threaded children (oracle_nothreads shim), library 56e5688f…
(build_rebuilt_sim.sh + shared SDL3; validate_rebuilt_sim PASS), torch 2.9.1 CPU. **24/24 episodes rc 0, 0 skipped**;
stack identity at all 327,486 replayed decisions. `recompute` → result_reproduced true.

- **Classes (67 life losses): B 4, N 0, T 2, U 49 (73.1 %), E-sel 11, E-pass 1.**
- **R1: (U + E-sel) with a `laser_moving` killer = 35/67 = 52.2 %** (Wilson [0.405, 0.638]) ≥ 25 % → **R1 holds (first)**.
  R2 (U linear) 12/67 = 17.9 % ✘; R3 (T) 2/67 = 3.0 % ✘.
- **Killers:** lasers 42 (moving 37, telegraph 4, static 1), linear projectiles 15, nonlinear 6, enemy 4.
  Moving lasers move far: max point displacement over 10 frames 26–105 px for 34 of 37 (sweeping / rotating
  lasers), 2.8–5.3 px for 3.
- U by killer: lasers 33 (moving 28, telegraph 4, static 1), linear 12, nonlinear 4. E-sel: moving lasers 7.
- Report: M124 class reading "perception still blind" (U ≥ 30 %). The comb fork predicts the death at k − 5 for 1/67;
  the shield overrode in k−5..k for 42/67. No NOCLEAR killer. Boss phase 6: 16 life losses (U 14); outside a boss
  30 (U 14, E-sel 10). Stock at k − 15: 0 → 29, 1 → 14, 2 → 9, 3 → 15. T 2 (stock 0).
- Per lineage (n / U): 48500 21 / 14, 48600 22 / 14, 48700 24 / 21.
- **Decisions: 648,752** = compute's 624,103 (replay 327,486 + T continuation frames 221,937 + smoke fidelity 74,680)
  + smoke diag 24,649 (19,489 replay + 5,160 fork frames; M122's compute counts it as 0 because the re-invoked smoke
  found the diag outputs present and its job ledger is empty — disclosed). The first smoke invocation was cut by a
  tool timeout during its fork-vs-fresh replays (not logged): upper bound + 74,680 → **≤ 723,432** ≤ 1.5M.
