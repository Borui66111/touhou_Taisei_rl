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
