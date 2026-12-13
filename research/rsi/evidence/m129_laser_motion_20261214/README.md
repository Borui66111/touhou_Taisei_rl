# M129 — laser-motion hazards in the combined fork (lane B; LONG, run 1 of ≤ 2)

Brief `claude/taisei-rsi-worker-brief-20261214-b.md` lane B §2 (supervisor Cycle 91), triggered by M128's reading R1
"moving lasers" (T-20261128-425: 35/67 S5E life losses of the M121 ARM are U / E-sel deaths to a moving
collision-active laser).

## Step 0 declaration (committed before any step-0 metric is computed)

- New opt-in module `research/rsi/tti_fork_lasermo.py` (pure, observation-only; exported fields only; AST no-oracle
  test; comb / fork2 / tele unchanged): `LaserHistory` (collision-active lasers by spawn_id, DEPTH 3, tti_fork2's frame
  discipline); each laser also active at f − 1 is extrapolated by index over the common point prefix (≥ 2 points):
  FD1 v = p0 − p1, FD2 adds a = p0 − 2 p1 + p2 (tti_fork2's p(t) = p0 + v t + a t (t + 1) / 2); only moving lasers
  get a hazard (capsules between consecutive extrapolated points, radius = visual half-width + margin, sampled per
  frame); combined with the comb fork by `tti_fork_comb.combine` (identity with comb when nothing moves — tested).
- Members: `lm_fd1_m0`, `lm_fd1_m1`, `lm_fd2_m0`, `lm_fd2_m1` (FD1 / FD2 × margin {0, +1 px}); v1 and comb reported.
- `research/rsi/m129_step0.py` (adapted from lane A's m127_step0.py, which is unchanged): gated deaths = M128's 35 R1
  life losses (U / E-sel, `laser_moving`); report = the other 32 M128 life losses; guard set = M121's step-0 guard set
  (24 episodes). Coverage at k − 5 (hit within 30 for the played action); new-alarm rate vs v1 on alive guard
  decisions. **Select the highest-coverage member with new-alarm ≤ 3.0 %** (ties: lower rate, then member order);
  **gate: coverage ≥ 0.30**, else M129 FALSIFIED at step 0 (final).
- Declared cost 646,414 re-simulation decisions (deaths 327,438 + guard 318,976) ≤ 1.2M.
- Design note, disclosed before any metric: an equal-point-count matching rule was replaced by the common-prefix rule
  after reading M128's committed records (18 of the 35 R1 killer lasers change point count within 10 frames).
- Plumbing smoke outside every sample (`smoke/`): M121 CP1 ARM S6E 48500 / 146100, first life loss (k 18,565, laser):
  fidelity checks clean (1,866 checks), 18,564 decisions (+ an earlier run of the same smoke before the prefix rule,
  18,564 decisions).
