# M34: TSKILL3 observation schema v1 + function-preserving warm start (brief 2026-11-30-c)

- **Plan:** T-20261128-131 (commit 0f02f0f).
- **Result:** T-20261128-132.
- **Code:**
  - `my_test/native_rl/obs_tskill3.py`: the schema and `expand_input`. It is opt-in; `env.py` and `torch_ppo.py` are unchanged.
  - `research/rsi/m34_tskill3_validate.py`: the native validation driver.
  - `research/rsi/test_m34_tskill3.py`: tests, run in the CI torch step.

No training was done.

## Schema `tskill3_v1` (612 features)

| index | n | field |
|---|---|---|
| 0–545 | 546 | TSKILL2 `torch_ppo.skill_features(obs)`, unchanged (bit-identical: the prefix was asserted equal at every decision) |
| 546–549 | 4 | Wall distances to the playable bounds x 16..464, y 16..544: (x−16)/448, (464−x)/448, (y−16)/528, (544−y)/528 |
| 550–551 | 2 | Player velocity in px/frame, divided by 5.625 |
| 552–569 | 18 | Time-to-impact (TTI) per movement action 0..17, encoded 1 − t/60; 0 = no impact within 60 frames |
| 570–609 | 40 | Nearest 8 items: dx/480, dy/560, then one-hot power / point / other |
| 610–611 | 2 | Enemy bullets within 64 px and within 128 px (centre distance), each min(n, 64)/64 |

**TTI details**
- The player path holds the action for t = 1..60. Speed is 5.625 unfocused or 2.5 focused, diagonals are normalised, and the position is clamped to the bounds.
- A bullet hits when the player point is inside its true collision ellipse:
  - semi-axes 0.5 × collision_size;
  - rotated by angle + π/2, as in `projectile.c` `calc_projectile_collision` and `geometry.c` `point_in_ellipse`;
  - all enemy bullets count (no 64 cap), and each is extrapolated linearly.
- Collision-active laser segments count when the distance is within the larger endpoint half-width. Lasers are static over the horizon.

**Item categories** (Taisei `item.h`): power = {POWER_MINI, POWER}; point = {PIV, POINTS}; other = everything else.

**Deviations from the brief's wording**
1. **Item velocity is not used.** The exported item `velocity` is Taisei's launch vector `it->v`, not a per-frame velocity (see the item check below). TSKILL3 therefore uses item positions and types only.
2. **TTI is point-in-ellipse at integer frames, not a swept segment.** The game tests the swept segment between frames.
3. **Lasers are untested natively,** because stage 1 has none (M5).
4. **Enemy bodies are not modelled.**

## `expand_input(model, n_new)`

Replaces `model.base[0]` with a module that computes `old(x[:, :546]) + x[:, 546:] @ W_new.T`, where `W_new` is zero-initialised and trainable. That adds 8,448 parameters.

On the 1,000 committed TSKILL3 states (`expand_states.npz`), with the E17 AUX-TEACHER-48700 model:

- max |Δ| = 0 for move logits, skill logits and value;
- `torch.equal` holds on all three outputs.

`W_new` receives gradients (unit test).

Saving and loading through `torch_ppo.load_policy` is left to the TSKILL3 experiment.

## Native validation

- **Policy:** E17 AUX-TEACHER-48700, deterministic masked argmax.
- **Seeds:** training seeds 47800–47809, each episode capped at 4,000 frames.
- **States:** 100 pre-hit + 100 other vulnerable states.
- **Truth:** each of the 18 actions held for 60 frames by fork of a single-threaded replay (alive_drop rule).
- **Pairs:** 3,600.

| predictor | agreement | precision | recall | TP / FP / FN / TN | MAE t (both hit) | signed err | exact t |
|---|---|---|---|---|---|---|---|
| **TSKILL3 (true ellipse)** | **0.985** | 0.958 | 0.936 | 481 / 21 / 33 / 3065 | **0.55** | +0.27 | 0.90 |
| E2 geometry (6 + max axis disc) | 0.818 | 0.439 | 0.986 | 507 / 648 / 7 / 2438 | 8.09 | −8.01 | 0.006 |

- **Pre-hit / other split** (TSKILL3):
  - agreement 0.986 / 0.984;
  - MAE 0.35 / 1.07.
- **The E2 disc predicts impact about 8 frames early** and flags 2.3× as many impacts as really happen.
- **Item check** (1,091,530 consecutive-frame pairs on the 10 rollouts):
  - The brief's check, |pos[t+1] − pos[t] − vel[t]| ≤ 0.5 px, holds on **0** pairs (max error 38 px), because of the export semantics above.
  - Against the source motion law, `pos = pos0 + log(t/5+1)·5·(v + 2i) + 2i·t` (`src/item.c` `move_item`) at move time t = age_frames − 1, the exported positions match on **1,032,623 / 1,032,623** non-attracted pairs, with max error 0.0 px.
  - At offsets 0 and +1 they match on only 0.26 and 0.05 of pairs.
  - Excluded pairs: attracted items (57,613) and wall-bounce resets (1,294).

**Checks**
- **Pipeline check:** run on dev seed 42152, reproduction only. It reproduces the committed E17 evaluation: alive 6276, 6,476/6,476 identical actions, with TSKILL3 computed alongside.
- **Fork vs fresh:** 6/6.
- **Replay:** digests match at every decision.
- **Threads:** 1 at every fork.
- **Recompute:** identical.

**Decisions:** 295,661 in total, within the ≤ 400k stop.

| part | decisions |
|---|---|
| pipecheck | 6,476 |
| rollouts | 38,583 |
| replays | 38,583 |
| holds | 199,831 |
| fidelity | 12,188 |

There were also 15,306 engineering decisions before the plan.

28 jobs, all rc 0. The longest took 20 s, and the run took 3 min.

`python3 research/rsi/m34_tskill3_validate.py recompute --out-dir <this dir>` reproduces `result.json`.
