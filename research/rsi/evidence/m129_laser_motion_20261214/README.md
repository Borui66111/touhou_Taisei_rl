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

## Step 0 result — **H129 FALSIFIED at step 0 (final)**: no member has a new-alarm rate ≤ 3.0 %

Local run 2 cores, library 56e5688f… (build_rebuilt_sim.sh + shared SDL3; validate_rebuilt_sim PASS), torch 2.9.1
CPU. 48/48 episodes, **0 skipped**; the logged shield rows are reproduced by v1 on the 24 guard logs and by comb on the
24 M121 ARM S5E logs at every checked decision. **646,390 decisions** (declared 646,414). The comb fork reproduces M121's
step-0 new-alarm rate (2.1126 %) and M128's U classification (comb blind within 59 at k − 5 on every gated U death).

| member | new-alarm vs v1 (315,921 alive guard decisions) | S1H / S3E | vs comb | coverage k − 5 (35 R1 deaths) | only member, not comb |
|---|---|---|---|---|---|
| v1 | 0 | 0 / 0 | — | 0.114 | — |
| comb | 2.113 % | 1.86 / 2.33 % | — | 0.143 | — |
| lm_fd1_m0 | **3.009 %** ✘ | 1.86 / 3.99 % | +0.90 % | 0.800 | 0.657 |
| lm_fd1_m1 | 3.132 % ✘ | 1.86 / 4.22 % | +1.02 % | 0.857 | 0.714 |
| lm_fd2_m0 | 6.932 % ✘ | 1.86 / 11.24 % | +4.82 % | 0.943 | 0.800 |
| lm_fd2_m1 | 7.169 % ✘ | 1.86 / 11.68 % | +5.06 % | 0.943 | 0.800 |

→ **no eligible member → M129 FALSIFIED at step 0** (declared rule @ d39d0ac0; the threshold is not changed after the
result). No checks, no preregistration, no CP1 / CP2; the committed driver `m129_laser_motion.py` (b081c030) ran no
episode.

Report only:
- The laser-motion hazards see the S5 moving-laser killers: lm_fd1_m0 predicts 28 of the 35 R1 deaths 5 decisions
  ahead (comb 5); within 59 frames 0.886. By lineage 0.71 / 0.89 / 0.83. On all 49 U deaths 0.47 (fd2 0.57).
- The alarm cost is all on Stage 3 Easy (S1H unchanged at 1.86 %): S3E's lasers move too, and FD1 adds +1.66 points
  there; FD2 extrapolates sliding / regenerating point windows badly (+8.9 points on S3E).
- lm_fd1_m0 misses the line by 0.009 points (≈ 28 decisions of 315,921).
- Guard set: 995,363 collision-active laser observations, 65 % matched at f − 1 (common prefix ≥ 2 points), 56 %
  moving.
- Decisions M129: step 0 646,390 + plumbing smoke 37,128 (2 × 18,564; the second after the common-prefix change) =
  **683,518** ≤ 6.5M.
