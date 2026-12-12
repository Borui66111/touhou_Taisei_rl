# M119 — kinematic fork v2 for the S30F shield on Stages 5/6 (lane A, LONG, run 1)

Brief: `claude/taisei-rsi-worker-brief-20261212-f.md` (lane A section; supervisor Cycle 80). Task ID **M119**.

## Step 0 declaration (committed BEFORE any step-0 metric is computed)

- New opt-in module `research/rsi/tti_fork2.py` (sha256 in `step0/declaration.json`): replaces only the enemy-projectile
  position model of the shield's TTI fork with finite differences of the projectile's own observed positions
  (FD1: velocity from the last two observed frames; FD2: + second difference held constant); lasers, geometry, player
  paths, horizon and encoding = v1. Observation-only (no environment object; AST test), history in frame order.
  `test_tti_fork2.py`: v1 identity with `obs_tskill3.tskill3_block` (30 random snapshots incl. a laser), FD1 / FD2
  exactness on linear / quadratic motion, fallback, margin, decoding, the no-oracle contract.
- Selection script `research/rsi/m119_step0_select.py` (sha256 in the declaration); family, samples, metrics, selection
  rule, gate and fidelity checks are in its docstring and `step0/declaration.json`:
  - DEATHS = M118's declared S5 + S6 sample, life losses of M118 primary class B or C: **104** (from M118's committed
    diag files);
  - GUARD = M100 final s3e 125000–125003 + M98 final s1h 135000–135003 (M75-107 BOMB, 3 lineages; 24 episodes);
  - exact re-simulation cost 1,017,694 decisions (≤ 1.2M).
- Plumbing smoke (before the declaration, OUTSIDE the sample, never counted): `smoke/` — M115 CP1 S5E LATE 48600 /
  141002 (deaths 1433, 3670; 3,669 decisions) and M98 S1H 48500 / 135004 (guard path; 12,050 decisions); both fidelity
  checks pass (v1 of `tti_fork2` == obs block == logged shield rows). One fix before the declaration: the history
  refused a decision whose logical frame did not advance (end of a stage); such a decision now replaces that frame's
  entry (`tti_fork2.ProjectileHistory.push`; test updated). 15,719 decisions.
