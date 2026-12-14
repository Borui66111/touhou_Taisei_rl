# M118 — S5/S6 fork-fidelity diagnosis on spent val logs (lane B; no training, no counted episode)

Brief `claude/taisei-rsi-worker-brief-20261212-e.md` rank 2 (supervisor Cycle 79). Script
`research/rsi/m118_fork_fidelity.py` (tests `test_m118_fork_fidelity.py`, CI-registered). **Declaration first:** the script,
its rules and `declaration.json` (sample, thresholds, script sha256) are committed before any sample episode is
re-simulated or classified; `run` refuses to start if the script's sha256 differs from the declaration.

## What is "the fork"

The S30F shield (`tti_shield_ext.py` 4690b012…) and the M98 Bomb rule read `tti_shield.predicted_first_hit` of the
policy's TSKILL3 v1 block (`obs_tskill3.tskill3_block`, schema tskill3_v1): one native snapshot, enemy bullets moved at
their exported velocity, Taisei's rotated-ellipse geometry, static laser segments (visual half-width), the player holding
each movement action for 1..60 frames. It is an analytic extrapolation, not an engine fork; `oracle_lookahead.py`
558d2791… (M13's engine-fork labeller) is not what the shield reads and is not used. The re-simulation recomputes the
fork exactly (checked against the logged shield rows).

## Rules (verbatim from the script docstring; see `declaration.json`)

- **const fork** t_const(j): the fork's first-hit frame for the played action at decision j, held.
  **exact fork** t_exact(j) (new, read only): same snapshot, bullet / laser model and geometry, player path = the actually
  played actions a_j, a_{j+1}, … (per-step displacement, per-step clamp), horizon min(60, d + 2).
- **Killer** at the fatal step k (native state S_k / S_{k+1}): the enemy projectile / collision-active laser segment /
  harmful enemy of minimal contact metric (contact ≤ 0.25); identified iff ≤ 1.0, else "unidentified".
- **Class** at the reference fork j0 = k − 10 (d0 = 11 frames to the fatal post-state; "predicts" = t ≤ d + 2), first
  match: **D** enemy body / unidentified; **S** the const fork predicts the death (added class: the fork saw it);
  **A** killer not yet spawned at j0; **B** killer existed, exact fork predicts, const fork does not (action-hold);
  **C** killer existed, even the exact fork predicts no hit (fork fidelity gap; entity type laser /
  projectile-nonlinear (> 2 px off its constant-velocity extrapolation) / projectile-linear, plus flags).
  Secondary (report): the same over any of the 10 forks; per-offset tables; killer-only hits.
- **Decision rule** (brief, on the S6 primary classes): C ≥ 30 % → "fork fidelity gap on S5/S6" (modal C entity type);
  B ≥ 30 % → "action-hold blind spot"; A ≥ 50 % → "reaction-horizon limit"; else "mix". All triggered rules reported;
  the verdict is the first in that order.

## Sample (val only, lineage-stratified, declared)

- S6: M115 CP1 s6e 141100–141101 (B89, LATE) + M112 CP1 s6e 129100–129101 (REF M75-107, B89) × 3 lineages = 24 episodes.
- S5: same with s5e 141000–141001 / 129000–129001 = 24 episodes.
- Quotas ≥ 60 S6 / ≥ 40 S5 life losses (extension rounds 141102 / 129102, … if short). Sizing only, read from the
  committed traces before declaring: 77 S6 / 82 S5 life losses.
- **S1 Easy control:** every spent learned-only S1 Easy **val** log (M92, M106, M109 cp1 + ctrl, M110, M111;
  144 episodes, **38 life losses** — the brief asks 40; 38 is every spent S1 Easy val death available, disclosed). No
  BOMB-stack S1 Easy val log exists; the control is learned-only (same fork code, no shield). Lane A's live M114 not used.
- Replay stops after the last life-loss step + 1; expected 1,011,564 re-simulation decisions (S6 451,656 / S5 323,711 /
  S1 236,197). Budget ≤ 1.5M, hard stop 2.0M.

## Plumbing check (before the declaration; outside the sample; never counted)

`smoke/`: one BOMB episode (M115 CP1 S3 Normal 48600 / 141200, 12,964 steps, 1,329 fork rows checked against the
shield log, 0 mismatches) and one learned-only val episode (M111 S3 Easy 48600 / 128900, 11,899 steps, every pre-state
equal). Both passed; their deaths are Stage 3, not part of any table. One fix after it: M92's S1 logs have no
stage.json / difficulty.json (fallback to the s1e group, guarded by the per-step checks).

## Result (computed after the declaration; `result.json`, `diag/`, `budget.json`)

**Finding (preregistered rule, S6 primary classes): fork fidelity gap on S5/S6 (modal C entity type: projectile/nonlinear).** Every S5 / S6 / S1 episode re-simulated with
all fidelity checks passing (0 skipped; BOMB logs: recomputed fork == logged shield row at every checked decision;
learned-only logs: every pre-state equal). **Decisions: 1,011,564** (≤ 1.5M; forks are analytic).

| group | life losses | primary class (j0 = k − 10) |
|---|---|---|
| **S6 Easy** | 77 | D 8 (10.4 %), S 0 (0.0 %), A 24 (31.2 %), B 5 (6.5 %), C 40 (51.9 %) |
| S5 Easy | 82 | D 4 (4.9 %), S 0 (0.0 %), A 19 (23.2 %), B 11 (13.4 %), C 48 (58.5 %) |
| S1 Easy control (learned-only) | 38 | D 0 (0.0 %), S 14 (36.8 %), A 0 (0.0 %), B 20 (52.6 %), C 4 (10.5 %) |

- Rules triggered on S6: ['fork fidelity gap on S5/S6'] (C 51.9 % ≥ 30 %; B 6.5 %; A 31.2 % < 50 %). S5 gives the same verdict (C 58.5 %).
- **S6 class-C entity types:** {'laser': 3, 'projectile/linear': 15, 'projectile/nonlinear': 22} — **22 of the 40 are nonlinear-moving enemy bullets with
  flags 19 (NOSPAWNFLARE | NOSPAWNFADE | NOCLEAR; collision 12.6 × 12.6) in boss phase 9 (the final spell)**: their
  position at the fatal step is 5.5–53.8 px (20 of 22: > 24 px) away from where the exported-velocity extrapolation from 10 decisions earlier puts them, and
  the fork (even with the exact played path, even restricted to the killer) predicts no hit at any of the 10 forks,
  including 1 frame before. NOCLEAR also means a Bomb cannot clear them. The remaining C killers: linear projectiles
  15 (contact metric at death ≈ 0.25, i.e. grazing-boundary hits the fork's ellipse misses) and lasers 3.
- **S5 class-C entity types:** {'laser': 21, 'projectile/linear': 11, 'projectile/nonlinear': 16} — lasers (boss phases 2 / 6; the v1 fork's lasers are
  static) and nonlinear projectiles (boss phase 5).
- **Class A (report):** S6 23 / 24 and S5 17 / 19 are **lasers** that are not collision-active in any of the 10 fork
  snapshots (they become active at the fatal step; S6: 17 outside boss fights). The v1 fork ignores lasers until they
  are collision-active, so these are also a fork blind spot (telegraph not modelled), counted as A under the declared
  rule.
- **Any-fork (secondary):** S6 {'A': 18, 'B': 8, 'C': 42, 'D': 8, 'S': 1}; S5 {'A': 17, 'B': 16, 'C': 41, 'D': 4, 'S': 4}. Per offset on S6
  the const fork predicts the death in ≤ 1 / 77 at every offset 1..10 and the exact fork in ≤ 10 / 77.
- **S1 control:** the fork sees Stage 1 deaths: any-fork class S 33 / 38 (const fork
  predicts the death 30 / 38 one frame before; exact fork 33 / 38 at every offset 1..10); only 4 / 38 are C, 0 A,
  0 D. At the reference fork (10 frames before) 20 / 38 are B: the learned-only policy (no shield) changes direction
  inside the last 10 frames, so the held-action path misses a hit the exact path sees. The brief expected B / C ≈ 0
  on S1; C is ≈ 0, B is not (no shield there). 38 control deaths, not 40 (all spent S1 Easy val deaths).
- Killer kinds S6: {'enemy': 3, 'laser': 26, 'projectile': 43, 'unidentified': 5}; S5: {'enemy': 4, 'laser': 39, 'projectile': 39}. Unidentified S6 5 (metric > 1.0).
  Boss active at the fatal step: S6 73 %, S5 67 %.
- Per-lineage S6 classes: {'48500': {'A': 8, 'B': 1, 'C': 13, 'D': 3, 'S': 0}, '48600': {'A': 9, 'B': 2, 'C': 13, 'D': 1, 'S': 0}, '48700': {'A': 7, 'B': 2, 'C': 14, 'D': 4, 'S': 0}} (C is the largest class on all three).

**Next (brief):** fix the fork + shield retest (core module → auditor): candidate fixes named by this table —
(1) bullet motion beyond constant exported velocity (S6 final spell NOCLEAR bullets: e.g. finite-difference /
second-order extrapolation from the previous snapshot), (2) moving lasers (the existing opt-in tskill3 v1.2 / v1.3
laser models), (3) not-yet-active lasers (telegraphs) as hazards. Not a capability result.

Limits: analytic fork only (no engine fork); killer identification by contact metric (5 / 77 S6 unidentified → D);
A uses collision-active laser segments only; 77 S6 / 82 S5 deaths from two tasks' val logs (B89, LATE, M75-107
bases), lineage-stratified; S1 control is learned-only and 38 deaths.
