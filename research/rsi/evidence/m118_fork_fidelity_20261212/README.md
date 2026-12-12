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
