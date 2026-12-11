# M102 — Stage 3 Normal with the fixed M98 Bomb rule (lane B, no training, no tuning)

Brief `claude/taisei-rsi-worker-brief-20261211-b.md`, task M102 (rank 1, lane B). Dispatched by the supervisor
(Cycle 64, 2026-12-11 ~14:25 SGT). Driver `research/rsi/m102_s3_normal_bomb.py`, tests
`research/rsi/test_m102_s3_normal_bomb.py`.

**H102:** the Bomb rule turns M101's Stage 3 Normal mid-boss deaths into the first Stage 3 Normal clears.

## Code (no new episode code, no copy of the rule)
- **Bomb rule** = `research/rsi/tti_shield_bomb.py`, **pinned by sha256 `c3c14a5b…`** (not edited).
- **Driver** = `research/rsi/m98_shield_bomb.py`, **pinned by sha256 `f40ef906…`**; its episode child, replay child,
  `load_episodes` / `arm_report` / `genuine` / `lowest_clear` run unchanged. `m102_s3_normal_bomb.py` rebinds module
  constants only (task, prereg mark, out dir, child path, Stage 3 / **Normal (2)** / group `s3n`, seeds, pipeline seed,
  identity episode, checkpoint dir) plus the seed gate and seed scan (lane-B block and rule) — the M99 / M100 binding
  pattern. `m100_s3_bomb.py` (`648205c6…`) is pinned as the reference binding. Through it: M93's pinned episode child
  (`3e2b8383…`; deterministic argmax, wall mask on, TSKILL3 v1, M56 difficulty observer fail closed), M97's read-only
  observer + `genuine_clear` (`dfb0df97…`), `tti_shield_bomb.make_bomb_env` and `BombGuard(M93 ExtGuard(h 30,
  fallback on))`. `pins.json` = M93 / M97 / tti_shield_bomb shas (checked in every child).
- **Arms:** base COMBO = M75 index-107 per lineage 48500 / 48600 / 48700 (sha-gated) + S30F.
  **BOMB** = Bomb iff shield reason `fallback` AND the fallback action's predicted first hit t ≤ 10 AND stock > 0 AND
  no Bomb active (movement = the fallback action). **CONTROL** = S30F unchanged (0 Bombs, fail closed; report-only).
- Stage 3, Normal (2), Reimu A, deterministic, 20k cap; value20 = 20,000 if cleared else alive frames (QA-15).
- **Genuine clear** = `m98.genuine` (M97's checks: report cleared, native final status WON, stage_clear ≠ 0,
  game_over 0, frames < 20,000, practice 0, continues 0, stock config; difficulty values == [2] at reset and every
  step; `no_bombs` waived for the BOMB arm only).

## Step 0 (before the preregistration; `step0/step0.json`) — PASS, 38,155 decisions (local 2 cores)
- Pins OK; models 3/3 = M75 `SHA256SUMS`.
- **Seed scan** 125600–125699: free (49,415 seed-keyed integers in evidence + fan-out results; ledger seed keys and
  raw 6-digit ledger text: no hit; no overlap with used ranges incl. M100's 125000–125099 and M101's 125500–125599);
  lane B.
- **Identity:** M100's committed BOMB Stage 3 Easy episode 48700 / 125001 (Intel runner; one rule Bomb at step
  9,424; cleared) re-simulated through this binding with Stage 3 Easy constants → report, trace, shield rows and Bomb
  record identical (17,659 decisions, digest 296558406059466898).
- **Pipeline 125690** (not counted; BOMB, Normal, lineage 48500): difficulty **[2]** at reset and every step (M56
  observer; M97 observer final difficulty 2); 17 fallbacks, 1 with t ≤ 10 → 1 rule request at step 2,653 → **1 Bomb
  confirmed natively** (stock 3 → 2, bomb_active 0 → 1, bombs_used 1 in report and observer, 299 Bomb-active alive
  frames, 0 unexplained invulnerable frames); game over at 10,248 frames (3 deaths); guard rows consistent;
  **open-loop replay digest-equal** (fresh process; digest 11075468355127630258, frames / deaths / Bombs equal).

## Preregistration (criteria verbatim from the brief; fixed before any counted episode)
- **Seeds (lane B):** CP1 val **125600–125607** × 3 lineages; pipeline 125690 (step 0 only); CP2 dev
  **42152–42167** × 3 lineages, BOMB only. No sealed seed.
- **CP1** (runners, spec `m102-cp1-20261211`, one job per lineage; per seed BOMB then CONTROL; 48 episodes):
  **PASS iff BOMB ≥ 1/24 genuine clears.** ≥ 2/24 = unambiguous → self-continue into CP2; exactly 1/24 = borderline →
  stop and wake the supervisor.
- **CP2** (dev 42152–42167 Stage 3 Normal, BOMB only, 48 episodes; the child refuses dev seeds unless a succeeded
  CP1 measurement event with `cp1_pass` and `cp1_unambiguous` true is on the ledger): **SUPPORTED iff dev ≥ 3/48
  genuine clears AND the lowest-seed dev clear (ties: lowest lineage) replays digest-equal** (fresh process, open
  loop: movement + Bomb steps; digest, frames, deaths, won, bombs_used equal).
- **FALSIFIED iff CP1 0/24 AND BOMB CP1 20k mean < 1.05 × CONTROL CP1 20k mean.** Else INDETERMINATE.
- **Report:** clears / deaths per lineage, Bombs per episode, death times k and boss phase (M56 boss row at each
  life loss), M101 comparison (M101 CP1 COMBO S30 no Bombs 0/24, mean 6,013.58; NONE 4,248.00).
- **Budget:** ≤ 2.0M expected (~1.2M), hard stop 2.5M: step 0 ≤ 80,000 (used 38,155); CP1 3 jobs × 330,000
  (16 × 20,015 = 320,240 worst); CP2 3 jobs × 330,000, launched only if decisions so far + 3 × 330,000 + 25,000
  (replay) ≤ 2,500,000; replay ≤ 25,000.
- Environment: local library `332d836a…` (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim
  PASS), torch 2.9.1+cu128 CPU, Python 3.13, Intel Xeon @ 2.30 GHz; runners use the pinned CI build, CPU recorded per
  job.

## CP1 result (`cp1.json`, `cp1/`) — PASS, unambiguous → CP2
Spec `m102-cp1-20261211` → fan-out run **48729429430** (cp1-48500 Intel Xeon Platinum 8573C 9.9 min, cp1-48600 Intel
6975P-C 11.6 min, cp1-48700 AMD EPYC 9V45 11.4 min; 48/48 rc 0, nothing cut); collected with manifests checked.
- **BOMB 5/24 genuine Stage 3 Normal clears** (48500 0, 48600 3, 48700 2; 5/5 reported clears genuine) → **PASS
  (≥ 1), unambiguous (≥ 2)** → self-continue into CP2. First Stage 3 Normal clears (M101 COMBO without Bombs: 0/24).
  Clears: 48600 / 125600 (18,965 frames, 2 deaths, 2 Bombs), 48600 / 125601 (17,701, 2, 3), 48600 / 125604 (16,730,
  1, 3), 48700 / 125604 (17,797, 2, 2), 48700 / 125605 (18,614, 2, 3).
- BOMB 20k mean **12,650.17** (11,035.88 / 13,441.63 / 13,473.00) vs CONTROL S30F (report) **6,462.71** (5,492.75 /
  6,786.88 / 7,108.50), ratio 1.957 (falsifier not hit); CONTROL 0/24 clears, 0 Bombs.
- Mechanism (report): 50 rule requests → 50 Bombs confirmed natively (2.08 per episode), 0 wasted (life loss within
  60 frames); life losses with a fallback in the prior 30 decisions 20 of 67 (BOMB) vs 50 of 72 (CONTROL). BOMB death
  decision quartiles 2,679 / 7,184 / 10,316; 35 of 67 BOMB life losses with the boss active (phase index 1: 19, 3: 9,
  2: 4, 4: 2, 5: 1).
- Decisions CP1 **457,118** (≤ 3 × 330,000); M102 so far 495,273 (step 0 38,155). CP2 launch check: 495,273 + 3 ×
  330,000 + 25,000 = 1,510,273 ≤ 2,500,000 ✔.

## CP2 result and verdict (`cp2.json`, `cp2/`, `replay/`) — **H102 SUPPORTED**
Spec `m102-cp2-20261211` → fan-out run **48733407383** (cp2-48500 Intel 6975P-C 14.0 min, cp2-48600 AMD EPYC 9V74
16.8 min, cp2-48700 Intel Xeon Platinum 8573C 16.4 min; 48/48 rc 0, nothing cut); collected with manifests checked.
- **Dev 42152–42167 Stage 3 Normal, BOMB: 8/48 genuine clears** (48500 0, 48600 6, 48700 2; 8/8 reported clears
  genuine) **≥ 3 ✔**. Clears (frames, deaths, Bombs): 48600 / 42153 (17,464, 2, 3), 42154 (16,721, 2, 4), 42155
  (17,286, 2, 2), 42157 (17,409, 2, 1), 42158 (17,293, 1, 2), 42165 (17,510, 2, 3); 48700 / 42154 (16,920, 1, 4),
  42166 (17,908, 1, 2). Every clear used ≥ 1 Bomb and lost ≥ 1 life.
- **Lowest-seed dev clear 42153 / 48600 replays digest-equal ✔** (fresh process, open loop: 17,464 movement steps +
  Bomb steps 5,100 / 9,532 / 9,963; digest 17061483071759174536, frames, deaths 2, won, bombs_used 3 equal).
- CP1 falsifier not hit (5/24, ratio 1.957) → **SUPPORTED** (preregistered rule).
- Report: dev 20k mean 11,843.33 (11,609.44 / 13,651.44 / 10,269.13); 133 deaths; 96 rule requests → 96 Bombs
  confirmed natively (2.0 per episode, 2.63 per clear), 0 wasted; life losses with a fallback in the prior 30
  decisions 34 of 135; death decision quartiles 3,331 / 7,492 / 10,333; 71 of 135 life losses with the boss active.
  Lineage 48500 cleared nothing on val or dev (0/8, 0/16); the capability sits in lineages 48600 / 48700.
- M101 comparison (same policy, S30, no Bombs): CP1 0/24, mean 6,013.58 — the Bomb rule moves Stage 3 Normal from no
  clear to 5/24 val and 8/48 dev.
- `m102_s3_normal_bomb.py recompute` → cp1_reproduced true, cp2_reproduced true.
- **Decisions M102: 1,067,730** (step 0 38,155 + CP1 457,118 + CP2 554,993 + replay 17,464) ≤ 2.0M.
