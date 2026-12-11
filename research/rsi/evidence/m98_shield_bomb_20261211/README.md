# M98 — shield-triggered Bomb ("skills for nowhere to hide") on Stage 1 Hard (lane A)

Brief `claude/taisei-rsi-worker-brief-20261210-g.md` task M98 (unchanged in brief 2026-12-11, rank 1; supervisor
Cycle 63). Driver `research/rsi/m98_shield_bomb.py`; Bomb wrapper `research/rsi/tti_shield_bomb.py` (new; lane B's
M100 pins it by sha256 — never edited after this commit).

## Rule (fixed before any M98 episode; no tuning)
Base = COMBO: M75 index-107 per lineage 48500 / 48600 / 48700 (sha-gated) + **S30F** (`tti_shield_ext.shield_action_ext`
h 30, fallback on, via M93's `ExtGuard`, unchanged). Arm **BOMB**: at a decision where the shield reason is `fallback`
AND the played fallback action's predicted first hit t ≤ **10** frames AND the Bomb stock > 0 (decision observation
`player[6]` = native `player.bombs`) AND no Bomb is active (`skill_state[7]` = native `player.bomb_active`), the step is
`(fallback movement, Bomb)`. Everything else identical. **CONTROL** = S30F unchanged (same `BombGuard` wrapper with the
rule off; 0 Bombs, fail-closed). `tti_shield.py` / `tti_shield_ext.py` / `m93_shield_sweep.py` are not edited.

## Step 0 (0 decisions; `step0/step0.json`) — PASS
M94's committed S30F Stage 1 Hard episodes (`fanout/results/m94-run-20261210/run-*/final/s1h/*/s30f/`, 48 episodes):
**106 life losses** (= report deaths 106), **53 with a shield `fallback` decision among the 30 decisions up to and
including the fatal step → share 0.50 ≥ 0.25 gate** (49/106 = 0.46 with a fallback whose t_new ≤ 10, report only).

## Checks (before the preregistration; `checks/checks.json`) — PASS, 40,186 decisions
- Pins: m93_shield_sweep.py 3e2b8383… (+ its pins), m97_s3_clear_confirm.py dfb0df97…, tti_shield_bomb.py c3c14a5b….
- Seed scan: 135000–135099 and 135500–135599 free (21,431 files, 47,411 seed integers; ledger seed keys and raw ledger
  text: 0 hits; no overlap with used ranges); lane A range.
- Models: M75 index-107 × 3 = committed SHA256SUMS.
- **Identity:** M94's committed S30F Hard episode (48500 / 134000, Intel runner) re-simulated through the M98 binding as
  CONTROL (BombGuard rule off + Bomb env + M97 observer underneath) → report, trace and shield rows identical
  (12,924 decisions, cleared, digest 3553034842482160890); 0 Bomb steps.
- **Plumbing (pipeline seed 135090, Hard, lineage 48500, BOMB arm, not counted):** the rule fired twice (decisions
  1,208 and 11,694; stock 3, t_new 4 and 9); both Bombs confirmed natively (bombs_used_delta 1, stock 3 → 2 each time,
  bomb_active 0 → 1); report `bombs_used` 2 = `bomb_attempts` 2 = `bomb_uses_confirmed` 2 = observer final
  `bombs_used` 2; native bomb-active alive frames 598, invulnerable alive frames 748, M97 unexplained-invulnerable
  frames 0; 16 fallback decisions. Episode cleared (13,631 frames, 1 death; M97 checks pass with the Bomb reading).
  **Open-loop replay (fresh process, movement + Bomb steps) digest-equal** (5556709482131908541; frames, deaths, won,
  bombs_used equal).
- Environment: local library 1e5d9206…dc49 (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim
  PASS), torch 2.9.1+cu128 CPU, Python 3.13.18.

## Preregistration (ledger `experiment_plan` "M98 preregistration", committed before any counted episode)
- **H98:** when the TTI shield finds no escape and a hit is imminent, firing a Bomb converts a large share of COMBO's
  Stage 1 Hard deaths into survival, raising Hard clears — the first verified skill capability.
- **Arms:** BOMB vs CONTROL (rule above), paired. **Seeds:** Stage 1 Hard (difficulty 3) **135000–135031** × 3 lineages
  × 2 arms = 192 episodes, 20k cap, deterministic (argmax, no exploration noise). No dev, no sealed seed. Pipeline
  135090 = plumbing only (not counted). M99's block 135500–135507 is reserved (scanned now; used only after M99's own
  preregistration).
- **Runners:** spec `m98-run-20261211`, one job per lineage, both arms per seed in the same job (same CPU), per-job hard
  stop 1,125,000 decisions (if it cuts, the last pairs are missing → INCOMPLETE, reported as such).
- **Genuine clear** (M97's observer + `m97.genuine_clear`, readings fixed): every M97 check except `difficulty_easy`
  (replaced by difficulty values == [3] at reset and every step) and, for BOMB only, `no_bombs` → report cleared, native
  final status WON, stage_clear ≠ 0, game_over 0, frames < 20,000, practice 0, continues 0, stock config.
- **Single checkpoint = final (brief verbatim):** **SUPPORTED** iff BOMB genuine Hard clears ≥ CONTROL genuine clears
  **+ 10** (of 96) AND BOMB 20k mean ≥ **1.10 ×** CONTROL AND every BOMB reported clear is genuine AND the lowest-seed BOMB
  clear (ties: lowest lineage) replays digest-equal (fresh process, open loop: movement + Bomb steps; final digest,
  frames, deaths, won, bombs_used equal). **FALSIFIED** iff clear gain ≤ **+2** OR BOMB 20k mean < **1.03 ×** CONTROL.
  Else **INDETERMINATE**. value20 = 20,000 if cleared else alive frames. CONTROL must use 0 Bombs (fail closed).
- **Report (no criterion):** clears / deaths per lineage per arm; Bombs per episode and per clear; wasted Bombs (life
  loss within 60 frames after a confirmed Bomb); paired higher / lower / tie; S30F reference (M94 21/48); Bomb requests
  vs fallback decisions; laser-proximate fatal share; mechanism: life losses with a fallback in the prior 30 decisions,
  BOMB vs CONTROL (must fall); share of BOMB life losses at stock 0.
- **Budget:** ≤ 3.0M expected (~2.5M), hard stop 3.5M = checks 0.1M (used 40,186) + runs 3 × 1,125,000 + replay 25k.
- **Fallback (brief):** FALSIFIED → shield-foreseen deaths are not Bomb-preventable at this trigger; INDETERMINATE →
  M99 still runs (report-only interest); M99 is skipped on FALSIFIED.

## Result — **H98 SUPPORTED** (`final.json`; `m98_shield_bomb.py recompute` → final_reproduced)
Runners: spec `m98-run-20261211` → fan-out run **48712620235** (48500 Intel Xeon Platinum 8573C 28.5 min, 48600 Intel
6975P-C 24.2 min, 48700 Intel 6975P-C 26.0 min); 192/192 episodes rc 0, none cut; collected with manifests.

| Stage 1 Hard, 135000–135031 × 3 | BOMB | CONTROL (S30F) |
|---|---|---|
| genuine clears / 96 (48500 / 48600 / 48700) | **81** (28 / 29 / 24) | **45** (20 / 5 / 20) |
| 20k mean | **18,517.17** | **15,324.20** |
| deaths (life losses) | 118 | 215 |
| native Bombs used (per episode / per clear) | 111 (1.16 / 1.35) | 0 |

- **Criteria:** clears 81 ≥ 45 + 10 ✔ (gain **+36**); mean ratio **1.2084 ≥ 1.10** ✔; every BOMB reported clear genuine
  (81/81; M97 observer: WON, stage_clear, game_over 0, frames 12,875–14,970 < 20,000, practice 0, continues 0, stock
  config, difficulty [3]) ✔; **lowest-seed BOMB clear 135000 / 48500 replayed open-loop digest-equal** (13,252 steps,
  1 Bomb at step 11,340, digest 14469703787441998024, deaths 1, won) ✔; 192 episodes ✔ → **SUPPORTED**.
  CONTROL 0 Bombs (integrity ✔).
- **Mechanism:** life losses with a shield fallback in the prior 30 decisions **13 (BOMB) vs 117 (CONTROL)**; Bomb
  requests 111 = confirmed 111 (fallback decisions 778 vs 696); **wasted Bombs (death ≤ 60 frames after) 0**; BOMB life
  losses at stock 0: 1 of 118; laser-proximate fatal share 0.093 vs 0.447; native bomb-active alive frames 33,189;
  unexplained-invulnerable frames 0 in both arms.
- **Paired:** BOMB higher 38 / lower **0** / tie 58; clears only-BOMB 36, only-CONTROL 0. Override rate 2.97 % vs
  2.91 %; stay share 0.665 vs 0.690. CONTROL reproduces the M94 S30F level (45/96 vs M94 21/48).
- **Decisions M98 2,504,370** (checks 40,186 + runs 2,450,932 + replay 13,252) ≤ 3.0M.
- Scoreboard: a separate "with skills: Bombs" row (scripted test-time Bomb on the shield's no-escape signal; the 0-Bomb
  rows are unchanged). Needs the auditor before it counts (new wrapper `tti_shield_bomb.py`).
