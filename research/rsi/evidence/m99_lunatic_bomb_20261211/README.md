# M99 — Stage 1 Lunatic probe with the M98 Bomb rule (lane A)

Brief `claude/taisei-rsi-worker-brief-20261210-g.md` task M99 (unchanged in brief 2026-12-11, rank 4; supervisor
Cycle 63). Driver `research/rsi/m99_lunatic_bomb.py` = thin wrapper over pinned `m98_shield_bomb.py` (f40ef906…; its own
pins m93 3e2b8383…, m97 dfb0df97…, tti_shield_bomb c3c14a5b… in `pins.json`): M98's episode child with only constants
rebound (task, out dir, Stage 1, difficulty 4, seeds, seed gate). No training, no tuning, no new episode code.

## Preregistration (ledger `experiment_plan` "M99 preregistration", committed before any M99 episode)
- **Runs only if** M98's result event is SUPPORTED or INDETERMINATE (gate in code: `m98_result()`); skipped on
  FALSIFIED.
- **Arms:** BOMB = the M98 rule (COMBO M75 index-107 per lineage + S30F + Bomb iff fallback & t ≤ 10 & stock > 0 & no
  Bomb active); CONTROL = S30F, report-only.
- **Seeds:** Stage 1 **Lunatic** (difficulty 4; the M56 observer fails closed unless the simulator reports 4)
  **135500–135507** × 3 lineages (val; scanned free in M98's checks), 20k cap, deterministic. Dev 42152–42167 only in
  CP2. No sealed seed.
- **CP1 (val, local 2 cores):** BOMB 24 episodes, then CONTROL 24 (report-only; cut first by the hard stop).
  **PASS iff BOMB genuine clears ≥ 2 / 24 AND every BOMB reported clear is genuine** (M98's reading of M97's checks,
  difficulty values == [4]). A pass is committed as a `measurement` event (status succeeded) which opens CP2.
- **CP2 (dev 42152–42167 Lunatic, BOMB only, 48 episodes).**
- **SUPPORTED** iff dev BOMB genuine clears ≥ **3 / 48** AND the lowest-seed dev BOMB clear (ties: lowest lineage)
  replays digest-equal (fresh process, open loop, movement + Bomb steps). **FALSIFIED** iff CP1 BOMB **0 / 24**.
  Else **INDETERMINATE** (incl. a CP1 with 1 / 24, or CP1 ≥ 2 with dev < 3).
- **Report:** Bombs per episode (native bombs_used), death times (step of each life loss), clears / deaths per lineage;
  CONTROL CP1 numbers; reference M95 COMBO S30 Lunatic 0/24, 20k mean 9,698.79.
- **Budget:** ≤ 1.2M expected, hard stop 1.5M = CP1 700,000 + CP2 750,000 + replay 25,000.

## CP1 — **PASS** (unambiguous; `cp1.json`; local 2 cores, 48/48 episodes rc 0, nothing cut; 559,627 decisions)
M98 result T-20261128-318 = SUPPORTED → gate open.
| Stage 1 Lunatic, 135500–135507 × 3 | BOMB | CONTROL S30F (report only) |
|---|---|---|
| genuine clears / 24 (48500 / 48600 / 48700) | **13** (7 / 3 / 3) | 1 (0 / 1 / 0) |
| 20k mean | 15,420.79 | 11,180.08 |
| deaths | 45 | 71 |
| native Bombs (per episode) | 37 (1.54) | 0 |
- 13/13 BOMB reported clears genuine (M97 observer checks, difficulty [4]); rule ≥ 2/24 → **PASS** (margin 11 counts)
  → CP2 dev in this session (G7 2a self-continue). Wasted Bombs 0; life losses with a fallback in the prior 30
  decisions 12 (BOMB) vs 46 (CONTROL); laser-proximate fatal share 0.00 vs 0.41. Reference: M95 COMBO S30 0/24.

## CP2 + result — **H99 SUPPORTED** (`final.json`; `m99_lunatic_bomb.py recompute` → cp1 / final reproduced)
Dev 42152–42167 Stage 1 Lunatic, BOMB only, 3 lineages (local 2 cores, 48/48 rc 0, nothing cut; 589,554 decisions).
- **Dev genuine clears 31 / 48** (48500 **13**, 48600 **8**, 48700 **10**) ≥ 3 ✔; 31/31 reported clears genuine (M97
  observer: WON, stage_clear, game_over 0, frames 12,592–14,773 < 20,000, practice 0, continues 0, stock config,
  difficulty [4]); **lowest-seed dev clear 42152 / 48500 replayed open-loop digest-equal** (13,269 steps, 1 Bomb at
  step 10,858, digest 1164490155083295296, deaths 0, won) ✔ → **SUPPORTED**.
- Report: 20k mean 16,258.88; deaths 80 (22 / 29 / 29); native Bombs 84 (1.75 / episode), all confirmed, wasted 0;
  life losses with a fallback in the prior 30 decisions 31 of 80; at stock 0: 1; laser-proximate fatal share 1/80;
  unexplained-invulnerable frames 0 (all M99 episodes). Death steps per episode in `final.json` (`death_steps_bomb`).
- **Decisions M99 1,162,450** (CP1 559,627 + CP2 589,554 + replay 13,269) ≤ 1.2M.
- Scoreboard: "with skills: Bombs" row — first Stage 1 Lunatic clears (scripted test-time Bomb on the shield's
  no-escape signal + learned policy + shield; M95 COMBO S30 without Bombs 0/24). Needs the auditor before it counts.
