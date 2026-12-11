# M100 — the fixed M98 shield-triggered Bomb rule on Stage 3 Easy (lane B, no training, no tuning)

Brief `claude/taisei-rsi-worker-brief-20261211.md`, task M100 (rank 2, lane B, after M101 / while M101's runners work).
Dispatched by the supervisor (Cycle 63, 2026-12-11 ~12:10 SGT). Driver `research/rsi/m100_s3_bomb.py`, tests
`research/rsi/test_m100_s3_bomb.py`.

## Code (no new episode code, no copy of the rule)
- **Bomb rule** = lane A's `research/rsi/tti_shield_bomb.py`, **pinned by sha256 `c3c14a5b…`** (committed with M98's
  passed plumbing check in `1229f79f`; not edited).
- **Driver** = lane A's `research/rsi/m98_shield_bomb.py`, **pinned by sha256 `f40ef906…`**; its episode / replay /
  runner / collect / checks code runs unchanged. `m100_s3_bomb.py` only rebinds module constants (task, prereg mark,
  out dir, child path, Stage 3 / Easy / group `s3e`, seeds, pipeline seed, identity episode, the brief's ratio
  thresholds 1.08 / 1.02) and its seed-scan function (lane-B block and rule) — the M93 / M97 binding pattern. Through
  it: M93's pinned episode child (`3e2b8383…`; deterministic argmax, wall mask on, TSKILL3 v1, M56 difficulty observer
  fail-closed), M97's read-only observer + `genuine_clear` (`dfb0df97…`), `tti_shield_bomb.make_bomb_env` and
  `BombGuard(M93 ExtGuard(h 30, fallback on))`. `pins.json` = M93 / M97 / tti_shield_bomb shas (checked in every
  child).

## Step 0 (0 decisions; `step0/step0.json`) — PASS
M94's committed S30F **Stage 3 Easy** episodes (`fanout/results/m94-run-20261210/run-*/final/s3e/*/s30f/`, 48
episodes; m98's `step0_stats` unchanged): **128 life losses** (= report deaths 128), **58 with a shield `fallback`
decision among the 30 decisions up to and including the fatal step → share 29/64 = 0.453 ≥ 0.25 gate** (48/128 = 0.375
with a fallback whose t_new ≤ 10; report only).

## Checks (before the preregistration; `checks/checks.json`) — PASS, 49,274 decisions (local 2 cores)
- Pins OK (M93 + its pins, M97, tti_shield_bomb, M98 driver); models 3/3 = M75 `SHA256SUMS`.
- **Seed scan** 125000–125099: free (21,457 files, 47,432 seed-keyed integers; ledger seed keys and raw 6-digit text:
  no hit; no overlap with used ranges incl. M101's 125500–125599); lane B.
- **Identity:** M94's committed S30F Stage 3 Easy episode (48500 / 134100, Intel runner) re-simulated through this
  binding as CONTROL (BombGuard rule off + Bomb env + M97 observer) → report, trace and shield rows identical (15,286
  decisions, digest 4978407009648620646); 0 Bomb steps.
- **Plumbing (pipeline seed 125090, Stage 3 Easy, lineage 48500, BOMB arm; not counted):** the rule fired 3 times
  (decisions 4,302 / 9,630 / 12,780; stock 3 / 3 / 2; t_new 9 / 6 / 9; 20 fallback decisions); all 3 Bombs confirmed
  natively (stock 3→2, 3→2, 2→1; bomb_active 0→1); report `bombs_used` 3 = `bomb_attempts` 3 = `bomb_uses_confirmed`
  3 = observer final `bombs_used` 3; native bomb-active alive frames 897, invulnerable alive frames 1,197, M97
  unexplained-invulnerable frames 0; episode cleared (16,994 frames, 2 deaths; genuine with the BOMB reading).
  **Open-loop replay (fresh process, movement + Bomb steps) digest-equal** (2610321686535724078; frames, deaths, won,
  bombs_used equal).
- Environment: local library `7144bfd5…` (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim
  PASS), torch 2.9.1+cu128 CPU, Python 3.13.18, Intel Xeon @ 2.10 GHz.

## Preregistration (ledger `experiment_plan` "M100 preregistration", committed before any counted episode)
- **H100 (brief):** the fixed M98 Bomb rule turns Stage 3 Easy boss-phase life losses into clears.
- **Arms (rule fixed in M98; no tuning):** base COMBO = M75 index-107 per lineage (sha-gated) + **S30F**; **BOMB** =
  Bomb iff shield reason `fallback` AND the fallback action's predicted first hit t ≤ 10 AND stock > 0 AND no Bomb
  active (movement = the fallback action); **CONTROL** = S30F unchanged (0 Bombs, fail-closed).
- **Seeds:** Stage 3 Easy **125000–125031** × 3 lineages × 2 arms = 192 paired episodes, 20k cap, deterministic. No
  dev, no sealed seed. Pipeline 125090 = plumbing only.
- **Runners:** spec `m100-run-20261211`, one job per lineage, both arms per seed in the same job (same CPU), per-job
  hard stop 1,125,000 (if it cuts, the last pairs are missing → INCOMPLETE, reported as such).
- **Genuine clear** = `m98.genuine` (M97's checks; difficulty values == [1] at reset and every step; `no_bombs` waived
  for the BOMB arm only) → report cleared, native WON, stage_clear ≠ 0, game_over 0, frames < 20,000, practice 0,
  continues 0, stock config.
- **Single checkpoint = final (brief verbatim):** **SUPPORTED** iff BOMB genuine clears ≥ CONTROL genuine clears
  **+ 10** (of 96) AND BOMB 20k mean ≥ **1.08 ×** CONTROL AND every BOMB reported clear is genuine AND the lowest-seed
  BOMB clear (ties: lowest lineage) replays digest-equal (fresh process, open loop: movement + Bomb steps; final
  digest, frames, deaths, won, bombs_used equal). **FALSIFIED** iff clear gain ≤ **+2** OR BOMB 20k mean < **1.02 ×**
  CONTROL. Else **INDETERMINATE**. value20 = 20,000 if cleared else alive frames.
- **Report (no criterion; as M98):** clears / deaths per lineage per arm; Bombs per episode and per clear; wasted Bombs
  (life loss within 60 frames after a confirmed Bomb); paired higher / lower / tie; Bomb requests vs fallback
  decisions; life losses with a fallback in the prior 30 decisions, BOMB vs CONTROL; share of BOMB life losses at
  stock 0; laser-proximate fatal share; boss-phase deaths (M56 rows); CONTROL compared with M94 S30F S3 Easy (12/48,
  13,788.10) and M97 S30 (23/96, 13,423.56).
- **Budget:** ≤ 3.0M expected (~2.7M), hard stop 3.5M = checks 0.1M (used 49,274) + runs 3 × 1,125,000 + replay 25k.
- **Scoreboard note (brief):** a separate "with skills: Bombs" row; 0-Bomb rows unchanged.
