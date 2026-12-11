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
