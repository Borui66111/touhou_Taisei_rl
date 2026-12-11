# M105 — Stage 5 + Stage 6 Easy at a 30k stage-length cap, fixed M98 Bomb rule (lane B, no training)

Brief `claude/taisei-rsi-worker-brief-20261211-c.md`, task M105 (rank 2, lane B). Dispatched by the supervisor
(Cycle 66, 2026-12-11 ~16:58 SGT). Driver `research/rsi/m105_s56_cap30.py`, tests `research/rsi/test_m105_s56_cap30.py`.
Context: M104-S5 was closed INDETERMINATE by the supervisor (Cycle 65; ledger T-20261128-337) because its one CP1
clear came at 19,373 frames — the 20k cap is about the Stage 5 length; M104-S6 was INDETERMINATE with 5/24 BOMB
episodes alive at the 20k cap in the final boss. M105 retests both stages at a 30k cap on fresh seeds.

**H105:** with a cap that fits the stage length, the BOMB agent (COMBO M75-107 + S30F + M98 rule, pinned, unchanged)
clears Stage 5 and Stage 6 Easy. One result per stage: **M105-S5**, **M105-S6**.

## Code (thin wrapper; no new episode code, no copy of the rule; no pinned file edited)
- Wrapper over the **pinned M104 driver** `m104_s56_easy_bomb.py` `3dac7351…`, which wraps the pinned M98 driver
  `m98_shield_bomb.py` `f40ef906…` (M93 child `3e2b8383…` + M97 read-only observer `dfb0df97…` + `tti_shield_bomb.py`
  `c3c14a5b…` + `BombGuard(ExtGuard(h 30, fallback on))`) for **BOMB**, and the pinned `m89_hard_probe.py` `8235d43c…`
  for **NONE** (policy alone, no shield, no Bombs; report only), with M104's read-only fail-closed stage observer under
  M97's observer. `m100_s3_bomb.py` `648205c6…` pinned as a reference (unchanged). Base COMBO = M75 index-107 per lineage
  48500 / 48600 / 48700 (sha-gated). Rule: Bomb iff shield reason `fallback` AND predicted first hit t ≤ 10 AND stock
  > 0 AND no Bomb active (unchanged since M98).
- M104's module constants rebound (task, prereg mark, out dir, child path, stages / seeds / pipelines, scan block, job
  names, budget lines). **Three cap-only rebinds** (the only behavioural differences from M104; tested):
  1. **Episode cap 30,000**: `m93.CAP`, `m89.CAP`, `m98.CAP` = 30,000 (native `max_frames`; every episode file records
     `cap` 30000); per-episode worst case 30,015; replay limit 30,015.
  2. **Episode value**: `m93.value20` → `value_cap` = 30,000 if cleared else alive frames (M85's clear-as-cap value with
     cap 30,000; `m89.value20` already reads `m89.CAP`). The pinned children keep the key name `value20`; **in M105 files
     the key `value20` holds this 30k-cap value** ("30k mean" below). Every compute checks `cap == 30000` and
     `value20 == value_cap(report)` per episode, fail closed.
  3. **Genuine clear**: `m98.genuine` → `genuine30` = the pinned `m98.genuine` (M97's checks: report cleared, WON,
     stage_clear, no game over, not practice, no continues, stock config; difficulty values == [1]; `no_bombs` waived for
     BOMB only) **except M97's `before_cap` check (frames < 20,000) is replaced by frames < 30,000** — nothing else
     differs (test `test_genuine30_differs_only_in_cap`). Plus M104's stage check (stage values == [stage] at reset and
     every step, M97 final `stage_id` == stage), unchanged.
- Stage 5 / Stage 6, Easy (1), Reimu A, deterministic, 30k cap.

## Step 0 (before the preregistration; `step0/step0.json`) — PASS for both stages, 76,034 decisions (local 2 cores)
- Pins OK; models 3/3 = M75 `SHA256SUMS`. **Seed scan** 126000–126199 free (28,860 files / 51,074 seed-keyed
  integers; ledger seed keys / raw 6-digit text: no hit; no overlap with used ranges incl. M104's 125700–125899 and lane
  A's 130000–139999); lane B. Listed, not counted: 126000 / 126199 appear only in the `next_action` text of my M104-S5
  result event T-20261128-337 (it names M105's reserved block).
- **Stage 5, pipeline 126090 (lineage 48500):** stage observer 5 at reset and every snapshot (BOMB 14,116 / NONE
  3,428), M97 final stage_id 5; difficulty [1]; cap 30000 in both files. BOMB: game over at 14,115 frames (3 deaths),
  boss first active at frame 2,900 (max phase index 4), 52 fallbacks → 4 rule requests → 4 Bombs confirmed natively
  (report = observer); NONE: game over at 3,427 frames. **No clear → flags present and read 0** (episode_status 3,
  stage_clear 0, game_over 1) — disclosed. BOMB open-loop replay **digest-equal** (17038782309041775471, 14,115 steps,
  4 Bombs).
- **Stage 6, pipeline 126190 (lineage 48500):** stage observer 6 at reset and every snapshot (20,705 / 2,970), M97
  final stage_id 6; difficulty [1]; cap 30000. BOMB: game over at **20,704 frames** (3 deaths) — past the old 20k cap,
  i.e. the 30k cap is in effect — boss first active at frame 3,800, **max boss phase index 9**, 104 fallbacks → 14 rule
  Bomb steps → 1 confirmed natively (13 issued while the player was dead, see the diagnosis below); NONE: game over at
  2,969 frames. **No clear → flags present and read 0** — disclosed. BOMB replay **digest-equal**
  (5695934467625762747, 20,704 steps, 1 Bomb).
- **Stage 6 end-of-stage check (brief):** no pipeline episode cleared Stage 6, so the native marking of a Stage 6 clear
  could not be observed in step 0. The flags are present on Stage 6 and read 0 on a game over. Reading kept fail
  closed: a reported Stage 6 clear counts only if the native observer reads WON and stage_clear 1 (genuine check); a
  reported clear failing that is not counted and is disclosed. S6 is not dropped (the flags exist on Stage 6).

## Report-only diagnosis: M104 Stage 6 — 87 rule requests, 21 confirmed Bombs (`diag_m104_bomb_requests.json`)
From M104's committed CP1 files (`m105_s56_cap30.py diag-m104`; no episodes). Per Bomb step, the Bomb env records
alive before / after and the native `bombs_used` delta:
- **Stage 6:** 87 Bomb steps = **20 while alive, all 20 confirmed** + 67 while the player was dead (after a hit): 1
  confirmed (11 steps after the life loss), **66 with no native effect, 13–60 steps after a life loss**. So the 66 "lost"
  requests are no-ops issued during the post-hit death / respawn sequence: the shield keeps reporting `fallback` on the
  dead-state observation and the rule's gates (stock > 0, no Bomb active) do not check that the player is alive; the
  game ignores the input (stock unchanged, nothing wasted). Not a fault in confirmed Bombs.
- **Stage 5 (same files):** 80 Bomb steps = 65 alive (all confirmed) + 15 dead (8 confirmed 1–4 steps after the life
  loss — inside the native death-bomb window — and 7 no-ops 31–40 steps after).
- The larger S6 issue is coverage, not confirmation: **66 of 68 Stage 6 life losses (61 of 80 on Stage 5) had stock > 0
  and no confirmed Bomb in the 30 steps before** — the rule (fallback AND t ≤ 10) did not fire before most deaths.
- The rule is pinned and unchanged in M105; the same breakdown is reported for M105's episodes.

## Preregistration (criteria verbatim from the brief; fixed before any counted episode)
- **Seeds (lane B):** CP1 val Stage 5 **126000–126007**, Stage 6 **126100–126107** (× 3 lineages); pipelines 126090 /
  126190 (step 0 only); CP2 dev **42152–42167** × 3 lineages, BOMB only, per passing stage. No sealed seed. Lane A's
  136000–136999 untouched; M107's 126200–126399 reserved for M107.
- **CP1 per stage** (runners, spec `m105-cp1-20261211`, one job per lineage with both stages; BOMB episodes first, then
  NONE (report-only, cut first); per-job hard stop 700,000 ≥ 16 × 30,015 BOMB worst + NONE): BOMB 24 + NONE 24 per
  stage. **PASS iff BOMB ≥ 1/24 genuine at 30k** (≥ 2 = unambiguous → self-continue into CP2 for that stage; exactly 1
  = borderline → stop and wake the supervisor). One CP1 measurement event per stage (`CP1-S5`, `CP1-S6`; metrics
  `cp1_pass`, `cp1_unambiguous`).
- **CP2 per passing stage** (spec `m105-cp2-20261211`; dev 42152–42167, BOMB 48, 30k cap; the child refuses dev seeds
  unless a succeeded M105 CP1 measurement event for that stage with `cp1_pass` and `cp1_unambiguous` true is on the
  ledger): **SUPPORTED per stage iff dev ≥ 3/48 genuine AND the lowest-seed dev clear (ties: lowest lineage) replays
  digest-equal** (fresh process, open loop).
- **FALSIFIED per stage iff CP1 0/24 AND BOMB CP1 30k mean < 1.20 × NONE CP1 30k mean.** Else INDETERMINATE. One
  result event per stage (**M105-S5**, **M105-S6**).
- **Report:** clears under 20k as well as 30k; death times k and boss phase; Bombs per episode; alive-at-cap count;
  Bomb steps alive / dead and confirmed / no-op; NONE numbers; per-lineage clears.
- **Budget:** ≤ 4.0M expected, hard stop 4.5M: step 0 ≤ 185,000 (used 76,034); CP1 3 jobs × 700,000; CP2 3 jobs ×
  490,000 per passing stage (16 × 30,015 = 480,240), launched only if decisions so far + n_stages × (3 × 490,000 +
  30,015) ≤ 4,500,000. ≤ 4 h per job.
- Environment: local library `c9eeafa3…` (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim
  PASS), torch 2.9.1+cu128 CPU, Python 3.13.18, Intel Xeon @ 2.30 GHz; runners use the pinned CI build, CPU recorded.

## CP1 — Stage 5 **borderline (exactly 1/24) → STOP for supervisor review**; Stage 6 **FAIL (0/24) → M105-S6 INDETERMINATE (final)**
`cp1.json` (`m105_s56_cap30.py collect --cp cp1`; `recompute` → cp1 S5 / S6 reproduced). Fan-out run **48751971502**
(spec `m105-cp1-20261211` @ a2639253): cp1-48500 AMD EPYC 9V74 19.1 min, cp1-48600 Intel Xeon 6975P-C 15.4 min,
cp1-48700 Intel Xeon Platinum 8573C 18.6 min; 96/96 episodes rc 0, nothing cut; **864,403 decisions**. Every episode
file: cap 30000 and `value20` = 30k clear-as-cap value (checked); stage observer [stage] at reset and every step in all
96 episodes; difficulty [1].

| Easy, val × 3 lineages, 30k cap | BOMB genuine clears (48500/48600/48700) | BOMB 30k mean | BOMB deaths / confirmed Bombs | NONE (report) clears, 30k mean | BOMB / NONE |
|---|---|---|---|---|---|
| Stage 5, 126000–126007 | **1/24** (1/0/0) | 12,891.92 | 73 / 76 | 0/24, 1,886.29 | 6.83× |
| Stage 6, 126100–126107 | **0/24** | 17,310.13 | 72 / 19 | 0/24, 3,643.96 | 4.75× |

- **Stage 5:** the one clear is 48500 / **126002** at **17,673 frames** (2 deaths, 3 Bombs; native WON / stage_clear 1 /
  stage_id 5) — i.e. also a clear under 20k. **No Stage 5 episode reached 20,000 frames** (latest death at k 18,249);
  alive at the 30k cap 0. So on Stage 5 the cap was not what limited M104: the agent dies before the stage ends (median
  death k 6,638; median last death 13,129; boss-active deaths at phase index 3 (16) and 5 (9) most often). Same result
  as M104 CP1 (1/24) on fresh seeds. CP1 rule: **PASS but not unambiguous (exactly 1) → borderline → stop, no CP2,
  wake the supervisor** (CP1-S5 measurement T-20261128-340, status review_required; no M105-S5 result event yet).
- **Stage 6:** 0 clears; **7/24 BOMB episodes passed 20,000 frames, none alive at the 30k cap** (latest death at k
  22,164); boss-active deaths mostly at phase index 8 (14) and 9 (10) = the final boss; median last death k 18,876.
  At M104's 20k cap 5/24 were alive at the cap; with 10k more frames all of them died in the final boss. CP1 FAIL; BOMB
  / NONE 4.75 ≥ 1.20 → not FALSIFIED → **M105-S6 INDETERMINATE (final)** (CP1-S6 T-20261128-341, result T-20261128-342).
- **Bombs:** S5 76 rule Bomb steps, **76 confirmed** (70 alive + 6 inside the death-bomb window), 0 wasted, Bombs per
  episode 0–5 (mean 3.17), 24 of 79 life losses with a fallback in the 30 decisions before; 58 of 79 life losses had
  stock > 0 and no confirmed Bomb in the 30 steps before. S6 136 Bomb steps, **19 confirmed** (18 alive, 1 death-bomb),
  **117 no-ops while the player was dead** (the M104 pattern), Bombs per episode 0–3 (mean 0.79); **73 of 73 life
  losses had stock > 0 and no confirmed Bomb in the 30 steps before** — the fixed rule (fallback AND t ≤ 10) almost
  never fires before a Stage 6 death.
- NONE (report): S5 0/24 (max 5,940 frames), S6 0/24 (max 8,771 frames); 0 Bombs.
- Decisions so far: step 0 76,034 + CP1 864,403 = **940,437** (≤ 4.0M).
