# M62 — Normal-difficulty teacher death anatomy (measurement, no training)

Brief: `claude/taisei-rsi-worker-brief-20261203.md` task M62 (H62), carried unchanged by brief 2026-12-03-b (rank 2).
Dispatched by the supervisor (Cycle 26). Driver: `research/rsi/m62_normal_death_anatomy.py`
(tests `research/rsi/test_m62_normal_death_anatomy.py`). Preregistration: ledger **T-20261128-195**
(kind experiment_plan), committed before the run.

## Question
M56 found the v3-m3 teacher clears Stage 1 Normal on only 2/16 dev seeds (46 deaths), with its first hit at one
seed-independent moment (decision 3,246–3,253, midboss attack 1) on 15/16 seeds. On Easy, death anatomy found almost no
"nowhere to hide" states (Stage 1 students 0/152, Stage 3 students 1/71 trapped at k = 15). **H62:** the teacher's
Normal deaths include real "nowhere to hide" states.

## Design (preregistered)
- **States:** every hit (pre alive → post not alive at one decision) in M56's committed v3-m3 Stage 1 Normal episodes
  `m56_normal_gate_20261201/eval/v3m3/eval_<seed>.trace.jsonl.gz`, 16 dev seeds 42152–42167 (replayed only; no sealed
  seed, no training seed). 46 hits; offsets k = 1 / 15 / 60 decisions before each hit, M57's skip rules (before frame 0;
  before the previous hit's respawn end) → 138 states, 0 skipped.
- **Environment:** M56's teacher environment (EnvConfig stage 1, difficulty 2 = Normal, practice off, 20k cap); the
  simulator's `State.difficulty` is asserted = 2 at reset; every replayed row is checked against the committed trace
  (pre and post: logical frame, player x/y, alive, deaths), fail closed.
- **Oracle (M25 best-of path, unchanged):** for each of the 18 movement actions, hold it 8 frames, then follow the
  continuation policy up to H = 120 frames, hit rule `alive_drop`. **Continuation set {v3-m3}** (first argmax of
  `risk_aware_scores_geom(obs, m36.raw_enemy_bullets, margin 3)`, unmasked; = M37/M56 planner). SAFE = survives H. With
  a single continuation the safe sets are a lower bound and p_trap an upper bound on true traps.
- **Per hit:** safe-set size and avoidable error (committed executed action fatal while the safe set is non-empty) at
  each k; segment = `m51.segment_labels` on M56's committed observer rows (opening / midboss_a<p> / post_midboss /
  boss_a<p>); hit number in the episode.
- **Bomb-rescue (report-only; ≈ 40 lines of new code, within the brief's ≤ 1 h):** in each state planned at k = 1 or
  k = 15 whose safe set is empty, one extra fork: frame 1 = (v3-m3 move, skill 1 = Bomb), then v3-m3 with skill NONE to
  H = 120, same hit rule. Rescued = survives H. `bomb_use_confirmed` (bombs_used increased on that step) and bombs held
  are recorded.
- **Verdict (preregistered, brief verbatim, k = 15, pooled over all hits with k = 15 not skipped):** p_trap = share
  with an empty safe set, Wilson 95% reported.
  - **DODGE-LIMITED** iff p_trap ≤ 0.10 (H62 FALSIFIED);
  - **SKILL-NEEDED** iff p_trap ≥ 0.30 (H62 SUPPORTED);
  - **MIXED** otherwise.
  - Any failed or missing episode job → INDETERMINATE.
- **Report-only:** per-segment counts and trap shares, avoidable error at each k (also per segment), trap share by hit
  number, late recoverability (empty at k = 1 but not at k = 15), distinct hit decisions, Bomb-rescue share
  (attempted / confirmed / rescued) at k = 1 and k = 15, DATASET_CARD.json (strategy §6).
- **Next step (brief, fixed now):** SKILL-NEEDED → the first costed-Bomb task (Bomb −100, oracle-trapped states only) on
  Normal. DODGE-LIMITED → a Normal teacher fix (v3.x) before any student work. MIXED → the supervisor decides.
- **Budget:** hard stop 1.5M decisions (checks 142,867 + run worst case 457,766 = 600,633); every job ≤ 2 h; run on 2
  cores, one native init per process (projected ≈ 5 min wall from the check episode's 25.7 s).

## Pipeline checks (checks/, before the preregistration) — PASS, 142,867 decisions
| check | what | result |
|---|---|---|
| replay | v3-m3 / 42152 replayed to its first hit (decision 3,248) in the labelling (shim) process | 3,250 pre/post rows identical to the committed trace; `State.difficulty` = 2; the reconstructed v3-m3 planner reproduces the committed pre-guard and executed action on all 3,249 decisions (0 / 0 mismatches) |
| fork episode | all 9 planned states of 42152 | 9 states, replay 9,633 + oracle frames 18,115 |
| fork vs fresh | 20 (state, action) pairs, fresh = multi-threaded, no shim, no fork | **20 / 20 equal** (digest_end, digest sequence, alive, death frame, frames) |
| Bomb fork vs fresh | report-only | 0 pairs: the check episode has no trapped k = 1/15 state |

Check-episode safe sets (42152): 5–10 safe actions at every planned state (k = 1 at the 3 hits: 6 / 7 / 2 safe).

Environment: library sha256 b007545e45b6ab7ebce84f5e12977fa5c173b7616d15904e69f1feff957c809e (build_rebuilt_sim.sh +
shared SDL3 3.4.12; `validate_rebuilt_sim` PASS), shim `oracle_nothreads.c` → a8e7beee…, torch 2.9.1+cu128 CPU,
Python 3.13.

## Result (appended after the run; the design above is unchanged, driver unchanged since the preregistration)
Run 14:13–14:17 SGT (3 min 54 s wall, 2 processes, one native init per process), **16/16 episode jobs rc 0**, longest
job 34 s. `m62_normal_death_anatomy.py recompute` → result and DATASET_CARD reproduced.

**DODGE-LIMITED (H62 FALSIFIED): p_trap at k = 15 = 0 / 46 = 0.00, Wilson 95% 0.00–0.077.** Not one of the teacher's
46 Normal deaths is "nowhere to hide" under the v3-m3 continuation: the safe set is non-empty at **every** state,
k = 1 / 15 / 60 (0 / 46 trapped at each offset; min safe-set size 2 at k = 1, 4 at k = 15, 1 at k = 60).

| k | evaluable | trapped | avoidable error (Wilson 95%) | median safe-set size |
|---|---|---|---|---|
| 1 | 46 | 0 | 44 / 46 = 0.96 (0.85–0.99) | 6.5 |
| 15 | 46 | 0 | 30 / 46 = 0.65 (0.51–0.77) | 9 |
| 60 | 46 | 0 | 46 / 46 = 1.00 (0.92–1.00) | 6 |

Report only:
- Segments (hits): midboss_a1 17, post_midboss 18, boss_a1 9, boss_a3 1, opening 1; trapped at k = 15 in none
  (midboss 0/17, post_midboss 0/18, boss 0/10, opening 0/1). Avoidable error at k = 15 by segment: boss 10/10,
  post_midboss 13/18, midboss 7/17, opening 0/1. Trap share by hit number (1st / 2nd / 3rd hit): 0/16, 0/16, 0/14.
- 23 distinct hit decisions over 46 hits (the first hit falls at 3,246–3,253 on 15/16 seeds, the second at 4,590
  on 11 seeds — the teacher dies at the same deterministic moments).
- **Bomb-rescue: not exercised** — there is no trapped state at k = 1 or 15 (0 Bomb forks; the code path was in place,
  0 Bomb decisions charged). Late recoverability: n/a (no k = 1 trap).
- DATASET_CARD: 138 states, 0 empty safe sets, executed STAY share 0.49, executed action oracle-fatal in 87% of states.
- Caveat on "avoidable error" for a deterministic teacher: the continuation is v3-m3 itself, so the executed action held
  8 frames and then v3-m3 largely re-traces the committed trajectory into the same hit. A fatal executed action is
  therefore expected (k = 60: 46/46); the informative number is that other actions do survive 120 frames at every state.

**Decisions:** run 413,019 (replay 128,758 + oracle frames 284,261 + Bomb 0) + checks 142,867 = **555,886**
(hard stop 1.5M). SGT-day 2026-12-03 ≈ 14.72M + 0.56M ≈ 15.28M.

**Next step (brief, fixed):** DODGE-LIMITED → a Normal teacher fix (v3.x) before any student work on Normal; the
costed-Bomb task has no trapped Normal state to start from. Where to look: the planner fails at the same few decisions
(midboss attack 1 ≈ 3,250; post-midboss ≈ 4,590) while 15 decisions earlier a median of 9 actions (min 4) survive 120 frames.
