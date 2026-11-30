# M57: death anatomy of the TSKILL3 students on Stage 1 Easy (brief 2026-12-01-b, task M57)

Preregistration: ledger `T-20261128-172` (this commit). Result: the next ledger event citing M57.
Driver: `research/rsi/m57_death_anatomy.py` (module docstring = the full design; pure tests
`test_m57_death_anatomy.py`, CI-registered). Measurement only: no training, no tuning; dev-seed episodes are only
replayed. No sealed seeds.

## Question (H57)

Are most remaining Stage 1 student deaths avoidable 15 decisions before the hit (some action has a surviving
continuation: dodging errors), or traps ("nowhere to hide": the case for a costed Bomb)?

## Design (as the brief)

- **States:** every hit (pre alive → post not alive) in the six M51 primary (mask-on) episode sets: **152 hits**
  in 74 episodes. Offsets k = 1, 15, 60 decisions before each hit decision; an offset is skipped (counted) if it
  falls before decision 0 or before the previous hit's respawn end (first later decision whose pre-state is alive
  and not invulnerable). On the committed traces: **0 skips** (456 states).
- **Reconstruction:** one process per episode replays the committed movement actions (skill NONE) through the M51
  primary env (E17 eval EnvConfig, 20k cap, the family's TSKILL3 install as M51) and checks every replayed row
  (pre and post: logical frame, player x/y, alive, deaths) against the committed trace, failing closed.
  Single-threaded Taisei for forks (oracle_nothreads.c shim, sha256 `a8e7beee…`, TAISEI_LOG_ASYNC=0, 1 torch thread).
- **Oracle (M25 best-of path, continuation set swapped):** each of the 18 movement actions is held K = 8 frames,
  then a continuation policy runs up to H = 120 frames (`m25.continuation_policy` and `m25.fork_jobs`, unchanged;
  hit = alive drop / deaths counter / LOST). **Continuation set = {v3-m3 teacher (first argmax of
  risk_aware_scores_geom, margin 3, unmasked, as M37), the student under test (its committed model.pt,
  sha256-checked, wall mask on, deterministic argmax, skill NONE)}.** An action is safe if any continuation
  survives H. Change vs M25, stated: the student continuation is run only for actions whose teacher continuation
  dies (exact for the safe set; per-action witnesses are 'teacher' first).
- **Per hit:** safe-set size at k = 1/15/60; avoidable error at k = the student's executed action at that state is
  fatal under the best-of while the safe set is non-empty; segment (m51.segment_labels of the M51 observer boss
  rows at the hit decision); family.

## Preregistered verdict (k = 15, pooled over the 152 hits, skips excluded)

p_trap = share of hits whose safe set is empty at k = 15.
- **DODGE-LIMITED (H57 SUPPORTED):** p_trap ≤ 0.10.
- **SKILL-NEEDED (H57 FALSIFIED):** p_trap ≥ 0.30.
- otherwise **MIXED**.

Report only: p_trap per family and for the boss-fight hits (Wilson 95% intervals) and per segment; late
recoverability (empty at k = 1 but not at k = 15); avoidable-error shares; the same table for the v3-m3 teacher's
own M37 Stage 1 hits (committed `m37_teacher_policy_20261130/eval/s1_m3` traces: 8 hits on 4 seeds) with the
continuation set {v3-m3} only (no student; a lower bound on its safe sets).

Next step by verdict (fixed in the brief): DODGE-LIMITED → a boss-phase DAgger / oracle-relabel round on the E22c
children; SKILL-NEEDED → the first costed-Bomb task (Bomb only from oracle-trapped states, reward v2.1 Bomb cost
−100); MIXED → both, Bomb first restricted to trapped states.

## Pipeline checks before this preregistration (`checks/`, PASS)

1. Replay of e23_48500 / 42152 (labelling process, shim) reproduces the committed trace on every row up to and
   including its first hit: **7,809 / 7,809 rows** (pre and post), 0 mismatches.
2. Fork-vs-fresh fidelity (M13/M16 method): the full M57 episode job on e23_48500 / 42152 (9 states), then
   **20 (state, action, policy) pairs** on 7 states (14 teacher, 6 student continuations), each re-run in a fresh
   normal (multi-threaded, no shim, no fork) process: **20 / 20 equal** on digest_end, digest sequence sha256,
   alive, death frame and frames.

Disclosure: the check episode's oracle outputs (1 of 78 episodes, 3 of 152 hits) were computed and seen before
this preregistration; the criteria are the brief's, unchanged.

## Budget

Hard stop **4.0M** decisions (brief; written reason there: one measurement = one candidate-equivalent).
Checks: 227,024 (replay check 7,809; check episode 10,780 replay + 21,708 oracle frames; 20 fresh re-runs
186,727). Run worst case from the plan: 2,961,449 (replay to each episode's last state + 18 × 2 × 128 per student
state, 18 × 128 per teacher state). Total worst case ≈ 3.19M ≤ 4.0M. Each job is one episode (≤ ~3 min).
Library sha256 `a7a1a63a…` (local rebuild of public Taisei 5668c41b + patch; validate_rebuilt_sim 5/5 PASS),
torch 2.9.1+cu128 CPU.

## Result: **DODGE-LIMITED (H57 SUPPORTED)** — p_trap = **0 / 152** at k = 15 (Wilson 95% 0–0.025)

All 74 student episodes and 4 teacher episodes ran (78 jobs, 0 failed, every replayed row matched the committed
trace). No offset was skipped. **No hit is a trap at any offset**: even one decision before the hit, every one of
the 152 states has at least 3 safe actions (median 11 of 18).

| offset k | evaluable | trapped (safe set empty) | safe-set size median (min) | avoidable error (executed action fatal, safe exists) |
|---|---|---|---|---|
| 1 | 152 | **0** (0–0.025) | 11 (3) | 115 / 152 = 0.757 (0.683–0.818) |
| 15 | 152 | **0** (0–0.025) | 16 (9) | 24 / 152 = 0.158 (0.109–0.224) |
| 60 | 152 | **0** (0–0.025) | 18 (9) | 3 / 152 = 0.020 (0.007–0.056) |

Report only:
- p_trap at k = 15 per family: E23 0 / 96 (0–0.039), E22c 0 / 56 (0–0.064); boss-fight hits 0 / 116 (0–0.032);
  by segment: boss 0/116, post_midboss 0/23, midboss 0/9, opening 0/4.
- Late recoverability (empty at k = 1 but not at k = 15): 0 of 152 (no hit is empty at k = 1).
- Avoidable error at k = 15 by family: E23 15 / 96, E22c 9 / 56; at k = 1: E23 77 / 96, E22c 38 / 56.
- Witnesses: 6,483 safe (state, action) outcomes witnessed by the v3-m3 teacher continuation, 423 only by the
  student continuation (the student is evaluated only where the teacher continuation dies).
- **M37 v3-m3 teacher's own Stage 1 hits** (8 hits on 42155 / 42159 / 42165 / 42167; continuation {v3-m3} only):
  trapped 0 / 8 at every offset; the teacher's own executed action is fatal under its continuation at k = 1 on 8/8,
  k = 15 on 7/8, k = 60 on 6/8 (with a single continuation equal to the executed policy this mostly re-traces the
  actual death; report only).

Reading: the remaining Stage 1 deaths of both student families are **dodging errors, not "nowhere to hide"**. At
k = 15 the student's own action still leads to survival under the best-of continuation in 84% of hits, so most
fatal choices are made in the last ~15 decisions; at k = 1 its action is fatal in 76% of hits while a median of 11
actions survive. By the brief's fixed rule the next step is **a boss-phase DAgger / oracle-relabel round on the
E22c children** (116 of the 152 hits are in the stage-boss fight). The costed-Bomb task has no trapped state to
start from on Stage 1 Easy.

## Decisions

Checks 227,024 + run **2,046,364** (replay to each episode's last state 804,905 + oracle frames 1,241,459) =
**2,273,388** (hard stop 4.0M; worst case was 3.19M). Longest job 124 s; run 07:03–07:55 SGT on 2 cores.

## Files

`checks/` (checks.json, the check episode's fork outputs; `SHA256SUMS.prereg`), `states/<cand>_<seed>.jsonl.gz`
(per state: executed action, safe set, witnesses, teacher outcomes for all 18 actions, student outcomes for the
teacher-fatal ones; digests per outcome) + stderr, `jobs.json`, `per_hit.jsonl.gz` (152 student + 8 teacher hits),
`result.json`, `DATASET_CARD.json` (§6; measurement-only label set: executed-action stay share 0.432, executed action oracle-fatal 0.311 over the 456 student states, 0 empty safe sets), `SHA256SUMS`. `python research/rsi/m57_death_anatomy.py recompute <dir>` re-derives the result from
`states/` and the committed M51/M37 traces (pure; also in CI).

## Limits

- Safe = witnessed by one of two continuation policies within H = 120 after an 8-frame hold; a trap verdict would
  have been an upper bound, but none occurred. "Avoidable" means a surviving action existed at that state; it does
  not say the student could have identified it.
- Hold-then-continue actions are constant for 8 frames; this is the M25/M16 action model, not the student's
  per-frame control.
- Skill NONE everywhere (Bomb not used), as the question requires.
- The check episode's oracle outputs (1 of 78 episodes, 3 of 152 hits) were seen before the preregistration.
- One stage, one difficulty (Stage 1 Easy); the M51 students only.
