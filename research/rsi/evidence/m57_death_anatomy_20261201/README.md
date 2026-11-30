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
