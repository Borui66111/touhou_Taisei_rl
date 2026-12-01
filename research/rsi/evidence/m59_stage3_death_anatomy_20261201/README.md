# M59 — Stage 3 death anatomy: dodging errors or nowhere to hide? (brief 2026-12-01-c rank 3)

Measurement only (no training, no tuning). Dev-seed episodes 42152–42159 are only replayed; no sealed seeds.
Driver: `research/rsi/m59_stage3_death_anatomy.py` (method = M57, `m57_death_anatomy.py`, applied to Stage 3).

## Preregistration (ledger T-20261128-180, committed before the run)

**Hypothesis H59:** most Stage 3 student deaths are avoidable 15 decisions before the hit (DODGE-LIMITED).

**States.** Every hit (pre alive → post not alive at one decision: the alive-flag rule, independent of the damage
source, so laser and bullet deaths count alike) in the M54 E24 children's Stage 3 evaluations
`m54_stage3_curriculum_20261201/e24_s3cur_of_{48500,48600,48700}/eval_s3/s3_<seed>.trace.jsonl.gz`
(8 dev seeds × 3 candidates = 24 episodes, **72 hits**). Offsets k = 1 / 15 / 60 decisions before the hit decision,
skipped if before decision 0 or before the previous hit's respawn end (M57's rules): 4 offsets skipped on the
committed traces, 212 distinct states.

**Environment.** The M54 Stage 3 evaluation environment (EnvConfig stage 3, difficulty 1 = Easy, practice off,
max_frames 10,000, reward preset v2.1 (reward is not used), TSKILL3 v1 via `m54._install()`). Every replayed row is
checked against the committed trace (pre and post: logical frame, player x/y, alive, deaths; fail closed).
Forks run in single-threaded Taisei (`oracle_nothreads.c` shim sha256 a8e7beee…, TAISEI_LOG_ASYNC=0, 1 torch thread).

**Oracle.** M25 best-of path (`m25.continuation_policy` / `fork_jobs` unchanged): hold each of the 18 movement actions
K = 8 frames, then a continuation policy up to H = 120 frames, hit rule `alive_drop`. Continuation set =
{**v3.1 teacher** (first argmax of `risk_aware_scores_geom(obs, raw, 3, velocity_mode='fd_nomove')` with M49's raw
plumbing — the M54 label rule; unmasked), **the student under test** (committed M54 `model.pt`, sha256-checked
against the M54 SHA256SUMS, TSKILL3 v1, wall mask on, deterministic argmax, skill NONE)}. An action is safe if any
continuation survives H. The student continuation is run only for teacher-fatal actions (exact for the safe set).
Code-path changes vs M57: Stage 3 environment and trace source; v3.1 instead of v3-m3; a per-hit proximity probe at
the hit decision's pre-step state (report only); the hit probe extends the replay to the last hit decision.

**Verdict (k = 15, pooled over the student hits, skips excluded; p_trap = share with an empty safe set):**
- **DODGE-LIMITED (H59 SUPPORTED):** p_trap ≤ 0.10;
- **SKILL-NEEDED (H59 FALSIFIED):** p_trap ≥ 0.30;
- otherwise **MIXED**. Any failed or missing student episode job → INDETERMINATE.

**Report only (fixed now):** per candidate; per segment (opening = before logical frame 1179, M7's first Stage 3
laser frame / pre_midboss / midboss / post_midboss / boss, from `m51.segment_labels` on the M54 observer boss rows);
laser-proximate as in M54 (the committed `m7.classify_fatal` class: nearest laser point clearance < 24 px) vs not;
natively at the hit: a collision-active laser segment within 48 px (centre-line distance − visual half-width ≤ 48)
and a collidable `PFLAG_NOMOVE` enemy bullet within 48 px (centre distance); all with Wilson 95% intervals;
avoidable-error rate at k = 1/15/60; late recoverability (empty at k = 1, non-empty at k = 15).
The v3.1 teacher's own M49 phase-2 Stage 3 hits (committed `m49_teacher_v31_20261201/eval/p2_s3_v31`, 24 hits on
8 dev seeds) are replayed in M49's environment with continuation set {v3.1} only (a lower bound on its safe sets).

**Next step by verdict (brief, fixed):** DODGE-LIMITED → a second Stage 3 DAgger round (with M58's relabel if M58 is
SUPPORTED, else plain v3.1 labels); SKILL-NEEDED → the first costed-Bomb task on Stage 3 (Bomb only in oracle-trapped
states, reward v2.1 Bomb cost −100, oracle extended with a "Bomb now" action); MIXED → both, Bomb first, restricted
to trapped states.

**Budget.** Hard stop 2.5M decisions. Checks 209,318; run worst case 1,365,612 (32 episodes: 24 student + 8 teacher;
replay + 18 × 2 × 128 frames per student state, 18 × 128 per teacher state) → ≤ 1.58M.

## Pipeline checks before preregistration (`checks/`, PASS)

1. Replay of e24_s3cur_of_48500 / 42152 (shim process) reproduces the committed trace on **4,440 / 4,440** rows up to
   and including its first hit (decision 4,438), and the student policy reconstructed here reproduces the committed
   executed action on **4,439 / 4,439** decisions.
2. Fork-vs-fresh fidelity: **26 / 26** (state, action, policy) pairs equal (digest_end, digest sequence sha256, alive,
   death frame, frames) between fork children and fresh normal processes (multi-threaded, no shim, no fork):
   20 pairs on the 9 states of the check episode (no laser on screen there) + 6 pairs on the 3 collision-active-laser
   states of e24_s3cur_of_48500 / 42154 (the first episode in plan order with such states; 8 / 16 / 16 collision-active
   lasers natively); 8 student and 18 teacher continuations.
3. Death detector: the alive → not-alive rule (`hits()` on the trace; `alive_drop` in the continuation) does not
   depend on the damage source.

The check episode's oracle outputs (1 of 24 student episodes, 3 of 72 hits) and the 3 laser states of 48500/42154
were seen before this preregistration; criteria are the brief's, unchanged.

Environment: library sha256 46eeed62015840a9221d446184b5395d8c063c334e90ba034130439ab57631c8 (local rebuild of
public Taisei 5668c41b + patch, headless SDL3 3.4.12; validate_rebuilt_sim PASS), torch 2.9.1+cu128 CPU, Python 3.13.
