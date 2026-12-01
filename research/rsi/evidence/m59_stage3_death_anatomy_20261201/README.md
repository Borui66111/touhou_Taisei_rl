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

## Result: **DODGE-LIMITED (H59 SUPPORTED)** — p_trap = **1 / 71** = 0.014 at k = 15 (Wilson 95% 0.003–0.076)

Run 12:56–13:34 SGT (2 processes), 32 / 32 episode jobs rc 0 (24 student + 8 teacher), 0 failed or missing;
driver unchanged since the preregistration. `m59_stage3_death_anatomy.py recompute` → result_reproduced.

| k | evaluable (skipped) | trapped (empty safe set) | avoidable error | safe-set median (min) |
|---|---|---|---|---|
| 1 | 72 (0) | 4 = 0.056 [0.022, 0.134] | 58 = 0.806 | 7 (0) |
| **15** | **71 (1)** | **1 = 0.014 [0.003, 0.076]** | 32 = 0.451 | 12 (0) |
| 60 | 69 (3) | 0 = 0.000 [0, 0.053] | 16 = 0.232 | 15 (5) |

Report only (k = 15, trapped / evaluable):
- per candidate: 48500 1/24, 48600 0/24, 48700 0/23;
- per segment: opening 0/1, pre_midboss 0/4, midboss 0/28, post_midboss 1/29, boss 0/9 (hits: 1 / 4 / 29 / 29 / 9);
- laser-proximate (M54 rule; 5 hits: 4 laser_proximate + 1 both) 0/5; collision-active laser within 48 px at the hit
  (8 hits) 0/8; PFLAG_NOMOVE bullet within 48 px (5 hits) 0/5. M54 fatal classes: bullet_only 58, neither 9,
  laser_proximate 4, both 1;
- late recoverability: of the 4 hits trapped at k = 1, 3 were not trapped at k = 15 (4.2% of all hits);
- the single trapped hit at k = 15: e24_s3cur_of_48500 / 42157, decision 5191, post-midboss, bullet-only, safe sets
  0 / 0 / 5 at k = 1 / 15 / 60.

**Contrast with Stage 1 (M57):** traps are still rare (Stage 1 0/152), but Stage 3 errors start earlier: the executed
action is already oracle-fatal while a safe action exists in 45% of hits at k = 15 (Stage 1 16%) and 23% at k = 60
(Stage 1 2%); the median safe set one decision before the hit is 7 of 18 actions (Stage 1 11).

**Teacher (report only, continuation {v3.1} only — lower-bound safe sets):** the v3.1 teacher's own 24 M49 Stage 3
hits: trapped 7/24 at k = 1, 5/24 = 0.21 at k = 15, 1/24 at k = 60; avoidable error 0.71 / 0.71 / 0.79. Four of its
five k = 15 traps are at decisions 4,180–5,464 (the post-midboss stretch where the one student trap also lies).

**Next step (brief, fixed):** DODGE-LIMITED → a second Stage 3 DAgger round (with M58's relabel if M58 is SUPPORTED,
else plain v3.1 labels). The costed-Bomb task stays without a supply of trapped Stage 3 Easy states (1 of 71).

## Decisions

Checks 209,318 + run: replay 222,828 + oracle frames 787,884 = **1,220,030** (hard stop 2.5M; run worst case
1,365,612). Longest job 230 s.

## Files

- `checks/` — pipeline checks (preregistration, `SHA256SUMS.prereg`).
- `states/<cand>_<seed>.jsonl.gz` — per state: executed action, safe set, witnesses, per-action teacher / student
  continuation outcomes (alive, death frame, frames, digests), collision-active lasers; `.hits.jsonl.gz` — per-hit
  proximity probe; `.stderr.txt` — Taisei log noise.
- `per_hit.jsonl.gz` — one row per hit (72 student + 24 teacher); `result.json`; `jobs.json`; `DATASET_CARD.json`
  (measurement-only label set); `SHA256SUMS`.

## Limits

- Safe sets are witnessed by two continuations (v3.1, student) after an 8-frame constant hold, H = 120, skill NONE:
  p_trap is an upper bound on true traps, so "trap-rare" is robust in the direction that matters; the avoidable-error
  rate is an upper bound on "the student chose a fatal action" only in the sense that a safe action exists under the
  oracle's action model.
- One evaluation episode per (candidate, seed); 8 dev seeds; the dev-seed episodes are replayed only.
- Segments split the opening gap at logical frame 1179 (M7's first laser frame); only 9 hits reach the stage boss.
- Teacher table uses {v3.1} only and is not comparable one-to-one with the student table.
