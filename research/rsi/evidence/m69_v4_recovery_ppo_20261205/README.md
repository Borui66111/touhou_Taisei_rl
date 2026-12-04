# M69 (G6 LONG): teacher-v4 recovery segments at student hits → anchored-PPO ARM vs M68's committed CONTROL

Brief: `claude/taisei-rsi-worker-brief-20261204-c.md` rank 1 (supervisor Cycle 33; dispatched Cycle 34, 2026-12-05
00:01 SGT). M68 was stopped at its CP2 (ledger T-20261128-210, kind pivot): whole-episode v4 demos made the students
worse although the filtered v4 labels passed the label-quality gate. Driver: `research/rsi/m69_v4_recovery_ppo.py`
(thin wrapper around the byte-identical `m68_filtered_demo_ppo.py`, sha256 `7211568b…1139`, and through it the
byte-identical `m67_v4_demo_ppo.py` `1929dd1b…`, `m61_stage3_ppo.py` `2cadecde…`, `m65_teacher_v4.py` `93ccb7d1…`).
Tests: `research/rsi/test_m69_v4_recovery_ppo.py`.

## Preregistration (ledger T-20261128-211, committed before any training phase)

**H69 (brief):** v4 labels help when they start from the states the student actually reaches before its own hits
(on-policy, DAgger-style), not from v4's own trajectory. Adding v4 recovery segments from each training-rollout hit to
the aux buffer raises Stage 3 Easy survival and Stage 1 Normal clears above the paired CONTROL without hurting Stage 1
Easy. Basis: M58 (oracle relabel of student pre-hit states, Stage 1 Easy deaths ×0.70); M59/M60 (Stage 3 errors start
before k = 15; 45 % avoidable at k = 15, 23 % at k = 60); v4 avoids 103/103 gate hits (M65).

**Design (one change vs CONTROL):**
- **Parents, recipe, seeds = M68 exactly** (T-20261128-207 CONTROL): the 3 E28r children (M63 `model.pt`), phase
  indices 0–5 alternating Stage 3 Easy (even) / Stage 1 Normal (odd), difficulty passed explicitly and checked at
  every reset and pre-step state, rollout seeds 97000+ (48500) / 90000+ (48600) / 91000+ (48700), torch seeds
  100 p + j + 3,000,000, aux RNG `default_rng([p, j])`, fresh Adam then restored, λ_aux 1, aux batch 64, 200k FIFO
  from the lineage's M54 aggregate (m61 `rebuild`), training caps Stage 3 10k / Stage 1 20k, mask on, skills NONE.
  The ARM phase process **is** M68's CONTROL phase process (`m67.cmd_phase_child --arm ctrl` → `m61.cmd_phase`).
  **No demo starts and no v4 whole-episode demos.**
- **CONTROL = M68's committed phase-5 CONTROL children** (`m68_ctrl_of_<p>/cp2_model_phase5.pt`, sha256
  `478200d4…` / `e907fad6…` / `d139dfc3…`) — not retrained; committed val score 10,178.75 / 9,198.25 / 12,309.5
  (arm mean **10,562.1667**), Normal val clears 4 / 1 / 4; parents' val Stage 3 mean S 7,647 / 7,497.25 / 6,237.
- **ARM relabel** (new code, `relabel` child) after each ARM training phase j = 0–4 (a phase-5 relabel would only feed
  a phase 6, which M69 does not run):
  1. **Hits:** M57 rule on the process's committed step log (pre-step `alive` and not `post_alive`), in rollout order;
     phase 0 includes its critic warm-up rollouts (they are part of that process's rollouts and of its aux part);
     Stage 3 only k < 10,000 (k = the episode's decision index); **at most 12 per phase per chain, earliest first**.
  2. **Student state:** s0 = max(0, h − 60). A fresh process (training env stack: TSKILL3, the phase's stage /
     difficulty / training cap) replays each episode's committed actions from reset, every post-step digest checked
     against the step log (fail closed), and forks at each s0 (one replay per episode).
  3. **v4 for 180 decisions:** `m65.play_v4` **unchanged** (base planner by stage: v3.1 `fd_nomove` on Stage 3, v3-m3
     on Stage 1; K = 15 / 30 / 60, hold 8, H = 120, the m65 safe-set / probe forks) on a new `SegmentEpisode` (subclass
     of `m65.Episode`, new code): decision 0 = the student state s0, so m65's `before_frame0` rule keeps every
     backtrack inside the segment (the student's prefix is never changed); the probe stops at the segment end; the
     segment is done after 180 decisions (or at the episode end); a hit on the committed segment path (= a trapped hit
     in m65) ends the search and discards the segment. A rewind re-simulates the student's prefix from reset (m65's
     rule, digests checked).
  4. **Re-simulation from scratch:** a clean fork of the replay process (= reset + the student's committed prefix,
     digest-checked) steps only the 180 committed v4 actions — no probe, no safe set, no rewind — and records the
     TSKILL3 features, wall mask, pre-step alive / invulnerable flags, post digests and post views. **ACCEPTED** iff
     every post view (logical frame, x, y, alive, deaths) equals the search's and the segment is hit-free
     (`m65.hits_of`); otherwise discarded and counted by reason.
  5. **Aux buffer:** the accepted segments' (state, v4 action) pairs are appended to phase j's aux part (work dir:
     `phase<j>.*.npy` = rollout states + relabel states; `phase<j>.W.npy` weights 1 / **5**), so they enter the FIFO
     from phase j + 1 on through m61's unchanged `buffer_plan`. **Sample weight 5 = M58 convention:** the aux minibatch
     is drawn exactly as `e17.aux_loss_factory` (same RNG draws, mask-invalid labels excluded); when it contains
     relabelled states the CE is weighted with the per-sample weights normalised to mean 1 over the valid labels;
     without them it is the unweighted e17 CE (bit-identical path).
  6. Every replay / v4 (parent, probe, rewind, safe-set advance, oracle) / re-simulation frame is charged as a
     decision. A relabel job stops starting new segments when spent + replay to the next s0 + 20,000 would exceed
     150,000 (counted as `skipped_budget`, disclosed; not counted as attempted).
- **Mechanism check (determinism):** ARM phase 0 must equal M68 CONTROL phase 0 — step log, train log (phase-0 rows)
  and model (ARM `model_phase0` sha256 = M68 CONTROL phase-1 `init_sha256`) — because relabels enter only from phase 1.
  Mismatch → stop before phase 1 and report.

### G6 checkpoints (thresholds = brief, fixed now)
| CP | Run | Content | Pass threshold | Budget |
|---|---|---|---|---|
| 1 | 1 | ARM phase 0 (3 chains) + its relabel; oracle-fatal card of the new Stage 3 labels | phase-0 identity with M68 CONTROL **3/3**; **≥ 70 %** of attempted hits (pooled over the 3 chains) give a hit-free replay-verified segment; oracle-fatal (M25_BESTOF_H120 lazy query of the v4 label, e13b path, stage / difficulty / training cap; **M67 card rule**: fatal = the label dies within the horizon while the state's safe set is non-empty) on a **100-state sample of the new labels ≤ 8/100 per stage** (all 100 labelled, else FAIL). Stage 3 sample = phase-0 labels; **Stage 1 Normal sample = phase-1 labels, checked right after the phase-1 relabels of all 3 chains, before any phase 2** (same threshold; FAIL → stop). Sample: accepted segments in a `random.Random(6969 + stage)` shuffle of their sorted ids, ≤ 10 pre-step-alive vulnerable states each (same RNG), until 100 | ≤ 0.8M (+ the 0.45M aux-buffer rebuild, see Budget) |
| 2 | 1 | ARM phases 1–5 (weighted buffer) + validation of the 3 ARM phase-5 children on Stage 3 Easy 96200–96203 (10k) / Stage 1 Normal 96300–96303 (20k) (M68's CP2 validation child, deterministic, mask on, difficulty checked); commit model + Adam (`cp2_model_phase5.pt`) + `cp2.json` | (ARM val score (arm mean of S3 val mean S + 1,000 × Normal val clears) **≥ 1.03 × CONTROL arm mean 10,562.17 = 10,879.03**, or ARM Normal val clears **≥ 11/12**) **and** no ARM lineage with val S3 mean **< 0.80 ×** its parent's (7,647 / 7,497.25 / 6,237) | ≤ 1.7M |
| 3 | 1 or 2 | Dev evaluation: ARM + CONTROL children, Stage 3 Easy 16 dev 10k + Stage 1 Normal 16 dev 20k; ARM Stage 1 Easy 16 dev 20k (guard); mask on, deterministic, difficulty checked every step | final criteria below | ≤ 2.5M |

CP1 or CP2 FAIL → stop, commit, wake the supervisor. CP1–CP2 in run 1; CP3 in run 1 only if the projected whole
native run ≤ 3.5 h, else run 2 (resume from the committed phase-5 models). One `kind=measurement` event per checkpoint.

**Budget:** ≤ **5.0M** decisions for M69 in total (checks + rebuild + CP1 + CP2 + CP3), ≤ 2 worker runs, ≤ 1.5 days
(by 2026-12-06 18:00 SGT); jobs ≤ 4 h; every process < 2 h; whole native run ≤ 3.5 h. Hard stops: checks ≤ 0.65M
(incl. the rebuild), CP1 ≤ 0.8M, CP2 ≤ 1.7M, CP3 = the remainder of 5.0M. *Written reason:* the aux-buffer rebuild of
the 3 lineages (m61 `rebuild`, 3 × 6 × 25,000 = 450,000, a replay of the committed M54 aggregates) is a pipeline
precondition of phase 0 that the brief's per-CP costs do not list (M68 also kept it outside its CP1b line); it is run
before the preregistration as part of `checks/` and charged to the 5.0M total.

### Final criteria (dev 42152–42167; brief verbatim = M67 / T-20261128-203 thresholds)
- **Stage 3:** SUPPORTED iff ARM arm-mean S16 ≥ 1.10 × CONTROL **and** ≥ 7,430.477 **and** ARM > CONTROL on ≥ 2/3
  lineages. FALSIFIED iff ARM ≤ 1.02 × CONTROL or < 6,754.979. Else INDETERMINATE.
- **Normal:** SUPPORTED iff ARM ΣC_N ≥ CONTROL ΣC_N + 5 **and** ≥ 34/48 **and** ARM ΣD_N ≤ 79.9. FALSIFIED iff
  ARM ΣC_N ≤ CONTROL ΣC_N or ≤ 29. Else INDETERMINATE.
- **Guard:** ARM Stage 1 Easy ΣC_E ≥ 45/48 and ΣD_E ≤ 30; Bombs 0; fatal outward 0. Guard failure → SUPPORTED becomes
  INDETERMINATE. Incomplete → INDETERMINATE. A G6 stop → INDETERMINATE (or FALSIFIED if the final criteria can no
  longer be met).
- A SUPPORTED component + no BLOCKING audit → verified improvement (auditor first, G5 a). No checkpoint promotion.

**Report-only:** hits relabelled / discarded per phase (by reason); labels added; v4 vs student action disagreement
on the first 60 segment states; relabelled rows in the buffer and drawn per phase; CONTROL dev numbers vs parents
(M63 S16 6,754.979; Normal 29/48, 94 deaths) — CONTROL alone is not a claim.

**Seeds:** dev 42152–42167 only in CP3 evaluation; sealed 43000–43099 never; used blocks 44000–44015, 95000/95001,
95100 never; M69 reuses M68's rollout blocks (97000+ / 90000+ / 91000+) and validation seeds (96200–96203 /
96300–96303) training-side (no claim on them). The pipeline smoke in `checks/` uses the smoke block 47900+ (as
M61/M67/M68 smokes).

### Checks before the preregistration (`checks/checks.json`)
Pins (m68 / m67 / m61 / m65), parents' sha256, M68 CONTROL model sha256 vs `cp2.json`, M68 reference numbers, M67
seed audit; the aux-buffer rebuild of 48500 / 48600 / 48700 (0 digest mismatches, label mismatches ≤ 0.1 %); a
pipeline smoke on smoke seeds 47900+ (parent 48500: Stage 3 Easy 6,144 decisions incl. a 1,024 warm-up → relabel of
≤ 2 hits → Stage 1 Normal 2,048 decisions with the weighted buffer). The smoke phase 0 had **0 hits**, so the relabel
path was exercised by `check-relabel` (`checks/check_relabel.json`): the first 4 hits of M54's committed Stage 3 Easy
log `e24_s3cur_of_48500/steps/it0` (an old student, seeds 60500+, already digest-verified by the rebuild) → 4/4
segments accepted (720 labels; v4's base planner needed no backtrack in any of them), then a Stage 1 Normal smoke phase
1 (2,048, seeds 47900+) whose buffer held those 720 relabel rows (weighted path exercised: 26 relabel rows drawn in 24
of 128 aux minibatches), then the card path on 5 of their states (0 fatal). No M69 training-block, validation, dev or
sealed seed is played before the preregistration.

## CP1 result (run 1, 2026-12-04 17:15–17:46 UTC; ledger "M69 CP1") — **FAIL** (1 of 3 thresholds)

| Threshold (preregistered) | Result | |
|---|---|---|
| ARM phase 0 = M68 CONTROL phase 0 (step log, train log, model sha256), 3/3 | step logs, train logs equal; `model_phase0` sha256 **= M68 CONTROL phase-1 `init_sha256`** (`1591d401…` / `a68b68a9…` / `94c98226…`) | **PASS 3/3** |
| ≥ 70 % of attempted hits give a hit-free replay-verified segment (pooled) | **34 / 36 = 94.4 %** (48500 11/12, 48600 12/12, 48700 11/12; 2 discarded = v4 trapped hit) | **PASS** |
| oracle-fatal v4 labels on a 100-state Stage 3 sample ≤ 8/100 (all 100 labelled) | **13 / 100** (93 with a non-empty safe set; 100/100 labelled) | **FAIL** |

**CP1 FAIL → stop (brief), commit, wake the supervisor.** No phase 1 was started; the Stage 1 Normal card (phase-1
labels) was never reached.

- **Relabel (report only):** hits in the phase-0 logs (warm-up incl.) 22 / 21 / 18, Stage 3 window, first 12 per chain;
  accepted segments 34 → **6,120 new labels** (1,980 / 2,160 / 1,980), 69 of them mask-invalid (e17 rule would
  exclude them); v4 backtracked in 16 of the 34 accepted segments (19 backtracks); **v4 vs student
  disagreement on the first 60 segment states 1,260 / 2,160 = 58 %**. 0 skipped for the job cap.
- **Card (report only):** the 13 fatal labels cluster: **9 in one segment** (`48600_0_90003_4145`), 2 in
  `48600_0_90000_4140`, 1 each in two others; **10 / 13 are action 0 (stay)**. Under the M67 card rule the label is
  judged with M25's continuations (E2 teacher / E13 student), not with v4's own continuation (every accepted segment
  is hit-free under v4's continuation by construction).
- **Infrastructure failure (disclosed, fixed, rerun; not evidence):** attempt 1 (16:52–17:15 UTC, `cp1/attempt1_infra/`)
  ran phase 0 with this session's library path strings. Step and train logs equalled M68's, but the identity check
  (a) read `state_phase0.json` from the evidence dir instead of the work dir (FileNotFoundError; fixed in
  `identity_check(out, p, work)`, which also re-hashes `model_phase0.pt`), and (b) the torch_ppo checkpoint embeds
  `config.library_path` / `resource_path`, so a model file can only reproduce M68's sha256 with M68's path strings.
  The rerun passed the library / resources at M68's path strings
  (`/home/claude/touhou_taisei_rl/my_test/upstream/taisei-sim-rebuild/install/…`, a symlink to this session's
  validated build `8a6dee29…`) and reproduced M68's phase-0 model files byte for byte. Attempt 1's 150,528 decisions
  are charged.
- **Decisions:** CP1 585,358 (training 301,056 = 2 × 150,528 incl. attempt 1; relabel 164,213; card 120,089) ≤ 0.8M;
  checks 468,227 (rebuild 450,000 + smoke + check-relabel + card path). **M69 so far 1,053,585** of 5.0M. Native run
  2026-12-04 16:17–17:46 UTC (1.5 h, 2 cores). Library `8a6dee29…` (validate_rebuilt_sim PASS), shim `a8e7beee…`,
  torch 2.9.1+cu128 CPU, Python 3.13.
- **Resumable state:** `m69_arm_of_<p>/cp1_model_phase0.pt` (model + Adam; = M68's phase-0 files) +
  `cp1_state_phase0.json`, phase-0 step logs, `relabel/phase0.segments.jsonl.gz` (v4 actions, digests, flags) and
  `relabel/phase0.summary.json` (features / masks / labels sha256 of the relabel arrays, kept in the work dir; a resume
  re-runs the deterministic relabel and checks these sha256). `m69_v4_recovery_ppo.py recompute` → cp1 reproduced.
