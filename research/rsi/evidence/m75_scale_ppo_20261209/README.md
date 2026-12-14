# M75 (G6/G7 LONG, lane A): scale test — the E28r line at 10× its PPO budget vs the matched old-budget start

Brief: `claude/taisei-rsi-worker-brief-20261209.md` section M75 (supervisor Cycle 45 dispatch, 2026-12-09 12:1x SGT,
lane A). Driver: `research/rsi/m75_scale_ppo.py` (thin wrapper around the byte-identical `m68_filtered_demo_ppo.py`
`7211568b…`, which wraps the byte-identical `m67_v4_demo_ppo.py` `1929dd1b…`, `m61_stage3_ppo.py` `2cadecde…` and
`m65_teacher_v4.py` `93ccb7d1…`). Tests: `research/rsi/test_m75_scale_ppo.py`.

## Preregistration (ledger T-20261128-234, committed before any training-block, V, dev or sealed episode)

**H75 (brief):** every PPO candidate so far used 12 PPO phases × 25,088 decisions (E28r) or less beyond its parent.
If budget is the limiter, continuing the anchored recipe to 10× that budget raises Stage 3 Easy survival and/or Stage 1
Normal clears; if the late-phase decline seen in M61/M64/M68 is the limiter, val will flatten or fall.

**Design (one change = more phases; everything else the M68 CONTROL path verbatim).**
- **Start (matched):** M68's committed CONTROL phase-5 states
  `evidence/m68_filtered_demo_ppo_20261204/m68_ctrl_of_{48500,48600,48700}/cp2_model_phase5.pt` (model + Adam; sha256
  = M68 `cp2/cp2.json` `478200d4…` / `e907fad6…` / `d139dfc3…`) = E28r child + critic warm-up + PPO indices 0–5.
  Continued at indices 6, 7, … with M68's CONTROL phase process unchanged (`m67.cmd_phase_child --arm ctrl` →
  `m61.cmd_phase`): lr 1e-4 with the saved Adam restored (`init_optimizer=True`; `torch_ppo` fails closed on another
  lr), γ 0.999, GAE 0.95, entropy 0.01, λ_aux 1, aux batch 64, FIFO 200k, labels v3.1 (Stage 3) / v3-m3 (Stage 1),
  phases alternating Stage 3 Easy (even index) / Stage 1 Normal (odd index), caps 10k / 20k, wall mask on, skills NONE,
  difficulty passed explicitly and checked at every reset and pre-step state (fail closed).
- **Rollout blocks:** **104000–104999 (48500), 105000–105999 (48600), 106000–106999 (48700)**; the episode counter
  restarts at 0 in the new block (the driver writes `state_phase5.json` with `next_episode_index` 0; M68's own
  counter was in its 97000+/90000+/91000+ blocks).
- **Torch seed of index j ≥ 6:** 100 p + j + 5,000,000 (m67's seed-offset wrapper with its offset set to 5,000,000;
  M68's indices 0–5 used +3,000,000).
- **Aux buffer — restored exactly** (brief: "restore it from committed state if possible"). The buffer at the start of
  index j is the last 200k of [M54 aggregate (6 × 25,000), indices 0..j−1]. M68 did not commit the arrays, but it
  committed every CONTROL phase's steps log (moves, per-step digests, v3.1 labels) and `labels/phase<i>.npz`. Restore =
  (a) the M54 aggregate rebuild exactly as M68 did (m61 rebuild child via m67, 450,000 decisions), and (b) a replay of
  M68 CONTROL's committed phase 0–5 steps logs (175,616 states per lineage) in the training env stack (same
  EnvConfig, TSKILL3 v1 features, wall mask), with every per-step digest, pre-step alive/deaths and label-mask validity
  equal to the committed values and the labels = the committed v3.1 labels (steps log == labels npz), all fail
  closed. Index 6 therefore starts from the 200k buffer M68's next process would have built (24,384 M54 it5 states +
  all 175,616 M68 CONTROL rollout states).
- **FIFO window (exact; unit-tested):** once indices 0..j−1 hold ≥ 200,000 states (j ≥ 7: 200,704) no M54 state is in
  the window, so the phase child drops the M54 parts from the part list (`m61.M54_ITERS = 0` inside that process
  only). The buffer contents are identical; this lets later sessions resume by replaying only this task's committed
  steps logs of the window instead of re-running the 450,000-decision M54 rebuild.
- **Validation set V** (brief, fixed): Stage 3 Easy **107000–107007** (10k), Stage 1 Normal **107100–107107** (20k),
  Stage 1 Easy guard **107200–107203** (20k); deterministic argmax, mask on, skills NONE; M68's validation child (m54
  episode child + M56 read-only difficulty observer, fail closed) with the block's difficulty passed explicitly.
  **Val score** = mean Stage 3 alive frames S over the 8 (a 10k truncation counts 10,000) + 1,000 × Normal clears (of 8).
- **REF** (old budget, matched start) = the 3 verified E28r children (M63 `e28r_s3ppo_of_{48500,48600,48700}/model.pt`)
  on V. **START** (M68 CONTROL index 5) on V is report only (the 6-phase effect).
- **Budget unit B** = 12 PPO phases (E28r). Checkpoints count PPO phases beyond the E28r children.

**Checkpoints (brief verbatim).**

| CP | Content | Pass threshold (all) | Hard stop (decisions) |
|---|---|---|---|
| 0 | this prereg → REF and START on V; re-run of REF 48500 on Stage 3 107000 (determinism) | complete, deterministic re-run identical (report, trace, obs, laser rows equal; else infra STOP) | 1,950,000 (worst 1,931,815; brief ≤ 1.92M) |
| 1 | train indices 6–23 → ARM on V | ARM arm-mean val score ≥ **1.00 × REF arm-mean**; each lineage's ARM S3 val mean ≥ **0.80 × its REF**; ARM Easy-guard clears ≥ **REF − 2** (of 12); Bombs 0, fatal outward 0 (ARM val episodes) | 2,350,000 (train 1,354,752 + val 960,900; brief 1.4M + 0.96M) |
| 2 | train indices 24–47 → ARM on V | ARM val score ≥ **1.05 × REF** and ≥ **0.97 × ARM at CP1**; no collapse (as CP1); guard (as CP1) | 2,800,000 (train 1,806,336 + val 960,900) |
| 3 | train indices 48–107 → ARM on V (report) → **dev eval of the index-107 models (primary, fixed now)**: Stage 3 Easy 16 dev 10k (S16), Stage 1 Normal 16 dev 20k, Stage 1 Easy 16 dev 20k | final criteria | brief ≤ 4.52M + 0.96M + 2.4M (coded in a later run before any dev episode) |

Checkpoint thresholds use exact fractions; the CP1/CP2 score references are the REF numbers measured at CP0 (written
into `cp0/cp0.json` before any training phase). **Session rule (brief):** self-continue past a checkpoint only when it
passes unambiguously — every condition clears by > 2 % relative, or by ≥ 1 count for integer criteria (Bombs 0 and
fatal outward 0 must simply hold); otherwise stop and wake the supervisor. CP0 is pass/fail (infrastructure).

**Final criteria (brief verbatim; dev 42152–42167; references are the committed E28r numbers: S16 arm mean 6,754.979
(M63); Normal ΣC 29/48, ΣD 94 (M64 parents' eval); Easy 48/48, ΣD 19):**
- Stage 3: SUPPORTED iff ARM arm-mean S16 ≥ **7,430.48** (1.10 × 6,754.979) and ARM S16 > its E28r parent on ≥ 2/3
  lineages; FALSIFIED iff ARM arm-mean S16 ≤ **6,890.08** (1.02×).
- Normal: SUPPORTED iff ARM ΣC_N ≥ **34/48** and ΣD_N ≤ **79.9**; FALSIFIED iff ΣC_N ≤ **29**.
- Guard (required for SUPPORTED): Easy ΣC ≥ 46/48, ΣD ≤ 24, Bombs 0, fatal outward 0.
- **H75 SUPPORTED** iff (Stage 3 or Normal SUPPORTED) and guard; **FALSIFIED** iff both stages FALSIFIED; else
  INDETERMINATE (incl. a stage SUPPORTED with the guard failing). Incomplete → INDETERMINATE. SUPPORTED → auditor
  before it counts (G5 a); a first-ever capability may be a G2 milestone — the supervisor decides.

**Report only:** val-best checkpoint among CP1/CP2/CP3 by val score (training-side selection; its dev eval only if
budget remains, labelled report-only); per-index training return / episode alive per stage; clip factor; entropy; KL to
REF on rollouts; rollout-action = teacher-label share per stage (does the λ_aux 1 anchor cap the gain?); START on V vs
REF (the 6-phase effect). **Mechanism check:** if val rises, is it Stage 3 alive frames, Normal clears, or both; does
the student–teacher agreement fall as it improves (beyond-teacher) or stay pinned?

**Stop / fallback (brief):** CP1 or CP2 miss → stop, commit, wake the supervisor (G6: continue only if first miss with
an improving trend; the supervisor decides). Declining val with scale → the late decline, not budget, is the limiter;
next lever = λ_aux anneal or val-based selection (not briefed). FALSIFIED at 10× → retire "more budget" for this recipe.

**Budget:** ≤ 16M decisions in total (checks incl. the aux restore ≈ 0.98M, CP0 ≤ 1.95M, CP1 ≤ 2.35M, CP2 ≤ 2.80M,
CP3 ≤ 7.88M = 15.96M of worst cases; each later session re-restores its FIFO window by replay, ≈ 0.6M, charged to
the line it serves; validation episodes that end early are charged their actual length, so the expected total is lower;
if a later segment's worst case would take the task past 16M, CP3's report-only V evaluation is cut first), ≤ 4
worker runs, by 2026-12-12 12:00 SGT. Jobs ≤ 6 h, each process < 2 h (m67 job timeout 2 h). This session has 2 cores;
GitHub-hosted fan-out was not used: artifact downloads from GitHub's blob storage are refused by this session's network
allowlist (checked: `gh api …/actions/artifacts/<id>/zip` → blob.core.windows.net refused), so runner outputs could not
be verified and committed from here.

## Checks before the preregistration (`checks/checks.json`, 980,944 decisions, 61 min, 2 cores)

- Pins: m68 / m67 / m61 / m65 sha256 OK. REF (M63 E28r `model.pt`) and START (M68 CONTROL `cp2_model_phase5.pt`) sha256
  OK for all 3 lineages.
- Seed scan: new blocks 104000–104999, 105000–105999, 106000–106999, 107000–107007, 107100–107107, 107200–107203 inside lane A's 104000–109999,
  pairwise disjoint, disjoint from dev / sealed / every used block; 7,065
  evidence files (30,134 seed-keyed integers) → **0 played overlaps, 0
  declarations**; ledger metrics: 0 hits.
- Aux-buffer restore (pipeline precondition, not an experiment): M54 aggregate rebuild 3 × 6 iterations (450,000; 0
  digest mismatches, label mismatches ≤ 0.1 %) and replay of M68 CONTROL's committed phase 0–5 steps logs, 3 × 175,616
  states (48500: 26 episodes, 48600: 25 episodes, 48700: 24 episodes): **every per-step digest equal**, pre-step
  alive / deaths and label-mask validity equal, reported difficulty Easy on Stage 3 / Normal on Stage 1, labels =
  committed v3.1 labels. Per-phase feature / label sha256 in `checks.json`.
- Smoke from the restored state (parent 48500, smoke seeds 47900+, not evidence): index 6 Stage 3 Easy 2,048 and index 7
  Stage 1 Normal 2,048, **Adam restored from M68's phase 5** (lr 1e-4 accepted by torch_ppo), torch seeds
  [9850006, 9850007] (= 100 p + j + 5,000,000), reported difficulty [1] / [2], index-6 aux
  buffer at start = M54 it5[616:25000] (24,384) + M68 CONTROL phases 0–5 (175,616) = 200,000 — exactly the planned FIFO
  window.
- Environment: library 48fb707a… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12;
  validate_rebuilt_sim PASS), torch 2.9.1+cu128 CPU, Python 3.13.18.

## CP0 result (ledger T-20261128-240): **PASS**

REF (E28r children) and START (M68 CONTROL index 5) on V, deterministic, every episode rc 0 (1,143,076 decisions, hard stop 1,950,000; wall 74 min on 2 cores). Determinism re-run of REF 48500 on Stage 3 107000: report, trace, obs and laser rows **identical**.

| model | S3 Easy mean S (8 seeds) | Normal clears | Easy-guard clears | val score | Bombs / fatal outward | decisions |
|---|---|---|---|---|---|---|
| REF 48500 | 7,486.250 (5149, 7273, 5304, 9311, 9037, 9042, 9469, 5305) | 4/8 (15 deaths) | 4/4 (2 deaths) | 11,486.250 | 0 / 0 | 185,132 |
| REF 48600 | 7,176.375 (7372, 8499, 4112, 9728, 8843, 3875, 9695, 5287) | 3/8 (20 deaths) | 4/4 (3 deaths) | 10,176.375 | 0 / 0 | 175,938 |
| REF 48700 | 6,564.875 (8795, 5305, 3995, 4220, 7068, 5427, 8796, 8913) | 6/8 (12 deaths) | 4/4 (2 deaths) | 12,564.875 | 0 / 0 | 197,712 |
| START 48500 | 5,172.375 (2544, 5586, 5595, 6815, 5300, 9039, 2545, 3955) | 4/8 (18 deaths) | 4/4 (2 deaths) | 9,172.375 | 0 / 0 | 173,085 |
| START 48600 | 8,510.875 (9033, 7321, 9328, 9027, 9028, 9040, 10000, 5310) | 5/8 (16 deaths) | 4/4 (4 deaths) | 13,510.875 | 0 / 0 | 207,510 |
| START 48700 | 6,328.375 (5165, 10000, 3861, 8854, 9255, 3887, 5503, 4102) | 6/8 (13 deaths) | 4/4 (4 deaths) | 12,328.375 | 0 / 0 | 198,350 |

**REF arm-mean val score 11,409.1667**; START arm mean 11,670.5417 (report only: START / REF = 1.023, the 6-phase effect on V). Thresholds fixed by CP0 for the next checkpoints: CP1 score ≥ 11,409.1667; S3 floors 5,989.0 / 5,741.1 / 5,251.9; Easy-guard clears ≥ 10 of 12 (REF 12); CP2 score ≥ 11,979.6250 (1.05 × REF) and ≥ 0.97 × ARM at CP1.

**Ledger incident at CP0 (disclosed):** commit `ff5ffeac` appended T-20261128-240 with timestamp 06:32:16Z, earlier
than its parent T-20261128-239 (supervisor, stamped 06:40:00Z — ahead of the real clock), so ledger validation
failed (CI 48244569601 red; the worker's local validate exit status was masked by a pipe). Commit `3b082d03`
restamped that same line with the real clock after 06:40Z (06:40:04Z; content otherwise unchanged plus a limits note),
which validates but edits an existing ledger line, so CI's append-only check failed on that one commit (CI
48245565128 red). History is not rewritten; every later commit appends only. The worker's ledger helper now waits
until the clock is past the parent's timestamp before appending.

## CP1 result (ledger T-20261128-248): **PASS** (unambiguous)

Indices 6–23 trained on all 3 lineages (18 PPO phases each = 24 beyond the E28r children = 2× E28r's PPO budget on top of START's 6), then ARM (index-23 models) on V. Decisions 1,973,648 (training 1,354,752 + val 618,896; hard stop 2,350,000).

| model | S3 Easy mean S (8 seeds) | Normal clears | Easy-guard clears | val score | Bombs / fatal outward | decisions |
|---|---|---|---|---|---|---|
| REF 48500 | 7,486.250 (5149, 7273, 5304, 9311, 9037, 9042, 9469, 5305) | 4/8 (15 deaths) | 4/4 (2 deaths) | 11,486.250 | 0 / 0 | 185,132 |
| REF 48600 | 7,176.375 (7372, 8499, 4112, 9728, 8843, 3875, 9695, 5287) | 3/8 (20 deaths) | 4/4 (3 deaths) | 10,176.375 | 0 / 0 | 175,938 |
| REF 48700 | 6,564.875 (8795, 5305, 3995, 4220, 7068, 5427, 8796, 8913) | 6/8 (12 deaths) | 4/4 (2 deaths) | 12,564.875 | 0 / 0 | 197,712 |
| START 48500 | 5,172.375 (2544, 5586, 5595, 6815, 5300, 9039, 2545, 3955) | 4/8 (18 deaths) | 4/4 (2 deaths) | 9,172.375 | 0 / 0 | 173,085 |
| START 48600 | 8,510.875 (9033, 7321, 9328, 9027, 9028, 9040, 10000, 5310) | 5/8 (16 deaths) | 4/4 (4 deaths) | 13,510.875 | 0 / 0 | 207,510 |
| START 48700 | 6,328.375 (5165, 10000, 3861, 8854, 9255, 3887, 5503, 4102) | 6/8 (13 deaths) | 4/4 (4 deaths) | 12,328.375 | 0 / 0 | 198,350 |
| ARM idx 23 48500 | 7,589.375 (5196, 9079, 5090, 5116, 9031, 9051, 9347, 8805) | 6/8 (12 deaths) | 4/4 (2 deaths) | 13,589.375 | 0 / 0 | 202,421 |
| ARM idx 23 48600 | 8,112.125 (9035, 9048, 5282, 5549, 8958, 9055, 8932, 9038) | 7/8 (14 deaths) | 4/4 (2 deaths) | 15,112.125 | 0 / 0 | 210,177 |
| ARM idx 23 48700 | 8,759.125 (6819, 9283, 9277, 9463, 9284, 8985, 9468, 7494) | 4/8 (16 deaths) | 4/4 (0 deaths) | 12,759.125 | 0 / 0 | 206,298 |

**Conditions:** arm-mean val score **13,820.2083** vs REF 11,409.1667 (ratio 1.2113; ≥ 1.00 → pass); S3 vs 0.80 × REF floors 7,589.38 vs 5,989.0 / 8,112.12 vs 5,741.1 / 8,759.12 vs 5,251.9 (no collapse); Easy-guard clears 12 vs ≥ 10 (pass); Bombs 0, fatal outward 0. Margins: score +21.13 %, S3 vs floors +26.7 % / +41.3 % / +66.8 %, guard +2 count.

**Training (report only):** 48500: 18 phases, 61 episodes on 104000–104060, torch seeds ok True, difficulty ok True; 48600: 18 phases, 67 episodes on 105000–105066, torch seeds ok True, difficulty ok True; 48700: 18 phases, 63 episodes on 106000–106062, torch seeds ok True, difficulty ok True. Per-index entropy, clip factor, KL to REF on rollouts, training-episode alive means and the rollout-action = teacher-label share are in `cp1/cp1.json` → `training.<cand>.report_only`.

**Mechanism check (report only, from `cp1.json`):** the val gain comes from both components — Stage 3 S rose on
all three lineages (1.01 / 1.13 / 1.33 × REF) and Normal clears rose on two (6 vs 4, 7 vs 3; 48700 4 vs 6). START
(index 5) was 1.02 × REF on V, so most of the gain arrived in indices 6–23. The rollout KL to REF keeps growing with
budget (S3 ≈ 0.20 → 0.26–0.41, Normal ≈ 0.32–0.38 → 0.52–0.56) while the rollout-action = teacher-label share stays
≈ 0.47–0.63 (sampled actions; no clear drift away from the teacher yet).

**Session stop:** CP1 passed unambiguously, but the session (12:03 SGT) had used its time budget (~5 h; CP2 needs
≈ 3 h on 2 cores). The resumable state is committed: `m75_arm_of_<p>/cp1_model_phase23.pt` (model + Adam),
`cp1_state_phase23.json` (next episode index in the lineage's block) and every index 6–23 steps / labels log, from which
the next session restores the FIFO window (indices 16–23 = 200,704 states ≥ 200k, so no M54 part is needed) by
digest-checked replay. CP2 thresholds (fixed): val score ≥ 1.05 × REF = **11,979.625** and ≥ 0.97 × ARM at CP1 =
**13,405.602**; no collapse; Easy guard ≥ 10.

**Resume tooling (added after CP1; orchestration only, no criterion touched):** `m75_scale_ppo.py restore --source
m75` replays this task's own committed index ≥ 6 steps logs with the same fail-closed checks as the M68 restore.
Checked in this session against the arrays the training processes stored (`resume_check/resume_check.json`, parent
48500, indices 22 (Stage 3 Easy) and 23 (Stage 1 Normal), 50,176 replay decisions): features X, masks M and labels Y
**byte-identical** for both. The driver's sha256 therefore differs from the preregistered `afda99a5…` only by this
additive mode (diff: the `--source` argument and its branch in `cmd_restore`).


## Run 2 (lane A, supervisor Cycle 49 dispatch, 2026-12-09 17:52 SGT): resume + CP2

**Resume (orchestration only; commit 8b026476, no criterion / threshold / seed block / recipe constant touched).**
`m75_scale_ppo.py resume-prep --cp 2` rebuilt each lineage's work dir from the committed CP1 files: index-23 model +
Adam + state (`cp1_model_phase23.pt` / `cp1_state_phase23.json`, sha256 checked), `phase<i>.Y.npy` for indices 0–23
from the committed labels (M68 CONTROL for 0–5, this task for 6–23; the phase child reads only their lengths outside
the FIFO window), and X / M / Y of the FIFO-window indices **16–23** (200,704 states; the window at the start of index
24 = phase 16 [704:] + 17–23 = 200,000, no M54 part) by digest-checked replay of the committed steps logs
(`restore --source m75`): 3 × 8 phases, **0 digest mismatches**, 602,112 decisions (`cp2/resume_prep.json`,
`cp2/resume_budget.json`). Cross-check: 48500 indices 22 / 23 features / masks / labels sha256 = the committed
`resume_check/` values (fresh simulator build this session, library `8c10fece…`, validate_rebuilt_sim PASS).
The window replay is charged to the CP2 line (prereg budget text) but held to its own hard stop (`RESUME_HARD_STOP`
650,000), because the CP2 hard stop 2,800,000 is written as train + val; the segment's start check now reads
`state_phase23.json` directly (a resumed work dir holds only the last state). Driver sha256 during CP2 `8246ca6a…`
(`cp2/run_meta.json`).

## CP2 result: **PASS** (unambiguous)

Indices 24–47 trained on all 3 lineages (24 PPO phases each; 48 beyond the E28r children = 4 × E28r's PPO budget),
then ARM (index-47 models) on V. Decisions **2,415,198** (training 1,806,336 + val 608,862; hard stop 2,800,000) +
window replay 602,112. 72/72 training processes and 60/60 val episodes rc 0; Adam restored every phase; torch seeds
100 p + j + 5,000,000 every index; difficulty as configured every phase and episode; rollout seeds continue in the
blocks: 104061–104137, 105067–105150, 106063–106143.

| model | S3 Easy mean S (8 seeds) | Normal clears | Easy-guard clears | val score | Bombs / fatal outward |
|---|---|---|---|---|---|
| ARM idx 47 48500 | 8,167.250 (9346, 9258, 7726, 7233, 9275, 5315, 9642, 7543) | 6/8 (14 deaths) | 4/4 (5 deaths) | 14,167.250 | 0 / 0 |
| ARM idx 47 48600 | 6,919.875 (5340, 7070, 7575, 7624, 7541, 5151, 7540, 7518) | 7/8 (13 deaths) | 4/4 (3 deaths) | 13,919.875 | 0 / 0 |
| ARM idx 47 48700 | 8,408.625 (9478, 8411, 8909, 3970, 8911, 9473, 8903, 9214) | 6/8 (10 deaths) | 4/4 (1 death) | 14,408.625 | 0 / 0 |

**Conditions:** arm-mean val score **14,165.25** vs ≥ 1.05 × REF = 11,979.625 (ratio to REF 1.2416; margin
+18.24 %) and vs ≥ 0.97 × ARM at CP1 = 13,405.602 (margin **+5.67 %**); S3 vs 0.80 × REF floors 8,167.25 vs 5,989.0 /
6,919.88 vs 5,741.1 / 8,408.62 vs 5,251.9 (no collapse; margins +36.4 % / +20.5 % / +60.1 %); Easy guard 12 vs ≥ 10
(+2); Bombs 0, fatal outward 0 → **every condition clears by > 2 % / ≥ 1 count → unambiguous pass** (session rule:
continue into CP3).

**Mechanism check (report only):** vs CP1 the arm-mean val score rose 13,820.2 → 14,165.3 (+2.5 %): Normal clears
17 → 19 of 24 (REF 13) and Stage 3 mean S 8,153.5 → 7,831.9 (48500 7,589 → 8,167, 48600 8,112 → 6,920, 48700 8,759 →
8,409; vs REF 1.09 / 0.96 / 1.28 ×). So the CP1 → CP2 gain is Normal clears; Stage 3 on V is flat-to-down (one
lineage, 48600, now below its REF on S3). Rollout KL to REF keeps growing (S3 ≈ 0.22–0.49, Normal ≈ 0.55–0.86 per
index) while the rollout-action = teacher-label share stays ≈ 0.58–0.69 (S3) / 0.50–0.57 (Normal) — no drift away
from the anchor. Per-index values in `cp2/cp2.json` → `training.<cand>.report_only`.

## CP3 code (run 2; committed before any CP3 training phase and before any dev episode)

Coded and committed in run 2 after the CP2 commit; nothing below changes a criterion, threshold, seed block or
recipe constant of the preregistration.

- **Training (indices 48–107)**, one GitHub-hosted runner job per lineage (supervisor Cycle 49, F0′ extended: one
  lineage per job, CPU vendor recorded in `cp3/run_meta_train_<p>_<lo>_<hi>.json`; a job may start from a committed
  checkpoint produced on another vendor — reproducibility is then claimed per job vendor; evaluation claims rest on
  the committed traces). Job = `m75_fanout.py m75-train --parent <p> --from <L> --upto 107` → `resume-prep --cp 3
  --from-index <L>` (digest-checked replay of the committed FIFO-window steps logs, 8 × 25,088 per lineage, own hard
  stop) → `cp3-train` (the M68 CONTROL phase process unchanged; torch seed 100 p + j + 5,000,000; rollout seeds
  continue in the lineage's block) for indices L+1 … 107 as far as its wall limit (4.75 h) allows; the last completed
  index is committed as `cp3_model_phase<j>.pt` + `cp3_state_phase<j>.json` (model + Adam + next episode index) and a
  continuation job resumes from it (`--from <j>`). Runner math env pinned by `fanout/run_job.py`
  (ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT, ONEDNN_MAX_CPU_ISA=SSE41); CP0–CP2 ran locally unpinned.
- **Dev eval (primary, fixed by the prereg) of the index-107 models only** (`cp3-eval`; the dev child refuses any model
  whose sha256 is not a committed `cp3_state_phase107.json`): Stage 3 Easy 42152–42167 (10k cap), Stage 1 Normal
  42152–42167 (20k), Stage 1 Easy 42152–42167 (20k); the V validation child (m54 episode child, deterministic argmax,
  mask on, skills NONE, M56 read-only difficulty observer, difficulty passed explicitly and checked) with the dev seed
  set — for Stage 3 Easy this is M61/M63's dev child (`m54.cmd_episode`, 10k) plus the read-only observer. Outputs in
  `m75_arm_of_<p>/dev_phase107/{s3e,s1n,s1e}/`.
- **Final criteria** (`final_from_dev`, the preregistered `verdict_stage3` / `verdict_normal` / `guard_final` /
  `verdict_h75`): S16 = mean Stage 3 value over the 16 dev seeds (10k truncation counts 10,000) per lineage; Normal
  ΣC / ΣD and Easy ΣC / ΣD summed over the 3 × 16 episodes; Bombs and fatal outward summed over all 144 dev episodes.
- **V on the index-107 models** is report only (`cp3-eval --what v`), run after every lineage's dev eval is merged,
  and only if the task total + the V worst case (960,900) stays ≤ 16M (prereg: "CP3's report-only V evaluation is
  cut first").
- **Budget:** CP3 train + dev + V hard stop 7,878,900 (4,515,840 + 2,402,160 + 960,900; prereg ≤ 7.88M), each job
  holding its own share (train (hi − lo + 1) × 25,088; dev 800,720 per lineage; V 320,300 per lineage); window
  replays `resume_budget_<p>_from<L>.json` (≤ 210,000 per lineage and job) charged to the CP3 line.
- **Retrieval:** each job's evidence changes are committed back under `research/rsi/fanout/results/<job>/<name>/`;
  `m75_fanout.py merge <dir>…` checks the job manifest, rc 0, and that every changed evidence file is still at its job
  base sha256 here, then copies the files into this directory. `cp3-finalize` writes `cp3/cp3.json`.

**CP3 attempt 1 — infrastructure failure (disclosed; nothing merged).** Spec `m75-cp3a-20261209` (6b654e42) → fan-out
run 48307902315 (two-part plan, part 48–77, one lineage per job): all three jobs replayed their FIFO window (indices
40–47, 0 digest mismatches) and then failed in `resume-prep` before any training phase — the summary step read
`cp3/resume_budget.json` instead of the per-lineage `resume_budget_<p>_from47.json` (FileNotFoundError). Charged:
3 × 200,704 = 602,112 replay decisions (the budget files are in `fanout/results/m75-cp3a-20261209/*/evidence/cp3/`);
no rollout seed, training phase or dev episode was used. Fixes (orchestration only, no criterion touched): the summary
reads the job's own budget file; the window replays run in parallel; the two fixed parts are replaced by one job per
lineage that trains 48 → 107 as far as its wall limit allows and commits the last completed index as a resumable
checkpoint (saves the second window replay when a lineage finishes in one job); `cp3-eval` is split into
`--what dev` (primary) and `--what v` (report). **Local pipeline check** of the fixed path on a scratch copy of this
directory (discarded, not merged): `resume-prep` 48700 from 47 (200,704) + `cp3-train` with wall-limit stops for
index 48 and then index 49 (50,176): window at index 48 = phase 40 [704:] + 41–47 = 200,000; rollout seeds continue
at 106144; torch seed 9,870,048 = 100 p + j + 5,000,000; reported difficulty [1]; Adam restored; the partial path
committed checkpoint 49. 250,880 decisions charged. M75 total after attempt 1 + the check: 7,165,154 + 602,112 +
250,880 = 8,018,146.

## CP3 attempt 2 — training (run 3; lane A, supervisor Cycle 52)

Spec `m75-cp3b-20261209` (bfab42e6) → fan-out run 48318051816, one lineage per job, `m75-train --from 47 --upto 107`.
**Retrieval incident (infrastructure, disclosed; no data changed):** each job finished `resume-prep` + `cp3-train`
with rc 0, but the workflow's "Commit outputs back" step failed ("cannot pull with rebase: You have unstaged
changes": the driver also appends to tracked files of the evidence dir in the runner's checkout, which the step did
not set aside). The outputs therefore existed only as the job's uploaded artifact, which this session's network
cannot download. Fix (orchestration only): `.github/workflows/rsi-fanout-rescue.yml` — a push of a rescue spec
(`research/rsi/fanout/rescue/*.json`) downloads the named artifact of the finished run on a GitHub runner, checks its
`SHA256SUMS` and commits it unchanged to the results path the job would have used (rescue run 48369874071 for
train-48500 / train-48600); the fan-out commit-back step now stashes other checkout changes before rebasing (a592c0b7).
The rescued result dirs were then merged with `m75_fanout.py merge` (job manifest, rc 0, base sha256 of every
changed evidence file checked; 740 files).

| Lineage | Runner CPU (pinned math) | resume-prep (window 40–47) | trained | wall | decisions charged |
|---|---|---|---|---|---|
| 48500 | Intel Xeon 6975P-C | 200,704 | 48 → 107 complete | 3.62 h | 1,505,280 |
| 48600 | Intel Xeon 6975P-C | 200,704 | 48 → 107 complete | 3.65 h | 1,505,280 |
| 48700 | AMD EPYC 9V74 | 200,704 | 48 → 107 complete | 3.96 h | 1,505,280 |

48700 was rescued by run 48375624563 (same failure and fix). All three index-107 models are committed
(`cp3_model_phase107.pt` + `cp3_state_phase107.json`); task decisions after CP3 training: **13,136,098** of 16M
(dev-eval worst case 2,402,160 → ≤ 15,538,258; the report-only V evaluation of the index-107 models (960,900) does
not fit and is cut, as preregistered). Dev eval: spec `m75-cp3d-20261210` (48500, 48600; launched before 48700 was
collected) and `m75-cp3e-20261210` (48700); each job evaluates one committed index-107 model.

## CP3 result — dev evaluation (primary) and final verdict: **H75 SUPPORTED**

Dev eval of the three committed index-107 models (108 PPO phases beyond the E28r children; `cp3-eval --what dev`, the
V validation child with the dev seed set, deterministic argmax, mask on, skills NONE, difficulty checked at every
step): spec `m75-cp3d-20261210` (48500, 48600; fan-out run 48371277965) and `m75-cp3e-20261210` (48700; run
48376795100), all three jobs on Intel Xeon 6975P-C with the pinned math env, 21 min each; committed back by the fixed
commit-back step and merged with `m75_fanout.py merge` (manifests, rc 0, base sha256). `cp3-finalize` → `cp3/cp3.json`.

| Lineage (index-107 sha256) | Stage 3 Easy S16 (10k) | E28r parent S16 | S3 deaths | Normal clears / deaths | Easy clears / deaths |
|---|---|---|---|---|---|
| 48500 (57a8e07c…) | **8,920.25** | 6,736.625 | 46 | 12 / 20 | 16 / 8 |
| 48600 (ee5f5890…) | **8,204.625** | 7,302.9375 | 48 | 13 / 19 | 16 / 10 |
| 48700 (29329b3d…) | **8,063.5625** | 6,225.375 | 42 | 16 / 15 | 16 / 5 |

**Final criteria (preregistered, verbatim):**
- Stage 3: ARM arm-mean S16 **8,396.15** ≥ 7,430.48 (= **1.243 × 6,754.979**) and > its E28r parent on **3/3** lineages
  → **SUPPORTED**.
- Normal: ΣC_N **41/48** ≥ 34 and ΣD_N **54** ≤ 79.9 → **SUPPORTED** (E28r parents 29/48, ΣD 94).
- Guard: Easy ΣC **48/48** ≥ 46, ΣD **23** ≤ 24 (the narrowest margin: 1 death), Bombs **0**, fatal outward **0** → pass.
- **H75 SUPPORTED** (both stages SUPPORTED and the guard holds). Training integrity (60 phases per lineage, torch
  seeds 100 p + j + 5,000,000, difficulty reported per phase) and the dev difficulty check: OK. SUPPORTED → auditor
  before it counts (G5 a); a first-ever capability may be a G2 milestone — the supervisor decides.

**Report only.** Learned policy alone (no shield): its Stage 3 S16 (8,396) is below M81's E28r + test-time shield
(9,501 on the same dev seeds, 10k) — different agents (M81 = old-budget policy + shield). 4 / 48 Stage 3 dev episodes
reach the 10k cap (two lineages' runs at 10,000). Rollout KL to REF at indices 100–107 ≈ 0.67–0.84 (CP2 ≈ 0.5) while
the rollout-action = teacher-label share stays ≈ 0.57–0.64 (the anchor does not pin the policy to the teacher).
**V report on the index-107 models** (report only, prereg "cut first" if it could pass 16M): task total after CP3 =
14,688,131, + V worst 960,900 = 15,649,031 ≤ 16M → runs as a separate report-only job (not part of any criterion).

**Decisions CP3** (from the committed budget files): training 3 × 1,505,280 = 4,515,840; dev 518,582 + 507,418 +
526,033 = 1,552,033 (worst 2,402,160); window replays 3 × 200,704 (attempt 2) + 852,992 charged for attempt 1 and the
local pipeline check → CP3 train + dev 6,067,873 ≤ hard stop 7,878,900; **task total 14,688,131 of 16M**.

**V report (report only; run after T-20261128-264/265 were committed; no criterion).** Spec `m75-cp3v-20261210`
(fan-out run 48384951428, 3 jobs, 10–12 min each), merged with manifest checks; `cp3-finalize` re-run → `cp3/cp3.json`
gains `v_report_only.cp3` and the V budget files; its `final` block is byte-for-byte the committed verdict (checked).
Index-107 models on V: val score 12,404.25 / 14,630.875 / 16,207.125 (S3 mean S 6,404.25 / 8,630.875 / 8,207.125;
Normal clears 6 / 6 / 8 of 8; Easy guard 4 / 4 / 4; Bombs 0; fatal outward 0) → arm mean **14,414.08** (CP1 13,820.21,
CP2 14,165.25, REF 11,409.17) → **val-best checkpoint (report only): CP3**. Task decisions after V: **15,305,385** of 16M.
