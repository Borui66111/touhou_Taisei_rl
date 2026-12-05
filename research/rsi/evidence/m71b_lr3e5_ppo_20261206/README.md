# M71b (G6 LONG): smaller PPO steps — lr 3e-5 in the M68 CONTROL anchored-PPO recipe

Brief: `claude/taisei-rsi-worker-brief-20261205-b.md` section M71b, carried over unchanged by
`claude/taisei-rsi-worker-brief-20261206.md` rank 2 (supervisor Cycle 41 dispatch, 2026-12-06 ~01:57 SGT). Driver:
`research/rsi/m71b_lr3e5_ppo.py` (thin wrapper around the byte-identical `m68_filtered_demo_ppo.py` `7211568b…`, which
wraps the byte-identical `m67_v4_demo_ppo.py` `1929dd1b…`, `m61_stage3_ppo.py` `2cadecde…` and `m65_teacher_v4.py`
`93ccb7d1…`). Tests: `research/rsi/test_m71b_lr3e5_ppo.py`. Background: M71 (T-20261128-217) found that the recipe
already trains at lr 1e-4; the 0.5 grad-norm clip binds on every minibatch but Adam is ~scale-invariant, so the
per-parameter step is set by lr (supervisor pivot T-20261128-218).

## Preregistration (ledger T-20261128-228, committed before any training-block or validation episode)

**H71b (brief):** the late-phase declines (M61, M64, M68 / M70 CONTROL lineages below 0.80 × parent on S3 val) come
from Adam steps that are too large; Adam's step ≈ lr because the clip only rescales the gradient. Lowering lr from
1e-4 to **3e-5** (one change) gives higher Stage 3 validation and no collapse.

**Design.**
- **ARM** = M68's CONTROL recipe exactly (T-20261128-207): parents = the three verified E28r children (M63
  `e28r_s3ppo_of_{48500,48600,48700}/model.pt`, sha256 vs M63 SHA256SUMS); M68's CONTROL phase process unchanged
  (`m67.cmd_phase_child --arm ctrl` → `m61.cmd_phase`): critic warm-up 25,088 (Stage 3) + phase indices 0–5 alternating
  Stage 3 Easy (even) / Stage 1 Normal (odd), 25,088 PPO decisions each, caps 10k / 20k, difficulty passed explicitly
  and checked at every reset and pre-step state (fail closed), mask on, skills NONE, γ 0.999, GAE 0.95, entropy 0.01,
  λ_aux 1, aux batch 64, aux buffer 200k FIFO from the lineage's rebuilt M54 aggregate + rollout states with v3.1
  (S3) / v3-m3 (S1) labels, rollout blocks **97000+ (48500) / 90000+ (48600) / 91000+ (48700)** (M68's, the same
  block per lineage as CONTROL), torch seeds 100 p + j + 3,000,000, aux RNG `default_rng([p, j])`. No demo starts, no
  v4 demos.
- **The one change:** `m61.LR = 3e-5` inside every ARM phase process (`m61.cmd_phase` passes `learning_rate=LR` to
  `torch_ppo.train`). Phase 0 builds a **fresh Adam** (the recipe's `init_optimizer=False`; the parents' saved Adam
  state is not restored), so it is created at lr 3e-5; phases 1–5 restore the previous phase's Adam
  (`init_optimizer=True`) and `torch_ppo` fails closed unless the stored lr equals `learning_rate` (3e-5). The brief's
  case "the parents' Adam states hold lr 1e-4 … load the moments and set the param-group lr to 3e-5" therefore never
  arises in this recipe: no checkpoint at 1e-4 is ever restored (stated here as the brief asks). `torch_ppo.py` is
  not edited; `max_grad_norm` and every other constant unchanged.
- **Fail-closed lr check** (supervisor's dispatch note): after every ARM phase the orchestrator reads the saved
  checkpoint's Adam `param_groups`; every group's lr must equal 3e-5 (and the file's sha256 must equal
  `state_phase<j>.json`), else the chain stops before its next phase / validation. The six per-phase checkpoints
  (model + Adam) are committed as `m71b_arm_of_<p>/cp1_model_phase<j>.pt`, the records as `adam_lr/phase<j>.json`.
- **CONTROL** = M68's committed phase-5 CONTROL children (`m68_ctrl_of_<p>/cp2_model_phase5.pt`, sha256 `478200d4…` /
  `e907fad6…` / `d139dfc3…` as M68 `cp2.json`), **not retrained**; their committed validation: val score 10,178.75 /
  9,198.25 / 12,309.5 (arm mean **10,562.1667**), Normal val clears 4 / 1 / 4 (9), Stage 3 val S 6,178.75 / 8,198.25 /
  8,309.5. Parents' committed Stage 3 val S: **7,647 / 7,497.25 / 6,237**.
- **Validation** = M68's CP2 validation child unchanged (`m68.val_job` → `m68 val-episode`: m54 episode child,
  deterministic argmax, mask on, skills NONE, explicit difficulty + M56 observer): Stage 3 Easy **96200–96203** (10k),
  Stage 1 Normal **96300–96303** (20k). Val score = Stage 3 mean S + 1,000 × Normal clears (`m67.val_score`).
- **Seeds (scan, `checks/checks.json` `seed_scan`):** no new block — ARM plays only M68's rollout blocks and M67/M68's
  validation seeds (training side; no evaluation claim on them). The scan checks they are disjoint from dev
  42152–42167 and sealed 43000–43099 and from every other used block (`m67.seed_audit`) and that no committed evidence
  outside the M67/M68/M69 task line stores a seed inside them. CP2 uses the 16 dev seeds 42152–42167 only. Sealed
  seeds are never used.

**Mechanism check (report only):** per phase, mean |Δθ| per update ARM (from the committed per-phase checkpoints) vs
CONTROL (committed: parent → phase 0 via M69's phase-0 model, byte-identical to M68 CONTROL phase 0 (M69 CP1), and
phase 0 → phase 5 aggregated, since M68 committed no intermediate CONTROL checkpoints); clip telemetry; training-episode
alive means per phase, both arms (committed `train.jsonl`).

### G6 checkpoints (thresholds fixed now, from the brief)
| CP | Run | Content | Pass threshold | Budget |
|---|---|---|---|---|
| 1 | 1 | This preregistration → ARM phases 0–5 (3 chains) + validation of the 3 ARM phase-5 children with M68's CP2 code on 96200–96203 / 96300–96303 | (ARM arm-mean val score **≥ 1.03 × CONTROL arm mean 10,562.1667 = 10,879.0317**, or ARM Normal val clears **≥ 11/12**) **and** no ARM lineage with Stage 3 val mean S **< 0.80 × its parent** (7,647 / 7,497.25 / 6,237 → floors 6,117.6 / 5,997.8 / 4,989.6) | ≤ 1.8M incl. the aux rebuild |
| 2 | 1 or 2 | Dev eval ARM + CONTROL: S3 Easy 16 dev 10k + S1 Normal 16 dev 20k; ARM S1 Easy 16 dev 20k (guard); deterministic, mask on, difficulty checked every step | final criteria below | ≤ 1.7M |

Threshold note (written before any data): the brief writes "≥ 10,879.0 = 1.03 × 10,562.17"; the rule applied is the
multiplicative one, 1.03 × 10,562.1667 = 10,879.0317. Arm-mean val scores are multiples of 1/12, so the only value on
which the two readings differ is exactly 10,879.0, which counts as **below** the threshold.

CP1 FAIL → stop, commit, wake the supervisor (brief fallback: PPO step size is not the Stage 3 limiter; retire with
M61/M63; next candidate laser-motion TTI). One `kind=measurement` event "M71b CP1"; model + Adam committed (resumable).
Any failed / missing phase or validation episode (infrastructure) → fixed and rerun, never counted as evidence; an
incomplete CP1 is not a PASS.

**CP2 budget note (written now, before CP1):** from M68's validation throughput (638,557 decisions for 72 episodes,
≈ 7k per Stage 3 10k episode and ≈ 10.7k per Normal 20k episode) the CP2 eval needs ≈ 6 × 16 × (7k + 10.7k) ≈ 1.7M for
ARM + CONTROL, plus the ARM Stage 1 Easy guard ≈ 3 × 16 × ~18k ≈ 0.9M, i.e. **≈ 2.6M, above the brief's 1.7M CP2 line
and, with CP1 (≈ 1.35M), above the 3.5M total.** The hard stops stay as briefed (CP2 1.7M, total 3.5M); they are not
relaxed here. If CP1 passes, this run stops after CP1 and the supervisor decides the CP2 budget (or scope) before any
dev episode; the CP2 code (M69's final criteria, `verdict_stage3` / `verdict_normal` / `guard_ok` in the driver,
tested) is then wired, with no change to the criteria below.

### Final criteria (verbatim: M69's, T-20261128-211)
- **Stage 3:** SUPPORTED iff ARM arm-mean S16 ≥ 1.10 × CONTROL **and** ≥ 7,430.477 **and** ARM > CONTROL on ≥ 2/3
  lineages. FALSIFIED iff ARM ≤ 1.02 × CONTROL or ARM < 6,754.979. Else INDETERMINATE.
- **Normal:** SUPPORTED iff ARM ΣC_N ≥ CONTROL ΣC_N + 5 **and** ≥ 34/48 **and** ARM ΣD_N ≤ 79.9. FALSIFIED iff ARM
  ΣC_N ≤ CONTROL ΣC_N or ≤ 29. Else INDETERMINATE.
- **Guard:** ARM Stage 1 Easy ΣC_E ≥ 45/48 and ΣD_E ≤ 30; Bombs 0; fatal outward 0. Guard failure → SUPPORTED becomes
  INDETERMINATE. Incomplete candidate → INDETERMINATE. A G6 stop → INDETERMINATE (or FALSIFIED if the final criteria
  can no longer be met).
- A SUPPORTED component + no BLOCKING audit → verified improvement (auditor first, G5 a). No checkpoint promotion.

**Budget:** ≤ 3.5M decisions for M71b (CP1 line ≤ 1.8M incl. checks and the aux rebuild; CP2 ≤ 1.7M), ≤ 2 worker
runs, by 2026-12-07 08:00 SGT. Jobs ≤ 4 h, every process ≤ 2 h, whole native run ≤ 3.5 h (no training phase starts
after the CP1 wall limit). Projection for CP1: checks ≈ 454k (rebuild 450,000 + smoke 4,096) + training 526,848 +
validation ≤ 360,360 ≈ 1.34M; ≈ 1.5 h native on 2 cores.

### Checks before the preregistration (`checks/checks.json`)
Pins (m68 / m67 / m61 / m65), parents' sha256, M68 CONTROL children's sha256 and committed reference numbers, the seed
scan above, the aux-buffer rebuild of 48500 / 48600 / 48700 (`m61 rebuild`, 6 × 25,000 each, 0 digest mismatches —
pipeline precondition, charged to the CP1 line) and a 2-process pipeline smoke (parent 48500, smoke seeds 47900+:
Stage 3 Easy 2,048 incl. 1,024 warm-up with a fresh Adam at lr 3e-5, then Stage 1 Normal 2,048 restoring it; the
checkpoint lr checked after each). No training-block, validation, dev or sealed seed is played before this event.

Checks run (disclosed): the first `checks` pass (18:02–18:28 UTC: rebuild 450,000 + smoke 4,096, both pass, Adam lr
3e-5 in both smoke checkpoints, step 128 → 256 across the restore) reported `pass: false` only because its seed scan
counted 46 integers in M70's and M72's own seed-scan / forbidden-block listings (`checks/checks.json` of those tasks,
which list the M67/M68 blocks as *used*) as overlaps. The scan was refined before this preregistration to split
block declarations from played seeds (`evidence_scan`, tested); the rerun of `checks` reused the rebuild and smoke
(no new native decisions) and passed: 0 played overlaps in 6,222 evidence files, 46 declarations (M70 / M72 only).

## CP1 result (run 1, 2026-12-05 18:29–19:31 UTC; ledger "M71b CP1") — **FAIL** → stopped per the preregistration

ARM phases 0–5 on 3 chains (18/18 phase processes rc 0; difficulty [1]/[2] every phase; Adam fresh in phase 0 and
restored in phases 1–5), then validation of the 3 ARM phase-5 children with M68's CP2 child (24/24 episodes rc 0;
Bombs 0, fatal outward 0, difficulty checked). **Adam lr check: every param_group lr = 3e-5 in all 18 committed
checkpoints** (`m71b_arm_of_<p>/adam_lr/phase<j>.json`; Adam step 3,136 after phase 0 = 98 updates × 32 minibatches,
incl. the critic warm-up). Driver unchanged since the preregistration (`da11dc55…`).

| model | S3 val mean S (96200–96203) | Normal val clears / deaths (96300–96303) | val score |
|---|---|---|---|
| parent 48500 (M68, committed) | 7,647.00 | 4 / 3 | 11,647.00 |
| CONTROL 48500 (M68, committed) | 6,178.75 | 4 / 6 | 10,178.75 |
| **ARM 48500 (lr 3e-5)** | **7,106.75** | 4 / 5 | 11,106.75 |
| parent 48600 | 7,497.25 | 1 / 9 | 8,497.25 |
| CONTROL 48600 | 8,198.25 | 1 / 11 | 9,198.25 |
| **ARM 48600** | **8,999.50** | 1 / 9 | 9,999.50 |
| parent 48700 | 6,237.00 | 4 / 5 | 10,237.00 |
| CONTROL 48700 | 8,309.50 | 4 / 4 | 12,309.50 |
| **ARM 48700** | **7,109.25** | 2 / 6 | 9,109.25 |

**CP1 gate (preregistered):** ARM arm-mean val score **10,071.83** vs threshold 1.03 × 10,562.17 = 10,879.03 → ratio
**0.954**; ARM Normal val clears **7 / 12** (needs ≥ 11; CONTROL 9) → **no signal**; collapse: none (ARM S3 7,106.75 /
8,999.5 / 7,109.25 ≥ floors 6,117.6 / 5,997.8 / 4,989.6). **CP1 FAIL.** No CP2 / dev episode run.

Report only: ARM Stage 3 val arm mean 7,738.5 vs CONTROL 7,562.2 (1.02×; ARM higher on 48500 and 48600, lower on
48700) and vs parents 7,127.1 (0.93 / 1.20 / 1.14 × parent); the miss comes from Normal clears (ARM 4 / 1 / 2 vs
CONTROL 4 / 1 / 4) — 48700 lost 2 Normal clears. Normal val deaths ARM 20 vs CONTROL 21.

**Mechanism (report only, `cp1/cp1.json` `mechanism_report_only`):** the 0.5 clip still binds on 100 % of PPO
minibatches in every ARM phase. Mean |Δθ| (all parameters) parent → phase 5: ARM **≈ 58.7–60.0 × 1e-4** vs CONTROL
**≈ 129–132 × 1e-4** (0.45–0.46×); per update over phases 1–5: ARM ≈ 19.6–20.0 × 1e-6 vs CONTROL ≈ 44.6–45.9 × 1e-6
(0.44×); phase 0 (parent → phase 0, 98 updates): ARM ≈ 24–25 × 1e-4 vs CONTROL ≈ 55–56 × 1e-4 (CONTROL phase 0 = M69's
committed byte-identical phase-0 model). So the ARM's steps are ~0.45× CONTROL's (lr ratio 0.30) — the step size did
drop as intended. ARM per-phase |Δθ| is flat after phase 1 (≈ 15–16 × 1e-4 per phase). Training-episode alive means per
phase (ARM / CONTROL, 2–9 episodes each) are in `cp1.json`; no systematic difference across phases.

**Decisions:** checks 454,096 (aux rebuild 450,000 + smoke 4,096) + CP1 run 747,056 (training 526,848 + validation
220,208) = **CP1 line 1,201,152** ≤ 1.8M. M71b total **1,201,152** of 3.5M; worker runs 1 of ≤ 2. Native run
18:02–19:31 UTC (1.5 h ≤ 3.5 h; CP1 62 min), 2 cores, every process < 12 min. No infrastructure failures in CP1.

**Environment:** library `8d3cb761…` (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim PASS
6/6 checks), shim `a8e7beee…`, torch 2.9.1+cu128 CPU, Python 3.13.18.

**Resumable state:** per chain `cp1_model_phase0..5.pt` (torch_ppo checkpoint: model + Adam), `cp1_state_phase5.json`,
`phases.jsonl`, `train.jsonl`, step logs, labels, telemetry, torch-seed and difficulty logs, `val_phase5/`.

**By the brief:** CP1 FAIL → PPO step size is not the Stage 3 limiter at this budget; retire with M61/M63; next
candidate laser-motion TTI (supervisor's decision).

`python3 research/rsi/m71b_lr3e5_ppo.py recompute research/rsi/evidence/m71b_lr3e5_ppo_20261206` → `cp1_reproduced`,
`adam_lr_reproduced`, 0 manifest mismatches.
