# M109 — Stage 5/6 exposure training (lane B, LONG, run 1 of ≤ 2)

Brief: `claude/taisei-rsi-worker-brief-20261211-e.md`, task M109 (rank 2, lane B; supervisor Cycle 68).
Driver: `research/rsi/m109_stage_exposure.py` — a thin wrapper over the pinned `m106_learned_bomb.py` (69ec8777… @
4b9ab3fc, never edited). Through it, the pinned M90 / M87 / M75 / M68 / M67 / M61 phase process runs, along with `tti_shield_bomb.py`
c3c14a5b…, `tti_shield_ext.py` 4690b012… and `m98_shield_bomb.py` f40ef906…; m106 checks the pins of all three.
Tests: `research/rsi/test_m109_stage_exposure.py` (12).

## Preregistration (M109 preregistration; written before any counted episode)

**H109:** continuing the M87 shield-distillation recipe with Stage 5 and Stage 6 Easy training phases makes the
learned-only policy survive Stages 5–6 markedly longer than the same recipe at the same budget trained on Stages 1/3
only, without losing Stage 1/3.

**Design (one variable: the phase stage schedule).**
- Parent per lineage (48500 / 48600 / 48700) = the M87 ARM index-71 chain state (`m90.index71` gate: file == state ==
  manifest). The FIFO window of indices 64–71 is restored by `m90.prepare`, as in M106: a digest-checked replay of M87
  ARM's committed steps logs, using the recipe schedule.
- **ARM-S56** trains indices 72–89 on **M106's CONTROL stack byte for byte**, through `m106.install106('ctrl', …)`:
  - every rollout decision goes through S30F, i.e. `tti_shield_ext.shield_action_ext(h = 30, fallback = True)` inside
    the pinned BombGuard / Bomb env with `BombState(enabled = False)`;
  - the policy's movement is sampled first, the shield's action is executed and stored with its log-probability;
  - the aux movement label is the shield's action on overrides;
  - skill is forced NONE;
  - the rest of the M87 ARM recipe is unchanged: lr 1e-4 with the saved Adam, γ .999, GAE .95, entropy .01, movement
    aux CE λ 1 / batch 64 / FIFO 200k, wall mask on, torch seed 100 p + j + offset.

  **The only change is the stage of phase j for j = 72..89: j mod 4 = 0 → Stage 5 Easy, 1 → Stage 1 Normal, 2 →
  Stage 6 Easy, 3 → Stage 3 Easy.** Phases 72–80 are S5, S1, S6, S3, S5, S1, S6, S3, S5; phases 72–89 contain S5 × 5,
  S1 × 5, S6 × 4 and S3 × 4. Implementation: constants only.
  - `m75.stage_of` and `m61.STAGE_OF_PHASE` are unchanged for j ≤ 71.
  - Stage 5/6 training cap = the recipe's Stage 3 cap of 10,000; difficulty Easy (`m61.TRAIN_CAP` / `m67.STAGE_DIFF`
    entries 5 / 6 added).
  - Stage 5/6 aux movement labels come from the recipe's non-Stage-3 teacher path (`m61.teacher_label`: v3-m3) and
    are replaced by the S30F action on overrides, exactly as on Stage 1.
  - The stage and difficulty are checked natively at every reset and pre-step state by M67's
    `install_difficulty_check`, which fails closed.
- **CONTROL** = M106's committed CONTROL checkpoints: same parent, same stack, same index budget, recipe schedule
  S3 Easy (even) / S1 Normal (odd). They are read-only and gated with `m106.committed_model`: file == state == the M106
  runner manifest.

  | lineage | index 80 (`cp1_model_phase80.pt`) | index 89 (`cp2_model_phase89.pt`) |
  |---|---|---|
  | 48600 | `90ad9edd376efabf…` | `2f72be1c280e9489…` |
  | 48700 | `d937e6c8b09a9066…` | `91e4844726219a4a…` |
  | 48500 | `ca3c3681a43df803…` | `30485423be9bd590…` |

  48500 was committed by lane A's run 48755084613 (c0c57f7d) just before this preregistration. Rollout seeds differ from CONTROL's (lane B
  block vs M106's lane-A block); that is unavoidable without crossing lanes.
- **Seeds (lane B, scanned free):**
  - Rollouts: 127000–127199 (48500), 127200–127399 (48600), 127400–127599 (48700); the episode counter restarts at 0.
  - Validation (each played by all 3 lineages, both arms): S5 Easy 127800–127807, S6 Easy 127850–127857, S3 Easy
    127900–127907, S1 Easy 127950–127953.
  - Pipeline (checks only, never counted): 127990–127999.
  - 127600–127999 is never a rollout seed. Dev 42152–42167 only in CP2. Sealed seeds never.
- **Evaluation (both arms, learned-only):** M87 CP2's dev child (`m87.cmd_dev_episode`):
  - m54 episode child = `torch_ppo.evaluate`: deterministic argmax, wall mask on, no shield, skills forced NONE;
  - M56 difficulty observer, M106's read-only val observer (S30F reason per decision, report only), and a new read-only
    stage observer (`State.stage_id` at every reset and pre-step state == the configured stage, fail closed);
  - caps: 30,000 on Stage 5/6, 20,000 on Stage 1/3;
  - value = cap if cleared, else alive frames. Means are over all episodes of an arm (equal counts per lineage).

| CP | When | Content | Pass |
|---|---|---|---|
| 1 | index 80 | val × 3 lineages, learned-only, ARM-S56-80 vs CONTROL-80 | S5+S6 30k mean (48 eps/arm) ≥ **1.30×** CONTROL AND S3 Easy 20k mean ≥ 0.95× CONTROL AND S1 Easy ≥ 11/12. Unambiguous (self-continue) iff ≥ 1.40×, S3 ≥ 0.98×, S1 Easy 12/12; otherwise a pass stops for the supervisor |
| 2 | index 89 | dev 42152–42167 × 3, learned-only, ARM-S56-89 vs CONTROL-89: S5 + S6 30k, S3 Easy 20k, S1 Normal + Easy 20k | — |

**SUPPORTED** iff CP2 S5+S6 learned-only 30k mean ≥ 1.30× CONTROL-89 AND S3 Easy ≥ 0.95× CONTROL-89 AND S1 Normal
≥ 40/48 AND S1 Easy ≥ 46/48 AND Bombs 0. **FALSIFIED** iff CP1 ratio < 1.10 or CP2 ratio < 1.10. Else INDETERMINATE.

A CP1 FAIL with a ratio ≥ 1.10 is INDETERMINATE (final; no CP2). (Criteria verbatim from the brief; `cp1_rule` /
`cp2_rule`, tested.)

- **CP2 queue:** the primary entries (criteria) run first: ARM-S56 S5 / S6 / S3 Easy / S1 Normal / S1 Easy and
  CONTROL S5 / S6 / S3 Easy. The report entries are cut first: CONTROL S1 Normal / S1 Easy.
- **BOMB-COMBO S5/S6 dev report:** the brief's report-only line (ARM-S56-89 + S30F + pinned M98 Bomb rule on S5/S6 dev
  30k) is **not** part of this run's specs. It may be added later as a separate report-only job by an addendum, inside
  the remaining budget; it never enters a criterion.

**Execution (GitHub-hosted runners, M80 fan-out, pinned math env, CPU recorded; one job per lineage):**
- `m109-cp1-20261211`, one job per lineage:
  1. window restore;
  2. chain 72→89;
  3. at index 80, the ARM-S56 model is validated on the 28 val seeds on spare slots;
  4. indices 81–89 train in the same job (the FIFO window is not committed, as M90 / M106), and the index-89 model is
     saved.
- `m109-ctrl-20261211`: CONTROL-80 validation (28 episodes per lineage), launched after the CP1 ARM spec.
- `m109-cp2-20261211`: dev, only after an M109 CP1 measurement event records an unambiguous pass
  (`cp2_gate`, fail closed).

**Budget:** ≤ 8M decisions, hard stop 9.6M; ≤ 2 worker runs; jobs ≤ 5.5 h. Hard-stop lines:

| Line | Hard stop | Breakdown |
|---|---|---|
| Checks | 400,000 | — |
| CP1 ARM jobs | 3 × 1,300,000 | window 200,704 + training 18 × 25,088 = 451,584; validation worst 720,420, realistic ≈ 0.2M |
| CP1 CONTROL jobs | 3 × 450,000 | — |
| CP2 jobs | 3 × 1,300,000 | report cut first |
| **Total worst case** | **9,550,000 ≤ 9.6M** | — |

**Stops:**
- G6: two misses, a flat signal, or > 20 % over budget.
- CP1 FAIL → FALSIFIED / INDETERMINATE per the rule → END and wake.
- CP1 pass that is not unambiguous → stop and wake.
- Infra failure → stop and wake.

**Fallback (brief):** if FALSIFIED, Stage 5/6 deaths are not a training-exposure problem at this budget → report the
death anatomy; the supervisor re-plans.

**Report (mechanism):**
- per-stage alive gain;
- deaths by fatal-transition class;
- override rate (S30F, training) per phase and stage;
- stay / action-change shares (no freeze);
- S5/S6 share of training decisions.

## Step 0 / checks (before the preregistration; local, 2 cores; all PASS)

All results are in `checks/checks.json`. Charged 364,205 decisions (conservative: worst-case charges of a first
attempt's 3 evaluation episodes). Played ≈ 264,458 decisions: window 200,704 + 2 identity phases (50,176) + 2 smoke
phases (2,048) + 3 episodes (11,530).

**Environment:**
- simulator library sha256 c90aa9ad… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12; validate_rebuilt_sim PASS);
- torch 2.9.1 CPU, Python 3.13.18;
- the runners' pinned math env (ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT, ONEDNN_MAX_CPU_ISA=SSE41).

**Pins and gates:**
- m106 c0d4cc3b… at the time of the checks (and through it m90 9ec04264…, tti_shield_bomb c3c14a5b…, tti_shield_ext 4690b012…, m98 f40ef906…)
  are equal to their pins.
- PARENT index-71 gates pass 3/3 (4b7aa00d… / 257040a5… / 7cd7c4cc…).
- CONTROL gates pass for 48600 / 48700 (sha256 in the table above). 48500 was not committed yet at checks time; it
  was committed by lane A after the checks (c0c57f7d) and its gate passes (ca3c3681… / 30485423…).
- m61 seed audit OK: blocks 127000–127199 / 127200–127399 / 127400–127599, with forbidden ranges including M106's
  136750–136999 and M109's 127600–127999.
- Schedule from index 64: 3,1,3,1,3,1,3,1 | 5,1,6,3,5,1,6,3,5,1,6,3,5,1,6,3,5,1. TRAIN_CAP {1: 20k, 3: 10k, 5: 10k,
  6: 10k}; STAGE_DIFF {1: Normal, 3: Easy, 5: Easy, 6: Easy}.

**Seed scan of 127000–127999:** free. It covered 18,101 evidence + 14,508 runner-results files (0 played overlaps,
ledger seed keys 0) and the ledger text (0 hits).

**Window restore of 48600** (indices 64–71, M87 ARM's committed steps logs): digest-equal, 200,704 decisions.

**Identity of the training child:** with the schedule and rollout blocks bound to M106's (`--identity106`), index 72
of 48600 through the M109 wrapper reproduces **M106 CONTROL's committed phase 72 exactly**:
- steps log identical: 25,088 rows, games 136250–136252;
- labels npz identical;
- S30F skill rows identical;
- phase summary identical.

Disclosed:
- A first attempt without the runners' pinned math env diverged at decision 17,086, where one sampled action differed
  (CPU float dispatch, as M80 F0). The rerun with the pinned env (which the runners always use) is exact.
- This check replays M106's committed lane-A training rollouts (seeds 136250–136252). It is a replay of committed
  training data, never counted.

**Smoke phases:** one per new stage, 1,024 decisions, index 72 from the restored 48600 window, M106 CONTROL stack.
- Stage 5 and Stage 6 both: stage reported at the reset and at all 1,024 pre-step states (M67's native difficulty /
  stage check), difficulty [1]; every steps-log row has the right stage; S30F rows consistent (`ok`, 0 row / label
  mismatches); labels mask-valid 100 %; skill 0 everywhere.
- Override rate (alive): Stage 5 10.8 %, Stage 6 6.0 %.

Disclosed: the smoke phases use m61's own smoke path and smoke block 47900–47999, as M106's checks did, because
torch_ppo requires a smoke `game_seed_base` in 47000–47999. m61's parser restricts `--smoke-stage` to {1, 3}, so the
M109 child widens that argparse choice in-process for stages 5 / 6. This is checks only; the training path does not
use `--smoke-stage`.

**Identity of the evaluation child:** M106 CONTROL index-80 of 48600, forced, on M106's committed val episode s3e
136800 (a lane-A val seed, replayed, never counted). It reproduces M106's committed episode exactly: report, every
action and the M106 observer rows (7,018 frames).

**Pipeline (parent, learned-only, never counted):**
- Stage 5 127990 (30k cap): 1,765 frames, game over; stage [5] at the reset and every state; difficulty [1].
- Stage 6 127991: 2,747 frames, game over; stage [6]; difficulty [1].

**Death anatomy (report; spent M105 S5 / S6 CP1 episodes, `checks/anatomy_m105.json`):**
- Policy alone (M75-107, NONE): median alive Stage 5 1,692 / Stage 6 3,083 frames. Fatal transitions: S5 72 =
  bullet-only 49, both 8, laser 3, neither 12; S6 72 = bullet-only 56, both 8, laser 1, neither 7.
- With BOMB-COMBO: median S5 13,103 / S6 18,990. S5 life losses 79: 41 outside a boss, boss phase 3 16, phase 5 9.
  S6 fatal transitions are mostly bullet-only (64 of 73).
- So most policy-alone deaths on Stages 5/6 are plain bullet hits early in the stage. The shield in the training
  rollouts covers them: overrides 6–11 % on the smoke phases.

**Other disclosures:**
- As in M87 / M106, `widen_request_block` passes torch_ppo a requested-seed block (lo, lo + 999) for its request check
  only: for 48600 / 48700 the requested values reach 128199 / 128399. Those values are never played. m61's SpyEnv
  plays `episode_seed(block, n)` inside the 200-seed lineage block and fails closed outside it.
- The pin on m106_learned_bomb.py is lane A's live driver. Lane A changed it once after these checks, at 4b9ab3fc
  (c0d4cc3b… → 69ec8777…). The change is additive and touches only `cmd_val_episode` / `_episode` / `_blocks` /
  `cp1_compute` (an M56 difficulty-stamp fix for Hard). None of these are used by M109. Every function M109 calls —
  `bind`, `apply106`, `install106`, `cmd_restore`, `install_val_observer`, `parent_model`, `committed_model` — is
  byte-identical. M109 pins 69ec8777…; any further change makes M109's children refuse to run (fail closed).
