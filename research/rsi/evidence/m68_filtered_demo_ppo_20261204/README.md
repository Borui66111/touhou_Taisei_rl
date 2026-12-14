# M68 (G6 LONG): filtered teacher-v4 demonstrations → anchored-PPO students (Stage 3 Easy + Stage 1 Normal)

Brief: `claude/taisei-rsi-worker-brief-20261204-b.md` rank 1 (supervisor Cycle 32). M67 was stopped at its CP1
(ledger T-20261128-206, kind pivot: v4 Stage 3 demos died 1.95 times per 20k episode, 33 of 39 deaths beyond the 10k
training / evaluation window). M68 = M67 with a near-death demo filter, preregistered before any training phase.
Driver: `research/rsi/m68_filtered_demo_ppo.py` (thin wrapper around the byte-identical `m67_v4_demo_ppo.py`,
sha256 `1929dd1b…40f8`, which wraps the byte-identical `m61_stage3_ppo.py` `2cadecde…` and `m65_teacher_v4.py`
`93ccb7d1…`). Tests: `research/rsi/test_m68_filtered_demo_ppo.py`.

## Preregistration (ledger T-20261128-207, committed before any CP1b native job and any training phase)

**H68 = H67:** adding teacher-v4 demonstrations to the E28r students' anchored-PPO recipe, as (a) extra aux-CE targets
and (b) rollout start states, raises Stage 3 Easy survival and Stage 1 Normal clears above an otherwise identical
CONTROL, without hurting Stage 1 Easy — with the v4 demo states near v4's own deaths removed.

**Reused from M67 / T-20261128-203 unchanged:** the 40 committed demos (`evidence/m67_v4_demo_ppo_20261204/demos/`)
and their replay checks; `demo_buffer.json` (588,302 states; sha256 X `823a50b8…`, M `bfb3a8da…`, Y `103c2ea4…`);
parents = the three verified E28r children (M63 `e28r_s3ppo_of_{48500,48600,48700}/model.pt`, sha256 vs M63
SHA256SUMS); both arms the m61 recipe (lr 1e-4 fresh Adam, γ 0.999, GAE 0.95, entropy 0.01, λ_aux 1, aux batch 64,
buffer 200k from the lineage's M54 aggregate, critic warm-up 25,088 on Stage 3 + 12 × 25,088 PPO decisions, caps
Stage 3 10k / Stage 1 20k, mask on, skills NONE), phases alternating Stage 3 Easy (even) / Stage 1 Normal (odd),
difficulty passed explicitly and checked at every reset and pre-step state (fail closed); aux labels v3.1 (S3) / v3-m3
(S1); rollout blocks 97000+ (48500) / 90000+ (48600) / 91000+ (48700), identical across arms; torch seeds
100 p + j + 3,000,000; CONTROL = M63/M64 path; ARM aux mix 32 CONTROL-buffer (`default_rng([p, j])`) + 32 v4-demo
states (`default_rng([p, j, 67])`); ARM demo starts with p = 0.5 (`default_rng([p, j, 670])`, u every reset, demo of
the phase's stage uniform), prefix stepped with fixed actions in the training env, charged, no learning, every prefix
post state checked against the demo replay trace; validation seeds Stage 3 Easy 96200–96203 (10k), Stage 1 Normal
96300–96303 (20k); selection phase 5 vs 11 by val S3 mean S + 1,000 × Normal val clears (tie → 11); primary dev
evaluation (CP3) Stage 3 Easy 16 dev 10k (S16), Stage 1 Normal 16 dev 20k, Stage 1 Easy 16 dev 20k (guard). M68
reuses M67's demo, validation and rollout seeds (same task line, no evaluation claim on them); no new seed block.

**The only design change (brief 2026-12-04-b, decided now):**
1. **Stage 3 window:** Stage 3 demo states are used (aux targets and demo-start points) only at decision index
   < 10,000. Demo-start range on Stage 3 = [0, min(len, 10,000) − 300] (= M67's `start_range`).
2. **Death filter (both stages):** for every death decision d of a demo (`cp1/cp1.json` `report_only.death_decisions`,
   from the replay traces) decisions [d − 120, d + 240] (inclusive) are excluded from aux targets and from demo-start
   points. Normal demos have 0 deaths → unchanged.
3. Everything else as M67 (50/50 aux mix, 50 % demo starts, prefix replay without learning, charged as decisions).

Implementation (written now): the ARM's aux factory is M67's `mixed_aux_factory_builder` unchanged, called with a
filtered view of the demo buffer (len = allowed rows; view row i = i-th allowed global row in buffer order; M67's
demo RNG draws 32 of len without replacement). Demo starts: u = rng.random() every reset; on a demo start the demo
index = rng.integers(#demos of the stage) (as M67) and the start = allowed_starts[rng.integers(len(allowed_starts))]
(uniform over the allowed start points of that demo). The allowed rows are recomputed in every ARM process from the
committed M67 files and checked against the sha256 in `cp1b/filtered_buffer.json` (fail closed).
Filter computed from the committed M67 files before this preregistration (`checks/checks.json`, 0 decisions):
Stage 3 below-window states 200,000, kept 197,834 (**98.92 %**; 6 deaths below 10,000 remove 2,166; the 33 late deaths
remove 9,492 states that are beyond the window anyway); Normal 239,681 kept; allowed rows 437,515 (sha256
`cf8dca7b…388d`).

### G6 checkpoints (thresholds fixed now)
| CP | Run | Content | Pass threshold | Budget |
|---|---|---|---|---|
| 1b | 1 | Re-record the demo features with M67's `demo-replay` child on the committed actions (40 demos; replay_check pass, replay trace + report equal to the committed ones); concatenate in the committed order; apply the filter; `cp1b/filtered_buffer.json` + DATASET_CARD with an oracle-fatal sample of **100 filtered Stage 3 + 100 Normal states** (M25_BESTOF_H120 lazy query of the v4 label = M67's card path; 10 demos per stage × 10 pre-step-alive vulnerable allowed states, `random.Random(6868)`) | features sha256 (X, M, Y) = committed buffer; filtered Stage 3 buffer keeps ≥ 85 % of its < 10,000-decision states; oracle-fatal v4 labels **≤ 8/100 on each stage** (fatal = the v4 label dies within the oracle horizon while the state's safe set is non-empty — M67's card rule; all 100 states per stage must be labelled, else FAIL) | ≤ 1.0M |
| 2 | 1 | = M67 CP2: both arms, phase indices 0–5 (warm-up + 6 PPO phases); validation of the 6 children at phase 5 and of the 3 parents on the same val seeds; commit model + Adam state (`cp2_model_phase5.pt` = torch_ppo checkpoint with optimizer) + `cp2.json` | = M67 CP2 verbatim: ARM val score ≥ 1.03 × CONTROL val score (arm means) **or** ARM Normal val clears ≥ CONTROL + 2 (of 12); **and** no lineage collapsed (each child's val Stage 3 mean S ≥ 0.80 × its parent's on the same val seeds) | ≤ 3.5M, run ≤ 3.5 h |
| 3 | 2 | = M67 CP3: phases 6–11, validation at 11, selection (phase 5 vs 11), primary dev evaluation, cards, result | final criteria below | ≤ 4.0M, ≤ 3.5 h |

CP1b FAIL → stop before training, commit, wake the supervisor. CP1b and CP2 run in the same worker session; the CP1b
state + one `kind=measurement` event "M68 CP1b" are committed before any training phase, one "M68 CP2" event at CP2.
If CP2 cannot fit after CP1b (whole native run > 3.5 h), stop after CP1b. **Pipeline precondition for CP2 (not a
threshold):** the filtered ARM smoke chain (M67's smoke: parent 48500, seeds 47900+, Stage 3 Easy warm-up 1,024 +
PPO 1,024 fresh Adam, then Stage 1 Normal 2,048 Adam restored, first episode of each process forced to a demo start)
is identical twice and every demo start / the aux view lies in the allowed sets; the aux-buffer rebuild of the three
lineages (m61 `rebuild`, 6 × 25,000 decisions each, charged to CP2) passes. Infrastructure failures are fixed and
rerun, never counted as evidence.

**Budget:** ≤ 8.5M decisions for M68 (M67 used 3.88M; line total ≤ 12.4M), ≤ 3 worker runs (one spare for a
crash/resume from the last committed checkpoint), ≤ 2 days (by 2026-12-06 17:00 SGT). Jobs ≤ 4 h (G6), every
process ≤ 2 h. This run: CP1b ≤ 1.0M + CP2 ≤ 3.5M (≤ 4.5M). An ARM phase process reserves phase decisions + 60,000
for demo prefixes; the actual prefix decisions are charged.

### Final criteria (verbatim from M67 / T-20261128-203)
- **Stage 3:** SUPPORTED iff ARM arm-mean S16 ≥ 1.10 × CONTROL **and** ≥ 7,430.477 (1.10 × parents' 6,754.979) **and**
  ARM > CONTROL on ≥ 2/3 lineages. FALSIFIED iff ARM ≤ 1.02 × CONTROL or ARM < 6,754.979. Else INDETERMINATE.
- **Normal:** SUPPORTED iff ARM ΣC_N ≥ CONTROL ΣC_N + 5 **and** ≥ 34/48 **and** ARM ΣD_N ≤ 79.9 (0.85 × 94).
  FALSIFIED iff ARM ΣC_N ≤ CONTROL ΣC_N or ≤ 29. Else INDETERMINATE.
- **Guard:** ARM Stage 1 Easy ΣC_E ≥ 45/48 and ΣD_E ≤ 30; Bombs 0; fatal outward 0; difficulty checked every step.
  Guard failure → SUPPORTED becomes INDETERMINATE. Incomplete candidate → INDETERMINATE. A G6 stop → INDETERMINATE
  (or FALSIFIED if the final criteria can no longer be met).
- A SUPPORTED component + no BLOCKING audit → verified improvement (auditor first, G5 a).

**Report-only:** as M67 (Stage 3 at 20k for the selected children; mechanism; learning curves; mask-off; cards), plus
the number of states removed by each filter rule (`cp1b/filtered_buffer.json`).

### Checks before the preregistration (`checks/`)
- `checks.json` (0 decisions): m67 / m61 / m65 sha256 pins OK; parents' sha256 OK; M67 seed audit PASS; filter
  summary above; every demo has a non-empty allowed start set.
- `precheck.json`: pipeline check of the new validation-episode child (m54 episode child + explicit difficulty + M56
  observer) on smoke seeds 47950 (Stage 3 Easy 10k) and 47951 (Stage 1 Normal 20k) with parent 48500 (not validation,
  dev, sealed or training seeds); charged as check decisions.

## CP1b result (run 1, 2026-12-04 09:11–10:05 UTC; ledger "M68 CP1b") — **PASS**

- **Re-record:** 40/40 demos re-simulated with M67's `demo-replay` child on the committed actions: replay_check pass,
  replay trace and report equal to the committed ones, per-demo features sha256 equal, 0 TSKILL3 cache misses
  (`cp1b/rerecord.json`). Concatenated buffer sha256 X / M / Y **= committed** (`demo_buffer.json`), 588,302 states.
- **Filter** (`cp1b/filtered_buffer.json`): Stage 3 below-window states 200,000 → kept 197,834 (**98.92 %** ≥ 85 %);
  removed beyond the window 148,621, by a death window only 2,166, by both rules 9,492; Normal 239,681 kept (0 deaths);
  allowed rows 437,515 (sha256 `cf8dca7b…388d`).
- **Oracle-fatal card** (M25_BESTOF_H120 lazy query of the v4 label; 10 demos × 10 pre-step-alive vulnerable
  allowed states per stage, `random.Random(6868)`; `cp1b/card/`): **Stage 3 8/100** (100 with a non-empty safe set),
  **Normal 6/100** (99 non-empty) → both ≤ 8/100 (Stage 3 exactly at the threshold). DATASET_CARD.json.
- **Pipeline precondition (smoke, `cp1b/smoke.json`):** filtered ARM smoke twice identical (step / train logs, final
  model, demo starts, aux mix); forced demo starts 96019 @ 6,951 (Stage 3) and 96119 @ 5,117 (Normal) lie in the
  allowed sets; aux view length 437,515 in both processes; difficulty [1] / [2].
- **Aux-buffer rebuild** of 48500 / 48600 / 48700 (m61 `rebuild`, 6 × 25,000 each): 0 digest and 0 v3.1 label
  mismatches (charged to CP2: 450,000).
- **Decisions:** CP1b 870,681 (re-record 588,302 + card 250,051 + smoke 32,328) ≤ 1.0M; + rebuild 450,000 (CP2
  budget); checks 16,550. Wall 53.4 min (2 cores). Library `452bac29…` (validate_rebuilt_sim PASS), shim `a8e7beee…`,
  torch 2.9.1+cu128 CPU, Python 3.13.

## CP2 result (run 1, 2026-12-04 10:05–12:15 UTC; ledger "M68 CP2") — **FAIL**

Both arms × 3 lineages trained phase indices 0–5 (36/36 processes rc 0, difficulty [1]/[2] every phase, 0 failed /
0 skipped jobs); validation of the 6 phase-5 children and the 3 parents on Stage 3 Easy 96200–96203 (10k) and Stage 1
Normal 96300–96303 (20k), deterministic, mask on (72/72 episodes; Bombs 0, fatal outward 0, difficulty checked).

| model | S3 val mean S (4 seeds) | Normal val clears / deaths | val score |
|---|---|---|---|
| parent 48500 | 7,647.00 | 4 / 3 | 11,647.00 |
| CONTROL 48500 | 6,178.75 | 4 / 6 | 10,178.75 |
| **ARM 48500** | **3,710.75** | 2 / 9 | 5,710.75 |
| parent 48600 | 7,497.25 | 1 / 9 | 8,497.25 |
| CONTROL 48600 | 8,198.25 | 1 / 11 | 9,198.25 |
| ARM 48600 | 6,977.50 | 0 / 12 | 6,977.50 |
| parent 48700 | 6,237.00 | 4 / 5 | 10,237.00 |
| CONTROL 48700 | 8,309.50 | 4 / 4 | 12,309.50 |
| ARM 48700 | 6,167.75 | 4 / 5 | 10,167.75 |

**CP2 gate (= M67 CP2, preregistered):** ARM arm-mean val score 7,618.67 vs CONTROL 10,562.17 → ratio **0.721**
(needs ≥ 1.03); ARM Normal val clears **6 vs CONTROL 9** (needs ≥ 11) → signal FAIL; collapse check: **ARM 48500**
S3 3,710.75 < 0.80 × parent 7,647.00 = 6,117.6 → **collapsed** (all other children ≥ 0.80 × parent). **CP2 FAIL.**

Report only: ARM below CONTROL on all 3 lineages (val score, Stage 3 val S; Normal clears 2/0/4 vs 4/1/4). CONTROL
vs parents on Stage 3 val: 0.81 / 1.09 / 1.33. ARM demo starts per phase (0–5): 48500 4/2/5/5/0/1, 48600 6/0/0/2/3/3,
48700 7/2/0/0/1/0; prefix decisions 100,114 / 87,556 / 44,516 (232,186 in total, charged); each ARM aux minibatch
32 + 32 (demo rows from the 437,515-row filtered view). Throughput: CONTROL S3 82–95 / Normal 165–189 decisions/s,
ARM S3 52–98 / Normal 101–187 (prefix included in wall).

**Decisions:** CP2 2,374,439 (aux rebuild 450,000 + training 1,285,882 incl. prefixes 232,186 + validation 638,557)
≤ 3.5M. M68 so far 3,261,670 (checks 16,550 + CP1b 870,681 + CP2 2,374,439) of 8.5M. Whole native run 09:11–12:15
UTC = 3.06 h (≤ 3.5 h; CP2 2.15 h). Driver unchanged since the preregistration (2b1c1d60).

**Resumable state:** per candidate `cp2_model_phase5.pt` (torch_ppo checkpoint: model + Adam state) +
`cp2_state_phase5.json` (model sha256, next episode index), `phases.jsonl`, `train.jsonl`, step logs (`steps/`, with
digests), labels, `demo_starts/`, `aux_mix/`, `m68_filter/`, difficulty and torch-seed logs, `val_phase5/`;
parents' validation in `parent_<p>/val/`. Phase aux buffers (work dir) are rebuilt by replaying the committed step logs
+ demo-start logs if the task continues.

**By G6 / the brief:** a checkpoint miss with a declining signal (ARM 0.72 × CONTROL, one lineage collapsed) → the
supervisor reviews; the brief's fallback after a failed/stopped M68 is v4 relabel at student hits (k ≤ 60).

`python3 research/rsi/m68_filtered_demo_ppo.py recompute research/rsi/evidence/m68_filtered_demo_ppo_20261204` →
`filter_reproduced, cp1b_reproduced (pass), cp2_reproduced (pass false)`, 0 manifest mismatches.
