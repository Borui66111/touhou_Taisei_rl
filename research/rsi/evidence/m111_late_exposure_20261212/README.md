# M111 — late-stage exposure v2 on ARM-B-89 (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261211-f.md`, task M111 (rank 1, lane B; supervisor Cycle 69). LONG, run 1 of ≤ 2.
Driver `research/rsi/m111_late_exposure.py` (tests `test_m111_late_exposure.py`).

## Preregistration (written before any counted episode)

**H111:** continuing ARM-B-89 with Stage 5/6 Easy phases in place of HALF of its Stage 1 Normal phases (S3 share
unchanged at 1/2) lifts learned-only Stage 5/6 survival ≥ 1.30× without losing Stage 3 Easy.

**Design.**
- One arm **ARM-L**, indices 90–107, per lineage 48500 / 48600 / 48700.
- Parent = **M106 ARM-B index-89** chain state per lineage:
  `fanout/results/m106-cp1-20261211/cp1-<lin>/m106_bomb_of_<lin>/cp2_model_phase89.pt` (model + Adam), gated
  file == state == M106 runner manifest; read only. sha256: 48500 `a64701f3…`, 48600 `49891ff2…`,
  48700 `e1cdcdd7…`.
- Recipe = M106 ARM-B byte for byte (`m106.install106('bomb', …)`): S30F rollouts through BombGuard with the M98 rule
  ON (executed by the pinned Bomb env), aux movement label = S30F action on overrides, skill head unforced (native
  mask), executed skill = the rule's (1 on rule-Bomb decisions) stored with its log-probability, skill aux CE λ 1 on 64
  uniform + 8 label-1 states from the arm's own labelled decisions (FIFO 200k), M87 ARM recipe otherwise (lr 1e-4 with
  the saved Adam, γ .999, GAE .95, entropy .01, movement aux CE λ 1 / batch 64 / FIFO 200k, wall mask on).
- **One change:** phase stage schedule of indices 90..107, `j mod 6`: 0 S3 Easy, 1 S5 Easy, 2 S1 Normal, 3 S3 Easy,
  4 S6 Easy, 5 S3 Easy (18 phases: S3E 9, S1N 3, S5E 3, S6E 3). S5/S6 training cap 10k (as M109), Easy; their aux
  movement labels = the recipe's non-Stage-3 teacher path (v3-m3) replaced by the S30F action on overrides (as M109).
- FIFO windows at the start of index 90 = ARM-B's own indices 82..89 (movement and skill aux; 82 from row 704),
  rebuilt by a digest-checked replay of ARM-B's committed steps logs with the committed Bomb-env steps as executed
  input; labels from the committed files. Episode counter restarts at 0 in the M111 block. Index 90..107 trained in
  one runner job per lineage.
- **Reference = ARM-B-89 frozen** (the committed model), evaluated here on the same val / dev seeds.
- Report-only matched-budget reference: lane A's M110 CONT-98/-107 if committed in time (never a criterion).

**Evaluation (both models):** LEARNED-ONLY = M87 CP2's dev child (deterministic argmax, wall mask on, M56 difficulty
observer) with the skill head unforced (native-masked argmax, stock-masked), no shield, no rule; M106's read-only val
observer (report) and M109's read-only stage observer (fail closed); cap 30,000 on Stage 5 / 6 (clear = cap), 20,000 on
Stage 1 / 3; value = cap if cleared else alive frames.

**Seeds (lane B 128000–128999; scanned free before this preregistration):**
- rollouts 48500 128000–128199, 48600 128200–128399, 48700 128400–128599 (torch request block widened to lo..lo+999
  by M87's orchestration fix; never played outside the 200-seed block);
- val S5 Easy 128800–128807, S6 Easy 128850–128857 (30k), S3 Easy 128900–128907, S1 Easy 128950–128953 (20k), each
  × 3 lineages; pipeline 128990–128999 (checks only, never counted);
- dev 42152–42167 only in CP2; sealed 43000–43099 never; lane A's 137000–137999 never.

**Checkpoints and criteria (brief 2026-12-11-f, verbatim):**

| CP | When | Content | Pass |
|---|---|---|---|
| 1 | index 98 | val × 3 lineages, ARM-L-98 vs ARM-B-89 | S5+S6 30k mean (48 eps/arm) ≥ **1.25×** AND S3 Easy ≥ 0.95× AND S1 Easy ≥ 11/12. Unambiguous iff ≥ 1.35×, ≥ 0.98×, 12/12; otherwise a pass stops for the supervisor |
| 2 | index 107 | dev 42152–42167 × 3, ARM-L-107 vs ARM-B-89: S5 + S6 30k, S3 Easy 20k, S1 Normal + Easy 20k | — |

- Means are pooled over the episodes of all three lineages (S5+S6: 48 per model at CP1, 96 at CP2; S3: 24 / 48).
- **SUPPORTED** iff CP2 S5+S6 30k mean ≥ 1.30× ARM-B-89 AND S3 Easy dev ≥ 0.95× ARM-B-89 AND S1 Normal ≥ 42/48
  AND S1 Easy ≥ 46/48 (ARM-L-107).
- **FALSIFIED** iff CP1 ratio < 1.10 or CP2 ratio < 1.10. Else INDETERMINATE.
- A CP1 non-pass (ratio ≥ 1.10) stops the task for the supervisor (G6 rule 3); without a supervisor addendum it is
  INDETERMINATE (final). CP2 runs only after a ledger CP1 measurement event with `cp1_unambiguous: true`.
- Bombs are allowed (learned). Report learned Bombs per stage, skill requests (incl. requests within 30 decisions
  before a life loss), confirmed share.
- **Mechanism (report):** per-stage alive gain; deaths by fatal-transition class; learned Bombs before S5/S6 deaths
  (30-step window); stay / action-change shares (no freeze); S30F override rate and rule Bombs in S5/S6 training.

**Budget:** ≤ 8M decisions, hard stop 9.6M (checks 650k + CP1 3 × 1.5M + CP2 3 × 1.45M = 9.5M worst); ≤ 2 worker
runs; jobs ≤ 5.5 h (wall limit inside the job). Expected: checks ≈ 0.5M, CP1 ≈ 3 × (0.65M train + ≈ 0.4M val),
CP2 ≈ 3 × 1.1M.

**Execution:** GitHub-hosted runners (M80 fan-out, pinned math env, CPU recorded). CP1 job per lineage: window restore →
ARM-B-89 val on spare slots → chain 90..107 (index-98 model saved and validated in-job; index-107 model saved for CP2,
evaluated only after an unambiguous CP1 event). CP2 job per lineage: ARM-L-107 on all 5 dev blocks, ARM-B-89 on S5 /
S6 / S3 dev (ARM-B-89's S1 Normal / Easy dev results are M106's committed CP2: 47/48, 48/48).

## Step 0 / checks (before the preregistration; local, 2 cores; all PASS)

All results are in `checks/checks.json`. **504,848 decisions** (charged = played): window restores 401,408 (16 phases),
identity phases 50,176, smoke phases 32,768 (incl. a first 2 × 4,096 attempt, below), evaluation episodes 20,496.

**Environment:** simulator library sha256 52b4d1af… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12;
validate_rebuilt_sim PASS); torch 2.9.1 CPU, Python 3.13.18; the runners' pinned math env
(ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT, ONEDNN_MAX_CPU_ISA=SSE41).

**Pins and gates:**
- m106_learned_bomb.py **2e6ad936…** (the committed successor of 69ec8777: lane A's CP2 commit 4a3a75ef only added CP2
  report fields; M106 pins m90 9ec04264…, tti_shield_bomb c3c14a5b…, tti_shield_ext 4690b012…, m98 f40ef906…, all
  equal); m109_stage_exposure.py c3e08e47… (only its stage observer and smoke-argparse widening are used). None edited.
- ARM-B gates (file == state == M106 runner manifest) pass 6/6: index 80 85b23407… / e62eb3f0… / 97c9c460…; index 89
  a64701f3… / 49891ff2… / e1cdcdd7… (48500 / 48600 / 48700).
- m61 seed audit OK: blocks 128000–128199 / 128200–128399 / 128400–128599, forbidden ranges include dev, sealed,
  M106's 136750–136999 and M111's 128600–128999.
- Schedule from index 90: 3,5,1,3,6,3 ×3. TRAIN_CAP {1: 20k, 3: 10k, 5: 10k, 6: 10k}; STAGE_DIFF {1: Normal, 3: Easy,
  5: Easy, 6: Easy}.

**Seed scan of 128000–128999:** free — 18,149 evidence + 17,705 runner-results files, 0 played overlaps, ledger seed
keys 0. Ledger text: one 6-digit hit, T-20261128-226 `ta_alive: 128108` (an alive-frame count, not a seed).

**Window restore (lineage 48600):** at index 89 (ARM-B 82..89) and at index 80 (73..80), all 16 phases digest-equal at
every step (401,408 decisions), with the committed Bomb-env steps as executed input (82: 2, 84: 2, 86: 4, 89: 1 rule
Bombs); committed v3.1 / skill labels equal to the steps logs; native skill masks equal to the committed masks at
every row.

**Resume identity (training child).** No M106 index 90 exists, so the identity is shown one step earlier with the same
code path: from ARM-B 48600's committed index-80 state (model + Adam, window 73..80 replayed, skill labels 72..80, M106's
schedule and blocks bound back with `--identity`), indices **81 and 82 reproduce M106's committed phases exactly**:
steps logs (25,088 rows each; games 136277–136279 / 136280–136282), labels npz, S30F + skill rows, Bomb-env records
(82: 2 rule Bombs, labelled 1 exactly there), skill summaries (FIFO parts 73(704)..80 / 74(704)..81, positives), torch
seeds, episode counters, aux-buffer parts. Index 82's rollouts are sampled from the index-81 model, so they verify the
index-81 update (PPO + movement aux + skill aux).
- Disclosed: checkpoint files embed the EnvConfig library / resource paths, so the trained model file's sha256 cannot
  equal M106's runner file (first check attempt compared it and failed for that reason; replaced by the index-82
  rollout identity above, before any preregistration).

**Smoke phases (index 90 from the index-89 window, M111 schedule, S5 / S6 Easy, m61 smoke block 47900–47999):** stage
reported at the reset and every pre-step state, difficulty [1], S30F + skill rows consistent (`ok`), skill head
unforced, skill FIFO 82(704)..89 with 9 positives. 12,288 decisions each (a first 4,096-decision attempt: same, 0 rule
Bombs): S5 override rate 6.4 %, 11 fallbacks (predicted t_new 17–30 frames), 3 life losses; S6 7.3 %, 1 fallback
(t_new 22), 1 life loss. **The M98 rule fired 0 times** (it needs a fallback with t_new ≤ 10), so the S5/S6 label check
(labels = 1 exactly on confirmed rule Bombs, never on dead-state requests) is vacuously true here. Disclosed: the label
path is stage-independent and is verified exactly on identity index 82 and the 8 restored window phases; CP1 adds
the same label check over every training phase (`rule_bomb_labels_ok`, integrity). Expected consequence: S5/S6
phases add few skill positives (as M105 found for the fixed rule on Stage 6).

**Identity of the evaluation child:** ARM-B 48600 index 80, unforced, on M106's committed val episode s3e 136800 (a
lane-A val seed, replayed, never counted): report, every (movement, skill) action and the M106 observer rows identical
(7,022 frames).

**Pipeline (ARM-B-89 48600, learned-only, never counted):** S5 128990 (30k cap): 3,815 frames, game over, 2 learned
Bombs; stage [5] at the reset and every state; difficulty [1]. S6 128991: 9,659 frames, game over; stage [6].

## CP1 result (index 98, val × 3 lineages, learned-only) — **CP1 MISS → stop for the supervisor**

Fan-out run **48820954561** (spec `m111-cp1-20261212` @ 97509272): 48500 Intel Xeon 8573C 103 min, 48600 AMD EPYC
9V74 107 min, 48700 AMD EPYC 7763 142 min; rc 0 all; windows digest-equal; chains 90→107 complete 3/3; every
validation episode on the configured stage and difficulty at every state; training rows ok in all 54 phases; rule-Bomb
labels = confirmed rule Bombs in every phase, 0 dead-state labels (`rule_bomb_labels_ok`). Collected with manifests;
`m111_late_exposure.py cp1-compute` → `cp1/cp1.json`.

| | ARM-L-98 | ARM-B-89 | ratio | bar (pass / unambiguous) |
|---|---|---|---|---|
| **S5+S6 30k mean (48 eps)** | **7,142.10** | 4,695.40 | **1.521×** | ≥ 1.25 / ≥ 1.35 ✔ |
| **S3 Easy 20k mean (24)** | **13,795.58** | 14,664.17 | **0.941×** | ≥ 0.95 ✘ |
| **S1 Easy clears** | **12/12** | 12/12 | — | ≥ 11 / 12 ✔ |

→ **CP1 non-pass** (S3 Easy 0.941 < 0.95); the S5+S6 ratio is ≥ 1.10, so not FALSIFIED. Per the preregistration the
task stops here for the supervisor (G6 rule 3): INDETERMINATE (final) unless a supervisor addendum continues it. No dev
episode was run. Index 99..107 were trained in-job (ARM-L-107 models committed, never evaluated).

**Per lineage (mean value; ARM-L vs ARM-B-89):**

| lineage | S5 | S6 | S3 Easy | S1 Easy clears |
|---|---|---|---|---|
| 48500 | 5,364 vs 2,723 | 7,539 vs 4,899 | 12,007 vs 14,620 (0.82×) | 4/4 vs 4/4 |
| 48600 | 6,106 vs 1,898 | 10,036 vs 5,628 | 16,750 vs 15,611 (1.07×) | 4/4 vs 4/4 |
| 48700 | 4,734 vs 5,046 | 9,074 vs 7,979 | 12,629 vs 13,762 (0.92×) | 4/4 vs 4/4 |

**Report (mechanism):**
- Per stage, pooled: S5 5,401.5 vs 3,222.2 (1.68×), S6 8,882.7 vs 6,168.6 (1.44×); no S5/S6 clears (30k cap); S3 Easy
  clears 6/24 vs 6/24; S1 Easy 12/12 vs 12/12.
- Learned Bombs (all natively confirmed: requests = Bombs used in every block): ARM-L S5 62, S6 69, S3 56, S1E 2;
  ARM-B-89 S5 30, S6 25, S3 45, S1E 1. No learned Bomb within the 30 decisions before any life loss in either model.
- Deaths by fatal-transition class (ARM-L vs ARM-B-89): S5 bullet-only 37 vs 50, laser+bullet 21 vs 17, laser-only 11
  vs 7; S6 bullet-only 47 vs 50, both 22 vs 8, laser-only 9 vs 3; S3 laser-proximate 7 vs 1 (both 3 vs 2).
- Stay share / action-change: S5 0.567 / 0.297 vs 0.660 / 0.234; S6 0.783 / 0.150 vs 0.815 / 0.115; S3 0.714 / 0.174 vs
  0.705 / 0.172 (no freeze).
- Training (54 phases, 3 lineages): S30F override rate (alive) S5 7.4 %, S6 5.9 %, S3 2.7 %, S1N 1.6 %; confirmed rule
  Bombs S5 37 (9 phases), S6 16 (9), S3 45 (27), S1N 0 (9) — the M98 rule does fire on S5/S6 in full phases (the 12k
  smoke phases had 0).
- Reading: the late-stage exposure works for S5/S6 (1.52×, 2/3 lineages strongly; 48700 S5 slightly down) but Stage 3
  Easy dips 6 % pooled (48500 −18 %, 48700 −8 %, 48600 +7 %) despite the unchanged S3 share; S3 clears are equal.

**Decisions:** checks 504,848 + CP1 jobs 3,488,030 (window 3 × 200,704, training 3 × 451,584, validation of both
models) = **3,992,878** of 8M.

## Amendment A (supervisor Cycle 72, brief `claude/taisei-rsi-worker-brief-20261212.md` rank 2) — written before any dev episode

Quoted from the brief: *"M111 — Amendment A (supervisor decision, G6 rule 3: first miss, main signal strong, guard miss
within noise). First commit: one `experiment_plan` event "M111 Amendment A" (parent = current last; cites M111, prereg
T-20261128-356 and CP1 T-20261128-357) quoting this section, committed BEFORE any dev episode. The CP2 gate may accept
CP1 T-357 + this event (pure function + test, as M92 Amendment B). CP2 exactly as preregistered: dev 42152–42167 × 3
lineages, ARM-L-107 (committed, unevaluated) vs ARM-B-89: S5 + S6 Easy 30k, S3 Easy 20k, S1 Normal + Easy 20k;
learned-only as CP1. Criteria unchanged: SUPPORTED iff CP2 S5+S6 30k mean ≥ 1.30× ARM-B-89 AND S3 Easy dev ≥ 0.95×
ARM-B-89 AND S1 Normal ≥ 42/48 AND S1 Easy ≥ 46/48; FALSIFIED iff CP2 ratio < 1.10; else INDETERMINATE. Report clears
per stage (genuine checks), learned Bombs per stage, and — report only — lane A's M110 CONT-107 dev S3 Easy if committed
by then (matched-budget drift reference; never a criterion)."* Budget (brief): CP2 ≤ 3.6M, hard stop 4.2M; M111 total
≤ 8M unchanged.

**Implementation (no change to criteria, models, seeds, children or queue):**
- `m111_late_exposure.cp2_gate` (pure, tested in `test_cp2_gate_amendment_a`): returns the CP1 event id if it is an
  unambiguous pass (unchanged path) **or** if an M111 CP1 measurement event is followed in the ledger by an
  `experiment_plan` whose intervention starts with "M111 Amendment A" and that cites it (parent_ids or metrics.cites).
  Every dev episode child and the CP2 runner entry check this gate.
- CP2 per-job hard stop **1,400,000** (= 4.2M / 3; `CP2_JOB_HARD_STOP_A`, the runner refuses more), down from the
  preregistered 1,450,000. Projection from CP1 / M106 CP2 frame means: per job ARM-L 16 × (S5 ≈ 5.4k + S6 ≈ 8.9k + S3 ≈
  13.8k + S1N ≈ 12k + S1E ≈ 12k) ≈ 0.83M + ARM-B-89 16 × (3.2k + 6.2k + 14.7k) ≈ 0.39M ≈ 1.22M → ≈ 3.7M total.
  Queue order unchanged (ARM-L S5, S6, S3, S1N, S1E, then ARM-B-89 S5, S6, S3); an episode cut by the hard stop makes
  CP2 INCOMPLETE (no verdict), never a silent substitution.
- Genuine-clear check (report): S1 / S3 clears as the val / dev child records them (`cleared` from M87's dev child, with
  the M109 stage observer fail-closed); S5 / S6 clear = native clear before the 30k cap, reported per episode.
- Report only: lane A's M110 CONT-107 dev S3 Easy, if committed when CP2 is computed.

## CP2 under Amendment A — **INCOMPLETE (infra failure), stopped for the supervisor; no verdict**

Spec `m111-cp2-20261212` @ a6c1fdd9 → fan-out run **48863058470** (per-job hard stop 1,400,000):
- **cp2-48500: lost** — GitHub annotation "The hosted runner lost communication with the server" at 21:01Z, 64 min into
  "Run the job" (started 20:05Z); no outputs uploaded or committed. Charged at its hard stop 1,400,000 (actual
  unknown).
- cp2-48600 (Intel 6975P-C, 58.6 min): 128/128 episodes, rc 0, nothing cut, 1,119,193 decisions.
- cp2-48700 (72.8 min): 128/128 episodes, rc 0, nothing cut, 1,187,232 decisions.
- `cp2-compute` needs all three lineages (criteria pool 48 episodes per block), so **no CP2 verdict is computed**.
  A rerun of lineage 48500 (≈ 1.2M decisions) would take CP2 above the Amendment-A hard stop of 4.2M when the lost job
  is charged at its stop (or ≈ 4.65M at an estimated 1.15M), so it is left to the supervisor.

**Report only (two lineages, 48600 + 48700; no criterion, no verdict)** — `cp2/cp2_partial_report_only.json`:

| | ARM-L-107 | ARM-B-89 | ratio |
|---|---|---|---|
| S5 Easy 30k mean (32 eps) | 5,640 | 2,874 | |
| S6 Easy 30k mean (32) | 7,592 | 5,191 | |
| S5+S6 (64) | 6,616 | 4,033 | **1.64×** |
| S3 Easy 20k mean (32) | 13,423 | 13,142 | **1.02×** |
| S1 Normal / Easy clears | 32/32, 32/32 | — | |

Per lineage (S5 / S6 / S3E; ARM-L vs ARM-B-89): 48600 7,189 / 5,312 / 13,766 vs 2,020 / 4,257 / 13,214; 48700
4,091 / 9,873 / 13,080 vs 3,728 / 6,126 / 13,070. Clears: S3E 5/32 vs 6/32; no S5/S6 clear. Learned Bombs (native):
ARM-L S5 61, S6 73, S3E 73, S1N 6, S1E 2; ARM-B-89 S5 25, S6 43, S3E 57. Lane A's M110 CONT-107 was not committed.

**Decisions:** CP2 charged 3,706,425 (2,306,425 played and committed + 1,400,000 charged for the lost job) → M111
total charged 7,699,303 of 8M.

## Amendment A2 (supervisor Cycle 73, brief `claude/taisei-rsi-worker-brief-20261212-b.md` rank 2) — written before the rerun

Quoted from the brief: *"M111 — Amendment A2 (supervisor decision: infra failure, G6 rule 2 resume). First commit: one
`experiment_plan` event "M111 Amendment A2" (cites M111, T-356, T-357, Amendment A T-358) quoting this section, BEFORE
the rerun. One spec with **only cp2-48500**, byte-identical job definition to m111-cp2-20261212 (same models, children,
queue, per-job stop 1.4M). The lost job stays charged at 1.4M; the rerun is charged as played. M111 total ≤ 9.6M (hard
stop; ≈ 7.70M + ≤ 1.4M). `cp2-compute` over the three lineages (48500 rerun + committed 48600/48700) with **criteria
unchanged** (Amendment A). Write CP2 measurement + result event. If the rerun is lost again: record **H111
INDETERMINATE (infra)**, no third attempt."*

**Implementation (no code change):** spec file `research/rsi/fanout/jobs/m111-cp2-20261212-a2.json` with the same
`job_id` (`m111-cp2-20261212`), entry, timeout, label_procs and the byte-identical matrix entry `cp2-48500`
(`m111-cp2 --parent 48500 --hard-stop 1400000`); only the spec's file name and `note` differ. The runner commits its
outputs to `fanout/results/m111-cp2-20261212/cp2-48500/` (empty since the loss), so the unchanged `cp2-compute` pools
the rerun with the committed 48600 / 48700 outputs. The 48500 dev episodes of the lost job were never committed or
seen. Budget: M111 charged so far 7,699,303 (incl. 1,400,000 for the lost job) + rerun ≤ 1,400,000 ≤ 9.6M.

## CP2 under Amendments A + A2 — **H111 SUPPORTED (final; review_required — auditor before it counts)**

Rerun spec `m111-cp2-20261212-a2.json` @ ec710be9 → fan-out run **48884992116**: cp2-48500 (AMD EPYC 9V45, 57.8 min),
128/128 episodes rc 0, nothing cut, **1,263,628 decisions**, manifest checked. Pooled with the committed 48600 (Intel
6975P-C, run 48863058470) and 48700 (AMD EPYC 9V74) outputs by the unchanged `cp2-compute` → `cp2/cp2.json`
(integrity: difficulty and stage as configured at every state).

| Criterion (unchanged) | ARM-L-107 | ARM-B-89 | Result |
|---|---|---|---|
| S5+S6 Easy 30k dev mean (96 vs 96 eps) | 7,274.55 | 4,199.78 | **1.732×** ≥ 1.30 ✔ |
| S3 Easy 20k dev mean (48) | 13,946.79 | 13,576.00 | **1.027×** ≥ 0.95 ✔ |
| S1 Normal clears | **48/48** | — | ≥ 42 ✔ |
| S1 Easy clears | **48/48** | — | ≥ 46 ✔ |

→ **SUPPORTED** (FALSIFIED would need S5+S6 < 1.10). ARM-B-89's S3 Easy dev mean reproduces M106's committed CP2
value 13,576.00 exactly (same model, same seeds).

Report: per stage S5 5,757.2 vs 2,801.8 (2.05×), S6 8,791.9 vs 5,597.8 (1.57×). Per lineage S5 / S6 / S3E (ARM-L vs
ARM-B-89): 48500 5,992 / 11,192 / 14,994 vs 2,658 / 6,410 / 14,444 (S5+S6 1.90×); 48600 7,189 / 5,312 / 13,766 vs
2,020 / 4,257 / 13,214 (1.99×); 48700 4,091 / 9,873 / 13,080 vs 3,728 / 6,126 / 13,070 (1.42×). Clears: S3E 12/48 vs
10/48; no S5 / S6 clear. Learned Bombs (natively executed): ARM-L S5 88, S6 126, S3E 118, S1N 9, S1E 2; ARM-B-89 S5 39,
S6 59, S3E 94. Deaths ARM-L S5 155 / S6 144 / S3E 126 vs 144 / 144 / 128.

**Decisions:** rerun 1,263,628 (charged as played) → CP2 charged 4,970,053 (3,570,053 played + 1,400,000 for the lost
job) → **M111 total charged 8,962,931** (≤ 9.6M hard stop of Amendment A2). `cp2-compute` reproduces cp2.json from the
committed runner outputs.
