# M90 — scale × shield distillation (G6 LONG, lane B)

Brief `claude/taisei-rsi-worker-brief-20261210-c.md`, task M90 (rank 2, lane B; supervisor Cycle 55). Dispatched by
the supervisor (Cycle 55, 2026-12-10 07:1x SGT). Driver `research/rsi/m90_scale_distill.py`, tests
`research/rsi/test_m90_scale_distill.py`.

## Preregistration (written before any training phase, validation or dev episode of M90)

**H90 (brief, verbatim):** continuing the shield-distillation recipe (M87 ARM: shielded rollouts + shield action as aux
label on overrides; everything else the M75/M87 recipe) from M87 ARM index-71 to index 107 gives a better learned-only
agent than M75-107 (same index-47 ancestors, same 107 PPO indices, 60 phases without distillation).

**Design.**
- **Parent** per lineage (48500 / 48600 / 48700) = M87 ARM's committed index-71 chain state
  `research/rsi/fanout/results/m87-cp1b-20261210/cp1-<p>/m87_shield_of_<p>/cp1_model_phase71.pt` (model + Adam),
  read only and sha256-gated (file = `cp1_state_phase71.json` = runner manifest line; all 3 checked in `checks/`).
- **FIFO window at index 72** restored exactly: `phase<i>.Y.npy` of indices 0–47 from M75's committed labels and of
  48–63 from M87 ARM's committed labels (sizes only); X / M / Y of the window indices **64–71** by digest-checked replay
  of M87 ARM's committed steps logs (M75's `restore` code unchanged, its source rebound to the M87 ARM chain; every
  per-step digest equal, labels = the steps log's `v31` = the committed labels npz, fail closed). The window holds no
  M54 state (M54 dropped, as M75 CP2/CP3 and M87).
- **One arm**, indices **72–107** (36 phases) per lineage: the M87 ARM phase process **unchanged**
  (`m87_shield_distill.py` sha256 `285a086b…` pinned and called through `m87.cmd_phase --arm shield`; its own pins of
  `m75_scale_ppo.py` `934813a3…` and `tti_shield.py` `1ceaa6d4…` stay in force): every rollout movement action is
  passed through `tti_shield.shield_action` (h* = 30) on the policy's own forward input; on an override the shield
  action is executed and stored with its log-probability under the policy, and is the decision's aux label; all other
  labels v3.1 (Stage 3) / v3-m3 (Stage 1); lr 1e-4 with the saved Adam restored, γ .999, GAE .95, entropy .01, aux CE
  λ 1, aux batch 64, FIFO 200k, wall mask on, skills NONE; Stage 3 Easy (10k training cap) on even and Stage 1 Normal
  on odd indices; torch seed of index j = 100 p + j + 8,700,000 (M87's formula). Only changes: **rollout seeds** =
  lane-B blocks **121000–121299 (48500), 121300–121599 (48600), 121600–121899 (48700)**, episode counter restarted
  at 0 (the index-71 state is rewritten with `next_episode_index` 0); torch_ppo's request check gets the block widened
  to 1,000 seeds exactly as M87's `widen_request_block` (played seeds stay in the 300-seed block, enforced by m61's
  SpyEnv).
- **Comparator** = M75's committed index-107 models (`evidence/m75_scale_ppo_20261209/m75_arm_of_<p>/
  cp3_model_phase107.pt`, sha256-gated against `cp3_state_phase107.json`), policy only.
- **Execution:** GitHub-hosted runners (M80 fan-out; pinned math env; CPU recorded per job): spec
  `m90-train-20261210`, **one job per lineage** = window replay → indices 72 → 107 in one chain (one window replay
  in total, as in the brief's cost estimate); at index 89 the model + state are committed (`cp1_model_phase89.pt`)
  and its V validation runs in the same job on the spare cores while the chain continues; index 107 is committed as
  `cp2_model_phase107.pt`. If a job reaches its wall limit (4.9 h) first, the last completed index is committed as a
  resumable checkpoint (`resume_model_phase<j>.pt`). Training of indices 90–107 therefore runs before the CP1 verdict
  is known (saves a second 0.6M window replay); **no index-90–107 model is evaluated unless CP1 passes**, and if CP1
  fails those models are recorded as unused. A job may start from a parent trained on another CPU vendor (as M75
  CP3); reproducibility is claimed per job vendor.

**Seeds.** Rollouts 121000–121899 (block 121000–121999 scanned before this preregistration: 0 played overlaps in
10,559 evidence files + 4,062 fan-out result files, 0 ledger metric hits, 0 ledger text hits — `checks/checks.json`).
Validation (policy only, val only) = M87's V: Stage 3 Easy 10k **119200–119207**, Stage 1 Normal 20k
**119300–119307**, Stage 1 Easy 20k guard **119400–119403**. Dev 42152–42167 only in CP2. Never 104000–109999 /
130000–139999 (lane A); sealed 43000–43099 never. Local checks used the M61 smoke block (47xxx).

### Checkpoints and criteria (brief verbatim; readings fixed here before any data)

| CP | Content | Pass (all) | Expected decisions / wall |
|---|---|---|---|
| 1 | index 89, V (policy only) | ARM val score ≥ 0.98 × M87 ARM index-71 val score (16,479.54 → ≥ 16,149.95); ≥ 2/3 lineages ≥ 0.97 × own index-71 score; S3 val ≥ 0.80 × own index-71 S3 val (8,976.6 / 8,545.1 / 8,916.9); Easy ≥ 10/12; Bombs 0 | window 0.60M + train 72–89 1.35M + V ≈ 0.65M; ≈ 1.5 h into the job |
| 2 | index 107, dev 42152–42167, policy only: ARM S3 Easy 20k + Normal 20k + Easy 20k; **M75-107 NONE S3 Easy 20k on dev** (comparator, policy only) | **SUPPORTED** iff ARM S3 dev 20k arm mean ≥ 1.05 × M75-107 NONE S3 dev 20k arm mean AND ARM Normal clears ≥ 41/48 AND ARM Easy ≥ 46/48 with ≤ 24 deaths AND Bombs 0. **FALSIFIED:** CP1 FAIL or S3 ratio < 1.00. Else INDETERMINATE. | train 90–107 1.35M (same job, ≈ +1.2 h) + dev ≈ 1.95M + COMBO report ≈ 0.65M; ≈ 1–1.5 h on 3 runners |

Readings:
- **Val score** = M75's rule: Stage 3 mean S on 119200–119207 (10k cap; a truncation at 10k counts 10,000) + 1,000 ×
  Stage 1 Normal clears on 119300–119307 (m75.val_summary unchanged). **ARM val score** = mean of the 3 lineage val
  scores. **References** (M87 CP1, `evidence/m87_shield_distill_20261210/cp1/cp1.json`, committed b5ecc845): index-71
  val scores 16,976.625 / 16,545.125 / 15,916.875 (arm mean 395,509 / 24 = 16,479.5417 → 0.98 × = 16,149.9508); index-71
  S3 val 8,976.625 / 8,545.125 / 8,916.875 → floors 0.80 × = 7,181.3 / 6,836.1 / 7,133.5 (every lineage).
  "≥ 0.97 × own index-71 score" per lineage: 16,467.33 / 16,048.77 / 15,439.37. Easy = the 12 Easy-guard episodes'
  clears. Bombs over all 60 V episodes.
- **Unambiguous CP1 pass** (self-continue to CP2 in this session): > 2 % relative margin on the arm-score and every
  collapse floor, ≥ 1 count over the count conditions (3/3 lineages, Easy ≥ 11/12), Bombs 0. Otherwise stop and wake
  the supervisor.
- **Stage 3 20k value** (CP2 primary) = 20,000 if cleared, else alive frames (QA-15; M87 CP2's `value20`).
  **Arm mean** = mean of the 3 lineage means (16 dev seeds each), for the ARM (index 107) and for M75-107 NONE alike.
  Normal clears and Easy clears / deaths pooled over the 3 lineages (48 episodes each). Bombs = all ARM dev episodes.
- **10k-truncated rule (exact; report only):** `value10` = 10,000 if the episode lasted ≥ 10,000 decisions
  (`frames ≥ 10,000`, which includes a clear), else `alive_frames` — **identical to M87's `m87.value10`**, so the
  10k-truncated numbers compare with M87 ARM-71's 8,558.98 (and M85's). A plain `min(alive_frames, 10,000)` with a
  clear = 10,000 (`value10_plain`) is reported alongside; the two differ by the death / respawn frames inside the first
  10,000 decisions (≈ 5 frames on M85/M87 means). M75-107's 8,396.15 is a 10k-capped S16 (M61 `episode_value`).
- CP2 dev child = M75's validation child (m54 episode child, deterministic argmax, mask on, skills NONE, M56
  difficulty observer) with the Stage 3 cap at 20,000 (M87 CP2's dev child), models sha-gated to the committed index-107
  ARM models and M75's committed index-107 models; coded and committed before any dev episode.

**Report (no criterion):** learned-only S3 clears at 20k per arm; 10k-truncated S3 mean (vs 8,396.15 / 8,559); ARM-107
vs M87 ARM-71 dev (M87 CP2, scale within distillation); override-rate trend per index (alive decisions); share of
Stage 3 training segments reaching the 10k cap (for M88's re-plan); **COMBO-90 (ARM-107 + shield h* = 30) S3 Easy 20k
dev** (vs 12/48; M85's COMBO harness, report only, **cut first** if the task total would pass 7.0M).

**Budget.** M90 ≤ **7.0M** decisions (expected ≈ 6.8M: checks ≈ 0.20M + job 3 × (window 200,704 + train 903,168 + V
≈ 0.22M) ≈ 3.97M + CP2 dev ARM ≈ 1.5M + M75-107 NONE ≈ 0.45M + COMBO ≈ 0.65M), **hard stop 8.0M** (fail closed);
per training job hard stop **1,430,000** (window 200,704 + 36 × 25,088 + V worst 320,300 = 1,424,172) → training line
4.29M; CP2 hard stop 3.5M (and never above 8.0M − decisions already used). ≤ 2 worker runs; by 2026-12-13 18:00 SGT;
jobs ≤ 6 h (runner wall limit 4.9 h, timeout 330 min).

**Fallback (brief):** CP1 FAIL → distillation does not stack with scale at this budget; stop, wake the supervisor.

### Checks (before this preregistration; `checks/checks.json`, all PASS; 201,728 decisions charged to M90)
- Pins: `m87_shield_distill.py` 285a086b…, `m75_scale_ppo.py` 934813a3…, `tti_shield.py` 1ceaa6d4….
- M87 ARM index-71 sha256 gates (file = state = runner manifest): 48500 4b7aa00d…, 48600 257040a5…, 48700 7cd7c4cc….
- Seed audit (m61.seed_audit with M90's blocks + M87's forbidden V range 119200–119499): blocks 121000–121299 /
  121300–121599 / 121600–121899 pairwise disjoint and outside every forbidden range; torch seed offset 8,700,000.
- Seed scan of 121000–121999: 0 played overlaps (10,559 evidence + 4,062 fan-out result .json/.jsonl files, M75's
  seed-keyed scanner), 0 ledger metric hits, 0 ledger text hits.
- Window restore of lineage 48500 (indices 64–71 from M87 ARM's committed steps logs): 8 × 25,088 = 200,704 decisions,
  **0 digest mismatches**; buffer plan at index 72 = indices 64–71 only, M54 dropped (`m54_parts_in_window` false).
- Smoke (index 72, Stage 3, 1,024 decisions on the M61 smoke block, seed 47900) of the M90 phase child from the
  restored state: shield consistency OK (executed = step move 1,024/1,024; label = shield action on all 3 overrides),
  1,024 decisions logged. Local CPU Intel, unpinned math (smoke only).

## CP2 code (committed after the preregistration, before any dev episode; no criterion, threshold, seed block or recipe constant changed)

- `dev-episode` = M87 CP2's dev child (`m87.cmd_dev_episode`, unchanged: M75's validation child, deterministic argmax,
  mask on, skills NONE, M56 difficulty observer, every cap 20,000) with its gates rebound: arms `arm` (M90 index-107:
  S3 Easy / S1 Normal / S1 Easy) and `m75` (M75 index-107 NONE: S3 Easy); model gate `dev_model` (M90: file = committed
  state = runner manifest; M75: file = `cp3_state_phase107.json`); it refuses to run unless the ledger holds the M90
  preregistration **and** an M90 CP1 measurement event with status succeeded and `cp1_unambiguous` true; dev seeds
  42152–42167 only.
- `combo-episode` (report only) = M85's COMBO harness (`m85.cmd_episode` unchanged: torch_ppo.evaluate +
  `m81.ShieldGuard` h* = 30, `tti_shield.py` pinned) with its model gate rebound to M90's committed index-107 model
  and its seed gate to the dev seeds (same CP1 gate).
- `m90-cp2` runner entry: one job per lineage, 80 episodes (ARM S3, M75 S3, ARM Normal, ARM Easy, then COMBO last),
  worst case 20,015 reserved per episode, per-job hard stop 1,166,000 (≤ 3.5M / 3); COMBO episodes are cut first
  (`--no-combo` if the projected task total would pass 7.0M).
- `cp2-compute`: manifests checked; CP2 rule as preregistered (`cp2_rule`); report: S3 clears, 20k / 10k-truncated /
  plain-10k means per arm, deaths by class, COMBO-90 clears + 20k mean + override rate, M87 ARM-71 dev numbers,
  override-rate trend and Stage 3 training-segment cap share over indices 72–107.
- **Pipeline identity check (`cp2/identity/identity.json`, PASS; 15,934 decisions, no dev seed):** the dev child with
  exactly this rebinding, on M75-107 (48500) and two of M75's committed index-107 V episodes (only the seed gate
  rebound to that seed): S1 Easy 107200 (20k) and S3 Easy 107000 (game over before 10k) — reports (frames, alive,
  deaths, cleared, digest) and every action identical.

## CP1 result — FAIL (arm-score condition) → H90 FALSIFIED (preregistered: "FALSIFIED: CP1 FAIL")

Training job `m90-train-20261210` (fan-out run **48431157700**, pinned math env): 48500 Intel Xeon 6975P-C 2.48 h,
48600 AMD EPYC 9V74 3.39 h, 48700 AMD EPYC 9V74 2.71 h; all three chains complete to index 107 (rc 0; window replay
0 digest mismatches; shield consistency OK in 36/36 phases per lineage); outputs committed back by the runners to
`research/rsi/fanout/results/m90-train-20261210/train-<p>/` (manifests checked by `cp1-compute`).
`cp1/cp1.json` = `m90_scale_distill.py cp1-compute`.

| lineage | index-89 val score | S3 mean S | Normal clears (deaths) | Easy clears | M87 ARM-71 val score / S3 / Normal | ratio to own index 71 |
|---|---|---|---|---|---|---|
| 48500 | 15,335.75 | 9,335.75 | 6/8 (11) | 4/4 | 16,976.625 / 8,976.625 / 8 | 0.903 |
| 48600 | 16,977.00 | 8,977.00 | 8/8 (3) | 4/4 | 16,545.125 / 8,545.125 / 8 | 1.026 |
| 48700 | 15,507.25 | 7,507.25 | 8/8 (7) | 4/4 | 15,916.875 / 8,916.875 / 7 | 0.974 |

- **ARM val score 15,940.00 < 16,149.95** (0.98 × 16,479.54) → **FAIL** (ratio to M87 ARM-71 0.967).
- Lineages ≥ 0.97 × own index-71 score: 2/3 (48600, 48700) → pass (not unambiguous).
- S3 val ≥ 0.80 × own index-71: 9,335.75 / 8,977.0 / 7,507.25 vs floors 7,181.3 / 6,836.1 / 7,133.5 → pass.
- Easy 12/12 → pass; Bombs 0 over all 60 V episodes → pass; fatal outward 0; difficulty [1] / [2] every step.

Per the preregistration the CP1 FAIL makes H90 **FALSIFIED**; brief fallback: distillation does not stack with scale at
this budget → stop. **No dev episode of M90 was played**; the index-90–107 models (`cp2_model_phase107.pt` per
lineage, committed by the runners) were trained before the verdict, as preregistered, and are **not evaluated**.

**Mechanism (report only, `cp1.json` → mechanism):** ARM rollout override rate (alive decisions) first → last 4 Stage 3
indices of 72–107: 3.32 → 2.92 % / 3.17 → 3.25 % / 2.80 → 2.63 %; Stage 1 Normal 1.60 → 1.48 % / 1.52 → 1.41 % /
1.52 → 1.59 % (flat). **Share of Stage 3 training segments reaching the 10k training cap (for M88's re-plan): 29/55,
25/54, 31/55 = 85/164 = 52 %** with shielded rollouts (M75 unshielded: 11/591 = 1.86 %). The CP1 loss vs index 71 is
in 48500's Normal clears (6 vs 8) and 48700's Stage 3 val (7,507 vs 8,917); 48600 improved on both.

**Decisions (M90 total 4,169,492 of 7.0M; hard stop 8.0M not approached):** checks 201,728 + CP2 identity 15,934 +
training jobs 3,951,830 (window replays 3 × 200,704 + training 3 × 903,168 + V 640,214). No infrastructure failures.
