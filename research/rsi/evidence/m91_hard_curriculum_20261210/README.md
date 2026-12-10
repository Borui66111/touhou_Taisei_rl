# M91 — shielded Stage 1 Hard curriculum → learned-only Stage 1 Hard clears (lane A, G6/G7 LONG)

Brief `claude/taisei-rsi-worker-brief-20261210-c.md` task M91 (rank 3, lane A; supervisor Cycle 55, dispatched in
Cycle 56; rank 1 SEALED-2 + VID-2 was not cleared in the dispatch, so no sealed seed is touched by this task).
Driver `research/rsi/m91_hard_curriculum.py`, tests `research/rsi/test_m91_hard_curriculum.py`.

## Preregistration (written and committed before any training phase, validation or dev episode)

**H91:** the learned policy fails Hard (0/24, M89 CP1) although the shielded agent clears 11/24; training on Hard with
shielded rollouts + shield labels (the M87 ARM recipe) produces **learned-only** Stage 1 Hard clears without losing
Stage 3.

**Step 0 (fail closed; checked before this preregistration, `checks/checks.json`).**
- Difficulty: every Stage 1 training phase of M91 runs on Hard. In that phase process `m67.STAGE_DIFF[1] = 3`, so
  `m67._cfg` configures difficulty 3 and M67's `DifficultyCheckEnv` raises unless the simulator reports
  `State.difficulty == 3` at reset and at every pre-step state (recorded per phase in `difficulty/phase<j>.json`:
  `reported`, `pre_step_states_checked`). Every validation / dev episode runs under M56's difficulty observer (same
  fail-closed rule for its configured difficulty; values recorded per episode). Stage 3 Easy phases are unchanged.
- **Teacher labels on Hard phases = the recipe's Stage 1 teacher v3-m3** (`m61.teacher_label` stage 1 = `m58.v3m3`,
  exactly as on M75 / M87's Stage 1 Normal phases), replaced by the shield's action on overridden decisions (M87 ARM
  rule). Stage 3 labels stay v3.1 (`m54.v31_label`), likewise replaced on overrides.

**Design** (thin wrapper over lane B's `m87_shield_distill.py`, sha256 pinned `285a086b…`, read only, and through it
the pinned `m75_scale_ppo.py` `934813a3…` → M68 / M67 / M61 phase process = the M75 recipe: M68 CONTROL anchored PPO,
lr 1e-4 with the saved Adam restored, gamma .999, GAE .95, entropy .01, aux CE λ 1, aux batch 64, FIFO 200k, wall mask
on, skills NONE, indices alternating Stage 3 Easy (even) / Stage 1 (odd)):
- **Parent:** M87 ARM index-71 chain state per lineage, read only:
  `research/rsi/fanout/results/m87-cp1b-20261210/cp1-<p>/m87_shield_of_<p>/cp1_model_phase71.pt` (model + Adam;
  sha256 gate: file = `cp1_state_phase71.json` = the runner SHA256SUMS line, fail closed). FIFO window at index 72 as
  M87 / M75 CP3: `Y` of indices 0–71 from the committed labels (M68 0–5, M75 6–47, M87 ARM 48–71); X / M / Y of the
  window indices (64–71) by digest-checked replay of M87 ARM's committed steps logs (M75's restore child pointed at
  the M87 chain dir; every per-step digest equal; the replayed labels are M87's committed labels, i.e. the shield
  action on M87's overridden decisions; episode seeds must lie in M87's 100-seed block; fail closed).
- **ARM (single arm, no CONTROL — as briefed):** indices **72–95** (24 phases) = the M87 ARM phase process unchanged
  (`m87.install_shield`: every rollout movement action passes through `tti_shield.shield_action`, sha256 1ceaa6d4…,
  h* = 30, on the policy's own forward input and masked logits; on an override the shield action is executed, stored
  with its log-probability under the policy, and is the aux label; fail-closed consistency check per phase) **except
  every Stage 1 phase (odd index; Stage 1 Normal in M75 / M87) runs on Stage 1 Hard**. Stage 3 Easy phases unchanged.
- **Rollout seeds:** lane-A blocks **130000–130999 (48500), 131000–131999 (48600), 132000–132999 (48700)**, episode
  counter restarted at 0 (the index-71 state is rewritten with `next_episode_index` 0). Written deviation from the
  brief's suggested 109000–109299: 1,000-wide blocks are m61's native width (torch_ppo's request check needs ≥ 1,000;
  no seed-request widening as M87 needed) and Hard games end early, so a phase plays more episodes than a 100-seed
  block holds without wrapping; lane A owns 130000–139999 (Cycle 56). Torch seed of index j = 100 p + j + 9,100,000.
- **Validation (CP0 / CP1), policy only (no shield), all at the 20k cap:** Stage 1 Hard **109400–109407**, Stage 3 Easy
  **109800–109807**, Stage 1 Easy guard **109950–109953** (per lineage: 8 + 8 + 4; pooled 24 + 24 + 12). CP0 = the
  parent (M87 ARM index-71) on these seeds; CP1 = the index-83 model.
- **CP2 (dev 42152–42167), policy only:** the index-95 model, Stage 1 Hard, Stage 3 Easy, Stage 1 Normal, Stage 1 Easy,
  all 20k. Report only (cut first if the budget binds): COMBO = index-95 + shield h* = 30, Stage 1 Hard dev.
- **Episode harness** (CP0 / CP1 / CP2) = M85 / M89's: `torch_ppo.evaluate`, deterministic argmax, wall mask on, skills
  NONE, TSKILL3 v1 via `m54._install`, COMBO via `m81.Capture` / `ShieldGuard` (m81 pinned `ac5913c9…`), under M56's
  difficulty observer. Model gates (sha256): parent = M87 manifest; index 83 / 95 = this task's committed state (+ the
  runner manifest once collected). Seed gates: val seeds only after this preregistration; dev seeds only for the
  index-95 model and only after an M91 CP1 measurement event with `unambiguous_pass` true; sealed seeds never.
- **Values.** Episode **20k value** = 20,000 if cleared, else alive frames (clear-as-cap, QA-15) — used for every
  criterion below. **10k-truncated value (report only)** = 10,000 if the episode lasted ≥ 10,000 decisions, else
  alive frames (= M60 `episode_value` / `m87.value10`, the rule of M75 CP3's 8,396.15 and M87's report), **not**
  min(alive_frames, 10,000).

**Checkpoints (criteria verbatim from brief 2026-12-10-c):**

| CP | Content | Pass (all) |
|---|---|---|
| 0 | parent index-71 NONE on the CP1 val seeds (reference) | — (reference; all 60 episodes complete, difficulty as configured) |
| 1 | index 83, val (policy only): Hard 20k (24), S3 Easy 20k (24), Easy guard (12) | ARM Hard val mean 20k value ≥ 1.15 × parent's on the same seeds; ARM S3 val 20k arm mean ≥ 0.90 × parent's; Easy ≥ 10/12; Bombs 0 |
| 2 | index 95, dev 42152–42167, policy only: Hard 20k, S3 Easy 20k, Normal 20k, Easy 20k | **SUPPORTED** iff learned-only Hard dev clears ≥ 8/48 AND S3 dev 20k arm mean ≥ 0.95 × M87 ARM-71's 8,861.31 (≥ 8,418.24) AND Normal clears ≥ 38/48 AND Easy ≥ 46/48 with ≤ 24 deaths AND Bombs 0. **FALSIFIED:** CP1 FAIL or Hard dev clears < 3/48. Else INDETERMINATE. |

**Readings fixed now (before any data):** "mean" / "arm mean" = mean over all pooled episodes of the block (3 lineages ×
same number of seeds, so = mean of the lineage means); CP1's parent reference = the CP0 episodes on the same seeds;
CP1 Easy = clears of the index-83 model's 12 Easy val episodes; Bombs over all episodes of the checkpoint's model.
CP2's S3 threshold = 0.95 × M87's committed ARM index-71 dev S3 20k arm mean **141,781 / 16 = 8,861.3125**
(`evidence/m87_shield_distill_20261210/cp2/cp2.json`) = **8,418.246875** (the brief's rounded "≥ 8,418.24" is read as
this exact product); Normal / Easy / deaths pooled over 48 episodes; Bombs over all CP2 policy-only episodes.
**Self-continuation:** CP2 dev only on an unambiguous CP1 pass (> 2 % relative over each ratio threshold: Hard ratio >
1.173, S3 ratio > 0.918; Easy ≥ 11/12, i.e. ≥ 1 count over; Bombs 0); otherwise stop and wake the supervisor.
**Report (no criterion):** COMBO (ARM-95 + shield) Hard dev clears (vs M89's 12/48); deaths by class; override-rate
trend on Hard phases; Stage 3 clears per arm / checkpoint; 10k-truncated S3 means; CP0 → CP1 per-block changes.

**Execution (GitHub-hosted runners, M80 fan-out, per-vendor F0′; CPU recorded per job).**
- Job 1 per lineage (`m91-train-20261210`, `m91-train`): window replay → **CP0** val of the parent (3 slots) in
  parallel with the training chain 72 → 95 (1 slot); the **CP1** val of the index-83 model starts as soon as index 83 is
  committed in the job (`cp1_model_phase83.pt` + state). **Written design choice:** the chain continues to index 95 in
  the same job without waiting for the CP1 verdict — this saves a second window replay (≈ 0.6M decisions; the brief's
  6.1M estimate has one) and a runner round; the index-95 model is evaluated on no seed unless CP1 passes
  unambiguously (the dev gate is in code). If CP1 fails, the training decisions of indices 84–95 (≈ 0.90M) are
  reported as spent and unused. Wall limit 4.75 h per job (no new phase after it; the last completed index is
  committed as `partial_model_phase<j>.pt` → incomplete → supervisor).
- Job 2 per lineage (`m91-dev-20261210`, `m91-dev`), only after the CP1 measurement: the 64 policy-only dev episodes
  first, then the 16 COMBO Hard report episodes (lower priority; cut first by the per-job hard stop).

**Budget (decisions).** M91 ≤ 6.5M, hard stop 7.5M (brief), ≤ 2 worker runs, by 2026-12-13 18:00 SGT. Expected: checks
≈ 0.27M, window 3 × 200,704 = 0.60M, training 3 × 24 × 25,088 = 1.81M, CP0 + CP1 val ≈ 2 × 60 × ~10k ≈ 1.2M (worst
2 × 1.2M), CP2 dev + COMBO ≈ 240 × ~10.6k ≈ 2.5M (M87 CP2's per-episode mean) → ≈ 6.4M expected. Job 1 per-lineage hard
stop **1,610,000** (window 200,704 + training 602,112 + 40 val episodes × 20,015). Job 2 per-lineage hard stop =
min(80 × 20,015, (7.5M − decisions used before CP2) / 3), computed from the committed CP1 totals; the task can never
pass 7.5M. Tripwire: SGT-day total both lanes < 135M before each launch.

**Seeds.** Rollouts 130000–132999 (lane A, 1,000 per lineage); val 109400–109407 / 109800–109807 / 109950–109953;
pipeline check seed 133500 (one parent Hard episode, checks only); smoke phases on m61's shared smoke block
47900–47999; identity checks of the episode harness on committed episodes only (M75 index-107 48500 V Stage 1 Easy
107200; M85 CP1 COMBO Stage 3 108000). Scan (rule of M72 / M81 / M85 over evidence + fan-out results + ledger + used /
forbidden ranges): all blocks free (`checks/checks.json`). Lane B's 110000–129999 and M90's 121000–121999 untouched;
dev 42152–42167 only in CP2; sealed 43000–43099 never.

## Checks before this preregistration (`checks/checks.json`, PASS; 244,896 decisions)

- Pins (sha256): m87_shield_distill 285a086b…, m75_scale_ppo 934813a3…, tti_shield 1ceaa6d4…, m81_tti_shield ac5913c9…,
  m56_normal_gate 7cfff759…, m54_stage3_curriculum a9aba71e…; parent index-71 sha gate 3/3.
- Seed scan (14,621 evidence / result files, 40,543 seed integers, ledger seed keys, used / forbidden ranges): 130000–
  132999, 109400–109407, 109800–109807, 109950–109953, 133500 all free and inside lane A.
- Window at index 72 for lineage 48500 = indices 64–71 (8 × 25,088 = 200,704 states), replayed from M87 ARM's
  committed steps logs: **0 digest mismatches**, labels = M87's committed labels.
- Smoke phases (1,024 decisions each, index 72 from the restored index-71 state, M87 shield installed, shared smoke
  block seed 47900): **Stage 1 Hard: difficulty 3 reported at reset and at 1,024 / 1,024 pre-step states**, 35 shield
  overrides, consistency ok; Stage 3 Easy: difficulty 1 at 1,024 / 1,024, 6 overrides, consistency ok.
- Episode harness: parent 48500 Stage 1 Hard 20k on check seed 133500 (NONE): difficulty [3] every step, game over at
  10,105 decisions (3 deaths), 20k value 9,905, Bombs 0. Identity: M75 index-107 48500 V Stage 1 Easy 107200 (NONE) —
  all 11,806 decision keys and the report identical to M75's committed episode; M85 CP1 COMBO Stage 3 108000 of
  lineage 48600 (reference CPU Intel 8573C) — all 10,554 trace rows and the report identical. **Disclosed:** the same
  COMBO check against lineage 48500's reference (AMD EPYC 7763) first diverged at decision 8,580 (the shield picked a
  different alternative to the same overridden action — near-equal logits, per-vendor float math, F0′); kept as a
  report-only record; the harness is identical on the same vendor.
- Re-scan after rebasing onto lane B's M90 commits (79be5714; `checks/seed_scan_after_rebase_79be5714.json`, 14,638
  files, 40,609 seed integers): still free.

## Job 1 (fan-out run 48436955127, spec m91-train-20261210) — CP0 + CP1 result

Collected from `research/rsi/fanout/results/m91-train-20261210/train-<p>/` (runner manifests checked, 0 mismatches);
`cp1/cp01.json` = `m91_hard_curriculum.py cp01-compute --results research/rsi/fanout/results/m91-train-20261210`.
All three chains reached index 95 (24/24 phases rc 0 each); window 64–71 replayed with 0 digest mismatches in every job;
every Stage 1 phase reported difficulty 3 and every Stage 3 phase difficulty 1 at all 25,088 pre-step states; shield
consistency ok in 72/72 phases. CPUs: 48500 Intel Xeon 6975P-C (1.80 h), 48600 AMD EPYC 7763 (2.49 h), 48700 AMD EPYC
9V45 (1.52 h).

| lineage | Hard 20k mean parent → idx83 | S3 20k mean parent → idx83 | Easy clears (deaths) parent / idx83 |
|---|---|---|---|
| 48500 | 5,499.75 → 6,526.5 | 9,840.75 → 8,077.0 | 4 (2) / 4 (0) |
| 48600 | 5,634.125 → 10,357.25 | 9,073.75 → 8,262.625 | 4 (0) / 4 (0) |
| 48700 | 8,722.5 → 8,886.5 | 9,953.5 → 8,840.125 | 4 (3) / 4 (0) |
| pooled | **6,618.79 → 8,590.08 = 1.298×** (≥ 1.15 ✔, unambiguous) | **9,622.67 → 8,393.25 = 0.872×** (≥ 0.90 ✘) | 12/12 ✔ ; Bombs 0 ✔ |

**CP1 FAIL** (S3 retention condition) → per the preregistration **H91 FALSIFIED** (CP1 FAIL); the index-95 models were
trained in the same job but are evaluated on no seed (dev gate never opened); their 3 × 12 × 25,088 = 903,168 training
decisions are spent and unused. Report only: Stage 1 Hard clears 0/24 for both the parent and index 83 (all 24 Hard
val episodes of each are game overs, 3 deaths each); Hard deaths by class at index 83 bullet-only 62, laser-proximate 6,
neither 4; Stage 3 clears 0/24 both; S3 10k-truncated means parent 9,101.96 → idx83 8,338.17; shield override rate on
Hard phases ≈ 3.4–4.5 % of alive decisions with no downward trend over indices 73–95 (Stage 3 phases ≈ 2.1–4.3 %).
Decisions: checks 244,896 + job 1 3,514,110 (window 602,112, training 1,806,336, CP0 val 544,303, CP1 val 561,359) =
**M91 3,759,006** of 6.5M.
