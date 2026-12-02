# M61 / E28 — anchored PPO on Stage 3 from the Stage-3-capable DAgger students (E25 recipe on the M54 E24 children)

Brief: `claude/taisei-rsi-worker-brief-20261203.md`, task M61 (rank 1), dispatched by the supervisor (Cycle 23).
Driver: `research/rsi/m61_stage3_ppo.py` (reuses the E25 / E17 / E21 PPO path, `m54_stage3_curriculum.py` label and
episode code and `m58_oracle_relabel.py` helpers unchanged; no core module changed); tests:
`research/rsi/test_m61_stage3_ppo.py` (CI registered in both test steps). Worker A.

## Preregistration (ledger event cited in `result.json` → `preregistration`)

**H61:** +301k anchored-PPO decisions (clipped surrogate + entropy + constant aux CE toward v3.1 labels), with
rollouts alternating Stage 3 and Stage 1, improve Stage 3 Easy survival of the M54 E24 children beyond the DAgger
plateau (parents 6,638.1 = 0.90 × v3.1) while keeping Stage 1.

**Parents:** `evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_{48500,48600,48700}/model.pt`, sha256 checked
against that dir's SHA256SUMS; TSKILL3 v1 (612 inputs, `e23_tskill3_aux.install_tskill3`). Parent Stage 3 S8 =
7,564.75 / 6,910.625 / 5,438.875 (arm 6,638.083); Stage 1 clears 16 / 13 / 14.

**Design (one arm; the parents are the reference):** the E25 continuation path (`torch_ppo.train`, unchanged):
- reward preset v2.1, γ 0.999, GAE 0.95, entropy 0.01, policy-loss coefficient 1.0, lr 1e-4, rollout 512, wall mask
  on in rollout and update, skills forced NONE, no KL anchor, grad telemetry on;
- **fresh Adam** in the first process (`init_optimizer=False`: the parents' DAgger Adam state at lr 1e-3 is not
  restored). The brief's parenthesis names `init_optimizer=True`, but that flag *restores* the saved state and fails
  closed on the lr mismatch; the brief text and the supervisor's dispatch both say "fresh Adam lr 1e-4", which is what
  is run. Every later process restores the Adam state saved by the previous one (`init_optimizer=True`, lr 1e-4
  checked), so Adam carries across stages;
- **critic warm-up** 25,088 decisions, value head only (policy frozen; `torch_ppo` critic_warmup path), Stage 3;
  explained variance reported per update (before = first warm-up update, after = first PPO update);
- **PPO** 12 phases × 25,088 = 301,056 decisions, rollout stage **S3, S1, S3, S1, …** (phase index 0–11, Stage 3 on
  even indices); training caps 10k (Stage 3) and 20k (Stage 1). One process per phase (one native Taisei init per
  process); the warm-up and phase 0 share the first process (both Stage 3; 50,176 decisions). A phase boundary ends
  the running episode (as the M54 / M60 iterations do). Total 326,144 training decisions per candidate;
- **aux CE** λ = 1, constant, 64 states per PPO minibatch (`e17.aux_loss_factory`), toward **v3.1** labels
  (`m54.v31_label` on Stage 3; on Stage 1 v3.1 = v3-m3 (M49), computed once with `m58.v3m3` as M58 / M60 do), from the
  pre-step snapshot of every rollout state;
- **aux buffer** 200k FIFO, initialised with the parent's M54 aggregate (150,000 states) **rebuilt by replay** of
  `aggregate_labels.npz` `episode_seed_and_step` with the committed `steps/it*.steps.jsonl.gz` moves (digests must
  match, fail closed; v3.1 labels recomputed and compared; > 0.1% mismatches → stop, INDETERMINATE; the committed
  aggregate label is the buffer label). Rollout states join with their v3.1 label at the end of the warm-up (the
  e17 Boundaries rule) and at the end of each phase;
- **training seeds** 76700+ (48500), 77800+ (48600), 78900+ (48700), block width 1,000, both stages drawing from the
  block in order (one counter per parent carried across processes); fail closed against dev 42152–42167, sealed
  43000–43099, 47000–47999, 50500–58799, 60500–69699 and 70500–76599. RNG of process j seeded 100·p + j; aux
  minibatch RNG `default_rng([p, j])`.

**Primary evaluation** (the M54 / M60 episode child, unchanged): **Stage 3 Easy, 16 dev seeds 42152–42167, 10k cap**,
wall mask on, deterministic argmax, skills NONE; episode value = alive frames (a 10k truncation counts 10,000);
**S8 = mean over 42152–42159** (scoreboard set). Also **Stage 1 Easy, 16 dev seeds, 20k cap**: clears C, deaths D.

**Criteria (brief verbatim):**
- **H61 SUPPORTED:** all of: arm mean S8 ≥ **7,301.9** (= 1.10 × 6,638.1; arm means are multiples of 1/24 and none
  lies in [7,301.9, 7,301.91), so the rounding cannot matter); S8(child) > S8(parent) on ≥ 2/3 candidates; Stage 1
  C ≥ parent − 2 on every candidate (≥ 14 / 11 / 12); Bombs 0; fatal outward-wall 0 (all primary episodes).
- **H61 FALSIFIED:** arm mean S8 ≤ 6,638.1.
- Otherwise INDETERMINATE; any incomplete candidate → INDETERMINATE. Comparisons are exact (rationals).

**Report only (decided now):** S16 and Stage 1 C / D vs M60 CONTROL and ORACLE ("not budget-matched": 301k PPO vs
100k DAgger); per seed child vs parent and vs v3.1 (M49 per-seed; "beyond teacher" count on 42152–42159); learning
curve S on 42152–42155 after phase index 5 (6 PPO phases); mechanism on the child's own Stage 3 eval states
(42152–42159, vulnerable): argmax agreement with the observer's v3.1 labels (parent vs child on the same states),
mean entropy, KL(child ‖ parent); per-update PG-surrogate and aux-CE gradient norms (pre-clip, and × the update's mean
clip factor), reward component shares, critic EV per update, KL(child ‖ parent) on each rollout; mask-off Stage 1
outward rate (42152–42159, 10k; M26 / E25 path); gate v2 (E2 shadow) and stay / jitter vs the v3.1 label shadow;
DATASET_CARD per candidate (rollout states + aux buffer; QA-12 collapsed field; oracle-fatal sample n = 100 = 50
Stage 3 + 50 Stage 1 pre-step-alive vulnerable rollout states, seed 6161, M25_BESTOF_H120 lazy query of the v3.1
label with the state's stage and training cap); F2 distinct first-hit decisions per candidate.

**Budget:** ≤ 1,600,000 decisions per candidate; hard stop **5,000,000 total** including the checks; a job starts
only if spent + its worst case fits both. Every process ≤ 2 h. **Whole native run ≤ 3.5 h** (projection below);
report-only jobs do not start after 3.0 h of run wall time.

**Next step by verdict (brief, fixed):** SUPPORTED → a Stage 3 scoreboard improvement once the supervisor verifies it
and the auditor has run (G1); next a second PPO round + Stage 3 for the E25 line (G2 not triggered). FALSIFIED →
anchored PPO from DAgger students does not move Stage 3 at this budget; Stage 3 needs a better teacher or new inputs
(laser-motion TTI). INDETERMINATE → report; the supervisor decides.

## Pipeline checks (before the preregistration) — `checks/`

All PASS (`checks/checks.json`, `checks/rate.json`); 521,357 decisions (checks 511,117 + throughput probe 10,240).

- **(a) Eval-path identity, 6/6:** each parent through this driver's episode child on 42152 reproduces its committed
  M54 episode row for row (trace, report and observer): Stage 3 48500 / 48600 / 48700 = 5,395 / 9,239 / 5,750 rows,
  Stage 1 = 12,590 / 13,602 / 6,349 rows.
- **(b) Aux-buffer rebuild, all 150,000 states of all three parents** (6 processes each, one per M54 iteration):
  0 digest mismatches, **0 v3.1 label mismatches** (450,000 / 450,000 labels equal), features 612-wide; the rebuilt
  buffers are reused by the run (feature / mask / label sha256 per iteration in `checks.json`).
- **(c) Smoke chain, run twice (A, B):** Stage 3 process = 1,024 warm-up (2 critic-only updates, then the warm-up
  states join the buffer: 150,000 → 151,024) + 1,024 PPO decisions from the 48500 parent with a fresh Adam; Stage 1
  process = 2,048 PPO decisions continuing from it with the Adam state restored; seeds 47900 / 47901. Step logs,
  train logs and the final model are **identical between A and B**; TSKILL3 cache misses 0.
- **(d) Wall-time projection:** throughput probe (5,120 decisions per stage, single process) 92.75 (Stage 3) /
  195.42 (Stage 1) decisions/s. Projected Stage 3 training rate = the slower of the probe and M60's committed
  full-episode Stage 3 rollout rate (110.7 decisions/s, env + v3.1 label) plus the PPO overhead measured on Stage 1
  (2.08 ms per decision) = 90.0 decisions/s. Evaluation times from M60's committed eval jobs (72.1 s Stage 3,
  38.0 s Stage 1). **Projected whole run 2.28 h** (1.90 h without the report-only parts) ≤ 3.5 h → **no report-only
  part is cut.** Report-only jobs still do not start after 3.0 h of run wall time.
- `validate_rebuilt_sim.py` PASS (determinism, demo replay, teacher E4, teacher E2).

Environment: library `bc817f30…` (build_rebuilt_sim.sh + shared SDL3 3.4.12), nothreads shim `a8e7beee…`, torch
2.9.1+cu128 (CPU), Python 3.13.
