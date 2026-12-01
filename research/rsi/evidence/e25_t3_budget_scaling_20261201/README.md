# M55 / E25 — budget scaling of the TSKILL3 anchored-PPO students (+301,056 PPO decisions)

Brief: `claude/taisei-rsi-worker-brief-20261201-b.md`, task M55 (rank 3, parallel-safe). The brief calls the
experiment "E24"; M54's result (T-20261128-173) already used that label for the Stage 3 curriculum, so this
experiment is **E25** in code and evidence. Driver: `research/rsi/e25_t3_budget_scaling.py`; tests:
`research/rsi/test_e25_t3_budget_scaling.py`. Lane B.

## Preregistration (ledger event cited in `result.json` → `preregistration`)

**H55:** +301,056 PPO decisions on the committed E23 students (M41, T-20261128-160; model + Adam state restored,
v3-m3 aux labels, TSKILL3 v1) raises Stage 1 clears, as E21 (M30) did for the 546-input students.

**Design:** the E21 continuation path applied to `evidence/e23_tskill3_aux_20261201/e23_t3_{48500,48600,48700}/model.pt`:
one arm (PG terms on: entropy 0.01, policy-loss coefficient 1.0), model + Adam restored (lr 1e-4), no critic warm-up,
no KL anchor, TSKILL3 v1 inputs (612), 12 × 25,088 PPO decisions, reward v2.1, γ 0.999, wall mask on in rollout and
update, skills NONE, constant aux CE λ = 1 toward **v3-m3** labels (pre-step snapshot labeller of E22b/E23), aux
buffer at the start = every decision the E23 run logged (rebuilt by replay, digests + labels checked), 200k FIFO.
Training game seeds 66500+ / 67600+ / 68700+ (opt-in `torch_ppo.train(game_seed_block=...)`; blocks audited
disjoint from dev, sealed, 47000–47999, 50500–58799, 60500–65799).

**Primary evaluation:** the M51 primary path unchanged (`m51_stage1_clears.cmd_episode`, mask on, deterministic,
skills NONE, 20k cap), 16 dev seeds 42152–42167. References: committed M51 E23 mask-on clears 11 / 8 / 10 (29/48),
mean alive 12,176.9375 / 12,098.5 / 11,781.9375.

**Criteria (brief verbatim):**
- SUPPORTED: total clears ≥ 35/48 AND clears ≥ reference on ≥ 2/3 candidates AND no candidate's mean alive
  < 0.95 × its reference AND Bombs 0 AND fatal outward-wall 0.
- FALSIFIED: total clears ≤ 29/48 AND mean alive ≤ reference on ≥ 2/3 candidates.
- otherwise INDETERMINATE; any incomplete candidate → INDETERMINATE.

**Report only:** E25 vs E22c 42/48 (not budget-matched); clear-as-cap (QA-15); learning curve after +100,352 /
+200,704 on 42152–42155 (20k); gate v2 (v3-m3 and E2 shadows); mask-off outward rate (42152–42159, 10k);
QA-9 telemetry (clipped-gradient magnitude, not Adam's step); QA-14 Adam-preconditioned aux step at start and final;
DATASET_CARD per continuation buffer (QA-12 collapsed field, M25_BESTOF_H120 oracle-fatal sample, n = 100).
Gate v3 U3 is not run (written reason in the preregistration: wall time within the lane lock).

**Budget:** hard stop 1.3M decisions per candidate, 4.2M total; every job ≤ 2 h.

## Checks before the preregistration (`checks/`)

See `checks/checks.json` (manifest `SHA256SUMS.prereg`): eval-path identity on 3 × 42152 vs M51, full buffer
rebuilds (0 digest / 0 label mismatches), and a 2,048-decision training smoke on seeds 47900+.

## Result (ledger result event cites M55; run 00:13–01:44Z + resume passes 01:34Z / 01:43Z)

**H55 SUPPORTED.** Stage 1 Easy, 16 dev seeds, 20k cap, mask on, deterministic (M51 primary path):

| Candidate | Clears (ref M51 E23) | Deaths (ref) | Mean alive (ratio to ref) | Clear-as-cap (ref) | Bombs | Fatal outward-wall |
|---|---|---|---|---|---|---|
| e25_t3_48500 | **14** (11) | 17 (31) | 11,808.7 (0.970) | 18,605.9 (17,087.2) | 0 | 0 |
| e25_t3_48600 | **15** (8) | 12 (35) | 12,256.9 (1.013) | 19,517.8 (15,261.2) | 0 | 0 |
| e25_t3_48700 | **16** (10) | 9 (30) | 12,334.0 (1.047) | 20,000.0 (16,654.0) | 0 | 0 |
| total | **45/48** (29/48) | 38 (96) | | | 0 | 0 |

Criteria: 45 ≥ 35; clears ≥ reference on 3/3; min mean-alive ratio 0.970 ≥ 0.95; Bombs 0; fatal outward-wall 0 →
SUPPORTED. Per seed: 19 seeds newly cleared, 3 lost (48500: 42158, 42159; 48600: 42159).
48500's lower mean alive with more clears and fewer deaths is the QA-15 effect (faster clears).

**Report only**
- E25 45/48 vs E22c (DAgger, M51) 42/48; v3-m3 teacher 15/16 (M37): 48600 equals it, 48700 exceeds it (16/16).
  Not budget-matched (E25 = E23 + 301k PPO decisions; E22c = DAgger).
- Hits by segment: 48500 boss 14 / midboss 2 / post-midboss 1; 48600 boss 10 / post-midboss 2; 48700 boss 4 /
  midboss 1 / post-midboss 4. Seeds without any hit 4 / 6 / 9; distinct first-hit decisions 13 / 11 / 8.
- Learning curve (42152–42155, 20k): clears start (M51) 1 / 2 / 3 → +100,352: 4 / 4 / 4 → +200,704: 4 / 4 / 4 →
  final 4 / 4 / 4 (of 4).
- Mask-off (42152–42159, 10k): outward-command rate 0.0006 / 0.0003 / 0.0022, fatal outward 0.
- Gate v2 with the v3-m3 shadow: FAIL on 3/3 (stay rate 0.75 / 0.71 / 0.73; v2 unjustified-stay 0.056 / 0.054 /
  0.053; jitter 0.02–0.03). Mask intervention 0.000 / 0.004 / 0.002.
- QA-9 telemetry (clipped-gradient magnitude, not Adam's step): median clip factor 0.108 / 0.101 / 0.100.
- QA-14 Adam-preconditioned aux step on M52(b)'s batch (start values equal M52's committed values on 3/3):
  start 0.0908 / 0.0794 / 0.0843 → final 0.2487 / 0.0865 / 0.0905.
- Training: 301,056 decisions per candidate, 30 finished episodes, seeds 66500–66530 / 67600–67630 /
  68700–68730; aux accuracy (last 10 updates) 0.72 / 0.73 / 0.71; KL to the E23 start on rollouts (last)
  0.13 / 0.37 / 0.31.
- DATASET_CARDs (continuation labels, v3-m3): stay share 0.60; v3-m3 vs E2 label change 0.145–0.147; collapsed
  near-tie < 0.01 0.008–0.009, < 1 0.727–0.732 (old top-2 < 1 field 0.874–0.880); oracle-fatal sample
  (M25_BESTOF_H120, n = 100, 100 with a non-empty safe set): v3-m3 label fatal 1 / 1 / 0, E2 label 3 / 4 / 1.

**Infrastructure interruption (not evidence):** the cloud container restarted at ~01:31Z while the report-only
learning-curve block was running. All primary episodes (48/48), mask-off (24/24) and training had finished and are
unaffected. `run --resume` kept every completed job, deleted the partial files of the 5 learning-curve seeds without
a report (48600 lc/100352 42154; 48700 lc/200704 42152–42155) and charged them at their 20k worst case (100,000
decisions, conservative: at most 2 were running), then re-ran them. A 48500 QA-14 job (≤ 10,000 decisions) may also
have been in flight and is not charged. The first card pass admitted episodes by cumulative worst case (stricter than
the preregistered "actual spent + this job's worst case"), which left 30 card episodes skipped; the second resume
pass ran them sequentially under the preregistered rule, so every card has n = 100. Learning-curve log files of the
first pass are named without the step (`lc_<cand>_<seed>.log`; the 200704 job overwrote the 100352 log); resume
logs carry the step.

**Decisions:** charged 1,041,561 / 1,053,820 / 1,104,478 (≤ 1.3M each; incl. the rebuilds and the 100k
worst-case interruption charge) + checks 39,554 = **3,239,413** (≤ 4.2M). Longest job 1,615 s (training).
`e25_t3_budget_scaling.py recompute` → result and cards reproduced, 0 manifest mismatches.
Nothing promoted. Environment: library 768eec7c… (local build_rebuilt_sim.sh + headless SDL3; validate_rebuilt_sim
PASS), nothreads shim a8e7beee…, torch 2.9.1+cu128 CPU.
