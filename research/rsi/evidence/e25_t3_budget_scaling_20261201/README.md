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
