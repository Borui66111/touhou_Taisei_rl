# M71 (G6 LONG): learning-rate stability — premise check, task NOT run (blocked for re-plan)

Brief: `claude/taisei-rsi-worker-brief-20261205.md` rank 2 (supervisor Cycle 35; dispatched Cycle 36, 2026-12-05 05:4x
SGT). Script: `research/rsi/m71_lr_premise_check.py` (reads committed files only; **0 native decisions**). Tests:
`research/rsi/test_m71_lr_premise_check.py`. Result: `premise_check.json`.

**H71 (brief):** "the 0.5 grad-norm clip binds on almost every minibatch, so Adam at lr 3e-4 moves at its maximum all
the time. Lowering lr to 1e-4 (one change) gives monotone validation and higher Stage 3 survival." ARM = M68's
CONTROL recipe exactly with `learning_rate 1e-4`; CONTROL = M68's committed phase-5 CONTROL children.

## Finding: the ARM's one change is not a change
- The recipe constant is `m61_stage3_ppo.LR = 1e-4` (`LR, GAMMA, GAE_LAMBDA, ENTROPY, ROLLOUT = 1e-4, 0.999, 0.95,
  0.01, 512`); `m61.cmd_phase` passes `learning_rate=LR` to every phase process (phase 0 fresh Adam, later phases
  `init_optimizer=True`, which torch_ppo fails closed on a different lr). M68 CONTROL, M69 and M70 run that code
  unchanged; M61/M63/M67/M68/M70 READMEs all state "lr 1e-4".
- The committed Adam states agree: **lr = 1e-4 in all 12 checkpoints read** (M63 parents `model.pt`, M68 CONTROL
  `cp2_model_phase5.pt`, M69 ARM `cp1_model_phase0.pt`, M70 CONTROL `cp2_model_phase5.pt`; 3 lineages each; sha256 in
  `premise_check.json`). Nowhere in this lineage did the recipe train at 3e-4.
- So "M68 CONTROL recipe exactly + lr 1e-4" **is** M68 CONTROL with the same seeds; M69 CP1 already showed that this
  phase process reproduces M68 CONTROL's phase-0 model files byte for byte. CP1 would compare CONTROL with itself
  (val score ratio 1.00 < 1.03; Normal val clears 9 < 11) and **fail by construction**, at ≈ 1.3M decisions (+0.45M
  aux rebuild). Not run; no preregistration was written (criteria would have been decided before any data).

## Mechanism telemetry (the brief's report item; from committed logs, report only)
torch_ppo `grad_telemetry`, PPO (non-critic-only) updates, per phase 0–5:

| Run | clipped share (clip factor < 1) | mean clip factor per phase | min per-update minimum |
|---|---|---|---|
| M68 CONTROL 48500 / 48600 / 48700 | **1.000 in every phase** | 0.108–0.118 / 0.104–0.110 / 0.101–0.109 | 0.009–0.056 |
| M70 CONTROL 48500 / 48600 / 48700 | **1.000 in every phase** | 0.112–0.118 / 0.106–0.110 / 0.106–0.110 | 0.022–0.054 |

The brief's observation holds: the 0.5 global-norm clip binds on **every** minibatch, scaling the gradient by ≈ 0.1
(pre-clip total norm ≈ 4.5–5). But Adam's update is invariant to a constant gradient scale except where √v̂ is near
eps (1e-8): in the M68 CONTROL phase-5 Adam states the median √v̂ is ≈ 7.6–8.0e-4 and only 0.2–0.4 % of parameters have
√v̂ < 10·eps (≈ 1 % have 0.1·√v̂ < 100·eps; ~1.1 % have zero second moment, i.e. never received gradient). So the clip
mostly re-weights minibatches against each other; the per-parameter step is set by lr (1e-4 here), not by the clip.

## What this means for the re-plan (supervisor's decision; not run)
H71's mechanism can only be tested by a step below the current one, e.g. lr 3e-5 (or a schedule decaying from 1e-4),
in the same M68 CONTROL recipe vs M68's committed CONTROL children — CP1 thresholds as briefed would apply unchanged.
Raising `max_grad_norm` alone would barely change Adam's steps (scale invariance above).

Seeds: none played. Sealed 43000–43099 / dev 42152–42167 untouched. Decisions: 0.
