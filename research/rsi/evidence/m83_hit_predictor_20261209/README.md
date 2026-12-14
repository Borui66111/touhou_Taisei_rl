# M83 (G6 LONG, lane B) — learned hit predictor on the student's own observation

Brief: `claude/taisei-rsi-worker-brief-20261209-e.md` task M83 (rank 3, supervisor Cycle 50; M81's preregistered
fallback). Driver `research/rsi/m83_hit_predictor.py`, tests `research/rsi/test_m83_hit_predictor.py`. No core module
changed (`oracle_lookahead.py`, `obs_tskill3.py`, `torch_ppo.py` untouched; M77's `hold_continuation` unchanged and
imported). The fan-out planner (`research/rsi/fanout/plan.py`) gains the entry `m83_hit_predictor.py` with modes
`m83-rollouts` / `m83-labels` (orchestration only).

## Preregistration (whole task; written before any rollout / label / training on M83 seeds)

**Hypothesis H83 (brief, verbatim):** the TSKILL3 v1 observation the students already consume contains enough
information to predict per-action hits much better than its analytic first-hit features; a small learned head makes the
obs-only shield reliable.

**Data (oracle labels at training time only):** the 3 M63 E28r children (`e28r_s3ppo_of_<p>/model.pt`, sha256 vs M63
SHA256SUMS; TSKILL3 v1 students) play Stage 3 Easy (difficulty 1) 10k cap through `torch_ppo.evaluate` exactly as
M54 / M61 / M81 (wall mask on, deterministic argmax, skills NONE, reward preset v2.1 report-only, TSKILL3 v1 installed by
`m54._install`). **Train seeds 116000–116029** (48500: 116000–116009, 48600: 116010–116019, 48700: 116020–116029);
**held-out 117000–117011** (4 per child, same order). A read-only spy records per decision: action, digest after the
step, alive, invulnerable, the v1 predicted first-hit frame per action decoded from the policy's own input x[552:570],
nearest collision-active laser distance.
**State sampling (fixed now):** eligible = alive, not invulnerable, k > 0. Pools sorted by (child index, seed, k).
`numpy.random.default_rng(8300)`, draws in this order, all without replacement: 1,500 train **hazard-proximate**
(some action's v1 predicted first hit ≤ 60, i.e. any x[552:570] > 0); 1,500 train **uniform** over the eligible train
decisions not already drawn; 300 held-out hazard-proximate; 300 held-out uniform over the remaining eligible held-out
decisions. → 3,000 train + 600 held-out states.
**Labels:** M77's committed 18-action hold-60 fork ground truth (code unchanged: `m77_laser_tti.hold_continuation`
bound as `oracle_lookahead.continuation`, `fork_lookahead(env, obs, 0..17, 1, 'alive_drop')` in a single-threaded shim
process) = first-hit frame per action (None = no hit within 60). Each label process replays the committed rollout in the
policy's environment (digest checked at every decision) and stores at each selected state the exact 612-feature policy
input (`torch_ppo.skill_features`, float32 bytes); its x[552:570] must decode to the rollout's v1 predictions (fail
closed). **Fidelity (DATASET_CARD):** 20 states (`default_rng(8303)` over the 3,600 in selection order), one action each
(the action with the earliest true hit, else action 0): a fresh plain process (no shim, no fork) replays to the state and
holds the action; digest-sequence sha256 and hit frame must equal the fork child's (20/20 required for the dataset to be
used; otherwise CP1 is an infrastructure failure, not evidence).
**Fan-out:** rollouts and labels may run on GitHub-hosted runners (one job per child; job specs
`m83-rollouts-20261209`, `m83-labels-20261209`; CPU vendor recorded in `runner_job.json`; outputs committed back and
their manifests re-checked before use). Rollouts include the policy forward (per-vendor numerics, F0′): they are data;
labels re-simulate the committed actions (simulator-only, vendor-independent).

**Model (fixed now):** MLP 612 → 256 → 256 → 18 (ReLU), sigmoid outputs = P(hit within 30 frames | hold action a);
inputs standardised with the fit-portion mean / std (std < 1e-6 → 1); CPU torch single thread,
`torch.manual_seed(8302)`; Adam lr 1e-3, batch 256, BCE, up to 200 epochs; early stopping (patience 20) on the
**slice = train states with selection index % 10 == 0** (300 states; never held-out); the best-slice-loss weights are
kept. **Operating threshold (fixed on the slice):** F = TSKILL3 v1's false-alarm count on the slice (v1 predicts a hit
iff its predicted first-hit frame is 1..30); τ = the (F+1)-th largest learned probability among the slice's
true-negative (state, action) pairs (0 if fewer); learned predicts a hit iff p > τ (so its slice false alarms ≤ F, = F
without ties). Truth everywhere: fork first-hit frame ≤ 30.

| CP | Content | Pass (all) | Cost |
|---|---|---|---|
| 1 | Held-out 600 states × 18 actions, hit within 30 frames | learned misses ≤ 0.60 × TSKILL3 v1 misses AND learned false alarms ≤ 1.10 × TSKILL3 v1's; report AUC, calibration, errors by M54 fatal class | ≤ 6.0M (labels) |
| 2 | Closed loop, Stage 3 Easy 10k, 117500–117515, 3 E28r children: LEARNED-SHIELD (M81 rule, predictor swapped) vs NONE (+ M81 SHIELD as a report arm) same seeds | LEARNED arm-mean alive ≥ 1.08 × NONE; ≥ 2/3 children improve; no child < 0.97×; Bombs 0; if M81 CP2 passed: also ≥ 1.03 × M81 SHIELD | ≤ 1.5M |
| 3 | Dev eval as M81 CP3 (incl. the 42160–42167 split) with LEARNED-SHIELD | **SUPPORTED** = M81 CP3 criteria. **FALSIFIED:** CP1 FAIL, or CP2/CP3 Stage 3 < 1.00× NONE / M63 | ≤ 1.5M |

(The table is the brief's, verbatim.) Else INDETERMINATE. SUPPORTED → auditor DEEP (new labelling / training method)
before it counts; next = distil the shield into the policy.

**CP1 details (fixed now):** pairs = 600 × 18 = 10,800; misses / false alarms counted per (state, action). "M54 fatal
class" per held-out state is reported with the proxy available per state: laser-proximate (a collision-active laser
segment within 100 px, M77's rule) vs not, and hazard-sampled vs uniform-sampled. Unambiguous (G7 self-continuation):
both ratio conditions clear by > 2 % relative.
**CP2 rule (fixed now; code added before any CP2 episode):** LEARNED-SHIELD at every decision: p = the predictor's 18
probabilities on the policy's exact input x (captured by M81's read-only forward hook); a* = the policy's chosen action
(argmax of its wall-masked logits, asserted equal to evaluate's action, fail closed); if p(a*) > τ and some valid
(unmasked) action has p ≤ τ, play the valid action of lowest p (ties: the policy's logit order, then lower index); else
a*. Episodes, harness, episode value (alive frames, 10k truncation = 10,000), Bombs, arm means and the per-child rule
are M81's CP2 (`m81_tti_shield.cp2_rule`), on fresh seeds 117500–117515 with three arms per child (NONE, LEARNED,
M81 SHIELD(h* = 30) report arm). The "≥ 1.03 × M81 SHIELD" condition applies iff M81's CP2 verdict is PASS.
Unambiguous: every condition clears by > 2 % relative (≥ 1 count for the improved-children count).
**CP3 (fixed now):** dev seeds 42152–42167, LEARNED-SHIELD only: Stage 3 Easy 10k (48 episodes), Stage 1 Easy 20k guard
(48), Stage 1 Normal 20k report (48). SUPPORTED iff Stage 3 arm mean ≥ 1.08 × 6,754.979 = 7,295.377 AND Stage 1 Easy
clears ≥ 47/48 with deaths ≤ 24 AND the Stage 3 arm mean on 42160–42167 ≥ 6,959.667 (M63 E28r on those seeds; M81
addendum T-20261128-251). FALSIFIED iff CP1 FAIL, or CP2 LEARNED < 1.00 × NONE, or CP3 Stage 3 arm mean < 6,754.979.
CP3 hard stop 1.5M: Stage 3 (≤ 0.48M) and the Easy guard (≤ 0.96M) first; the Normal report runs only while the
reservation still fits (report only; disclosed if cut). CP3 runs only after an unambiguous CP2 pass.
**Mechanism (report):** override rate on alive states, share of overrides followed by a hit within 60 decisions, hits by
class, freeze / jitter (action-change rate, stay share) LEARNED vs NONE.
**Fallback (brief, verbatim):** CP1 FAIL → the student's observation itself lacks the hazard information (next: richer
observation, not briefed). CP2 FAIL with CP1 PASS → prediction is not the limiter; the action choice is (report).
**Seeds:** lane-B block 116000–117999 (free: `checks/seed_scan.json`): train 116000–116029, held-out 117000–117011,
closed loop 117500–117515, check seed 116500. Dev 42152–42167 only in CP3. Lane A's 104000–109999 and sealed seeds
untouched.
**Budget:** M83 ≤ 9M (labels line ≤ 6.0M incl. rollouts ≤ 0.43M, replays, lookahead ≤ 3.9M and fidelity; CP2 ≤ 1.5M;
CP3 ≤ 1.5M), ≤ 2 worker runs, by 2026-12-13 18:00 SGT; hard stops enforced by budget files.

**Checks before this preregistration (`checks/`):** seed scan → block 116000–117999 free; pipeline check on check seed
116500 with child 48500: rollout 5,633 decisions (3 deaths; 4,382 hazard decisions), label of 4 states (2 hazard,
2 uniform by `default_rng(8399)`): replay digests equal, x is 612-dim and its TTI block equals the rollout's at all 4,
forks 3,848 frames; fresh-process fidelity 2/2 match. 19,112 decisions; not used by any criterion.

## Data (as preregistered)

- **Rollouts** (fan-out run 48308816840, `research/rsi/fanout/results/m83-rollouts-20261209/`, manifests checked):
  42 episodes, 298,161 decisions; runners Intel Xeon Platinum 8370C (48500) / AMD EPYC 9V45 (48600) / AMD EPYC 7763
  (48700). Eligible pools: train 183,092 (hazard 155,083), held-out 94,126 (hazard 80,797).
- **Selection** `cp1/selection.json` (`default_rng(8300)`): 3,000 train (1,500 hazard + 1,500 uniform) + 600 held-out
  (300 + 300); 48500 1,097 / 48600 1,296 / 48700 1,207 states.
- **Labels** (fan-out run 48312764149, `results/m83-labels-20261209/`): 3,600 states × 18 hold-60 forks; every replay
  digest equal; x[552:570] of the stored policy input = the rollout's at every state; **fidelity 20/20** fresh-process
  matches. 3,563,851 decisions incl. fidelity; runners AMD EPYC 9V74 / Intel Xeon 6975P-C ×2.
- `DATASET_CARD.json`: hit-within-30 pairs train 10,385 / 54,000 (2,426 of 3,000 states have one), held-out 2,116 /
  10,800 (485 of 600); held-out laser-proximate states 62.

## CP1 result — **FAIL (misses condition)** → M83 FALSIFIED per the preregistration (CP1 FAIL)

`cp1/cp1.json` (`m83_hit_predictor.py recompute` → cp1_reproduced true), model `cp1/predictor.pt`, training log
`cp1/train.json`. Training: early stop after 33 epochs (best slice loss 0.2258 at epoch 13; train BCE fell to 0.013
while the slice loss rose → strong over-fitting at 2,700 fit states). Threshold on the slice: v1 false alarms F = 184 →
τ = 0.5678 (slice: learned misses 330 vs v1 197 at equal false alarms 184).

| held-out 600 × 18 = 10,800 pairs (2,116 true hits ≤ 30) | misses | false alarms |
|---|---|---|
| TSKILL3 v1 (first hit 1..30) | 434 | 399 |
| learned (p > τ) | **837** (1.93× v1; needed ≤ 0.60× = 260.4) | 399 (1.00×; ≤ 1.10× = 438.9) |

**Verdict: CP1 FAIL → H83 FALSIFIED** (brief: "FALSIFIED: CP1 FAIL"). No CP2 / CP3 episode was run (no closed-loop
seed 117500–117515 and no dev seed played).
**Report only:** ranking quality is higher for the learned head (AUC 0.935 vs v1's 0.905 using 1 − t/60 as v1's
score), and it is reasonably calibrated (bins: mean p 0.01 → hit rate 0.02 … mean p 0.96 → 0.90), but at v1's
false-alarm level it misses twice as many hits: v1's analytic first-hit rule is a sharp, nearly free feature at the
30-frame operating point and the MLP, trained on 2,700 states, does not reproduce it. By state class (misses / false
alarms, learned vs v1): laser-proximate 154 / 41 vs 96 / 72; not laser-proximate 683 / 358 vs 338 / 327; hazard-sampled
452 / 233 vs 250 / 236; uniform-sampled 385 / 166 vs 184 / 163.
**Fallback (brief, verbatim):** CP1 FAIL → the student's observation itself lacks the hazard information (next: richer
observation, not briefed). Note for the supervisor (inferred, not tested): the higher AUC suggests the information is
partly there and the limiter is data / inductive bias — e.g. a residual head on top of v1's rule (predict corrections
to t), or ~10× more labelled states; any of these would need a new brief and preregistration.
**Decisions M83:** checks 19,112 + rollouts 298,161 + labels incl. fidelity 3,563,851 = **3,881,124** of 9M (labels line
≤ 6.0M); worker runs 1 of ≤ 2.
