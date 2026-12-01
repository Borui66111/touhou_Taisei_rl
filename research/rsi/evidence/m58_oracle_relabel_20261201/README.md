# M58 / E26 — targeted oracle relabelling of the last 15 decisions before each training-rollout hit (lane B)

Brief: `claude/taisei-rsi-worker-brief-20261201-c.md`, task M58 (rank 2, parallel-safe). Driver:
`research/rsi/m58_oracle_relabel.py`; tests: `research/rsi/test_m58_oracle_relabel.py` (CI registered in both test
steps). Lane B.

## Preregistration (ledger event cited in `result.json` → `preregistration`)

**H58:** relabelling each training-rollout hit's last 15 pre-hit decisions with an oracle-safe action (loss weight 5)
reduces Stage 1 Easy deaths of the E24 students relative to an identical teacher-label DAgger continuation.

**Parents:** the three committed M54 children `evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_{48500,48600,48700}/model.pt`
(sha256 checked against that dir's SHA256SUMS), Adam state continued (lr 1e-3). Both arms start from the same parent
with the same seeds and RNG streams.

**CONTROL:** the M54 driver's Stage 1 iteration path, Stage 1 Easy only: 4 iterations × 25,000 decisions, β = 0, wall
mask on in the rollouts, v3-m3 labels (first argmax of `risk_aware_scores_geom(obs, raw, margin 3)`; on Stage 1 v3.1
≡ v3-m3), aggregate = these 4 iterations, refit after every iteration with `e7_dagger.fit` unchanged (4 epochs, batch
512, lr 1e-3, hard CE + 0.1 × CE(skill NONE)). **Written deviation (both arms): training episodes use a 20k cap**
(M54 used 10k). At 10k the rollouts stop before most of the stage-boss fight, where M57 located 116/152 Stage 1 hits
(17 of the 40 E24 primary-eval hits come after decision 10,000), and a 10,000-decision check rollout on 71600 had no
hit at all; 20k equals the evaluation cap. It changes both arms identically, so the single factor is unchanged.

**ORACLE:** identical, plus a relabel step before each fit. For every hit (alive → not-alive at one decision) in that
iteration's rollout, the states k = 1..15 before the hit (skipped and counted if before frame 0 or before the previous
hit's respawn end, M57's rule) are labelled by the M57 oracle: each of the 18 moves held 8 frames, then continuation
{v3-m3 teacher, the current student = the model that produced the rollout (mask on, argmax)} for H = 120
(`m25.continuation_policy`, alive_drop); student continuation only for teacher-fatal moves (exact for the safe set).
Label = the v3-m3 label if oracle-safe, else the best-scoring v3-m3 action among the safe actions (first maximum);
empty safe set → v3-m3 label kept and counted. **Window states with a non-empty safe set get loss weight 5** (all
others 1), weights normalised to mean 1 per minibatch, multiplying the per-sample movement CE (`fit_weighted`; the
skill term is unweighted as in `e7_dagger.fit`). Window 15 and weight 5 fixed a priori.
Interpretation stated before the run: "relabelled states" = window states whose label went through the oracle with a
non-empty safe set (kept or changed); states with an empty safe set keep weight 1.

**Seeds:** training 70500+ (48500), 71600+ (48600), 72700+ (48700), block width 800, fail-closed against dev
42152–42167, sealed 43000–43099, 47000–47999, 50500–58799 and 60500–69699 (M54 + E25; E25's actual blocks end at
69699). Evaluation: dev seeds only.

**Primary evaluation:** the M51/M54 eval path unchanged (`m54_stage3_curriculum.py episode`): Stage 1 Easy, 16 dev
seeds 42152–42167, 20k cap, mask on, deterministic argmax, skills NONE.

**Criteria (brief verbatim; per candidate ORACLE vs its own CONTROL; D = total deaths over the 16 episodes, C = clears):**
- SUPPORTED: ΣD(ORACLE) ≤ 0.75 × ΣD(CONTROL) over the 3 candidates AND D(ORACLE) < D(CONTROL) on ≥ 2/3 AND
  C(ORACLE) ≥ C(CONTROL) − 1 on every candidate AND Bombs 0 AND fatal outward-wall 0.
- FALSIFIED: ΣD(ORACLE) ≥ ΣD(CONTROL).
- otherwise INDETERMINATE; any incomplete candidate (failed or missing training or eval episode, budget stop) →
  INDETERMINATE.

**Report only (decided now):** relabelled-state count/share per iteration, label-change rate vs v3-m3 inside the
windows, empty-safe-set count, skipped offsets; M57 avoidable-error rate at k = 1 and k = 15 on each arm's eval hits
(continuations {v3-m3, the arm's child}; cap 0.6M oracle frames worst case for both arms together, else a fixed
sample of 30 hits per arm, seed 58); hits by segment / boss phase; clear-as-cap and mean alive; distinct first-hit
decisions; Stage 3 retention (Stage 3 Easy dev 42152–42159, 10k cap, vs the parent's committed M54 Stage 3 eval);
DATASET_CARD per arm and candidate (QA-12 collapsed near-tie field, relabel counts, oracle-fatal sample n = 100 =
50 window + 50 other states, M25_BESTOF_H120 lazy query of the training label and the v3-m3 label).

**Budget:** CONTROL ≤ 0.6M per candidate, ORACLE ≤ 2.4M per candidate (rollouts + relabel replays and oracle
frames + evaluation + card), hard stop 9.0M total; anatomy ≤ 0.6M oracle frames (worst case), replays charged to the
total. Written reason for the ORACLE size: one candidate-equivalent each, under the 5M soft limit. After ORACLE
iteration 1 the projection spent + 3 × (25,000 + iteration-1 relabel cost) + 320,240 + 80,120 must stay ≤ 2.4M,
else the candidate stops (INDETERMINATE), no silent subsampling. Every job ≤ 2 h.

**Pipeline checks before this preregistration** (`checks/`, `checks/checks.json`, `SHA256SUMS.prereg`), all PASS,
407,587 decisions (engineering; training seeds and the three dev-seed identity episodes only):
- (a) eval-path identity: each parent through `m54_stage3_curriculum.py episode` on 42152 (20k, mask on) reproduces its
  committed M54 Stage 1 trace, observer rows and report row for row (12,590 / 13,602 / 6,349 rows).
- (b) CONTROL iteration 0 (48500, 1,000 decisions) run twice → identical step logs; rollout → fit → rollout → fit chained
  through the work-dir state (seeds 70500 → 70501).
- (c) ORACLE iteration-0 rollout of 48600 (25,000 decisions on 71600–71601; 2 hits; it equals the real run's first
  rollout by construction): relabel of the first hit-window episode (71601): 30 window states, 15 kept / 15 changed /
  0 empty, 86,160 oracle frames (2.9k per state); a separate process with full 18 × 2 evaluation on 5 states gives the
  same safe sets 5/5; fork-vs-fresh fidelity 20/20 (6 student pairs).
- anatomy replay: `m57.replay` reproduces the committed M54 48600 / 42152 trace up to its first hit (9,196 rows) and runs
  the oracle there.
- Library sha256 `ddc2ad1f…` (local build; `validate_rebuilt_sim` PASS), nothreads shim `a8e7beee…`, torch 2.9.1+cu128 (CPU).
