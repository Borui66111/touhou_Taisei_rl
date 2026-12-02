# M60 / E27 — second Stage 3 DAgger round: targeted relabel (ORACLE) vs CONTROL (replicates M58's factor on Stage 3)

Brief: `claude/taisei-rsi-worker-brief-20261201-d.md`, task M60 (rank 3), dispatched by the supervisor (Cycle 22).
Driver: `research/rsi/m60_stage3_relabel.py` (reuses `m58_oracle_relabel.py` helpers and the `m54_stage3_curriculum.py`
label / episode code unchanged); tests: `research/rsi/test_m60_stage3_relabel.py` (CI registered in both test steps).
Worker A.

## Preregistration (ledger event cited in `result.json` → `preregistration`)

**H60 (relabel factor):** ORACLE survives Stage 3 Easy longer than CONTROL.
**H60b (round effect, scoreboard):** the better arm improves Stage 3 over the M54 parents while keeping Stage 1.

**Parents:** the three committed M54 children `evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_{48500,48600,48700}/model.pt`
(sha256 checked against that dir's SHA256SUMS), TSKILL3 v1 (`e23_tskill3_aux.install_tskill3`), Adam state continued
(lr 1e-3 checked). Not the M58 children (they lost 27–45% of Stage 3).

**CONTROL:** the M54 iteration path, **4 iterations × 25,000 decisions in the order Stage 3, Stage 1, Stage 3, Stage 1**
(iteration index 0–3), β = 0, wall mask on in the rollouts (the student executes the argmax of its wall-masked
logits), **v3.1 labels on Stage 3** (`m54.v31_label`: first argmax of `risk_aware_scores_geom(obs, raw, margin 3,
velocity_mode='fd_nomove')`, M49 raw plumbing) and **v3-m3 labels on Stage 1** (`m58.v3m3`), training caps **Stage 3
10k (as M54), Stage 1 20k (as M58)**, aggregate = these 4 iterations, refit after every iteration with `e7_dagger.fit`
unchanged (4 epochs, batch 512, lr 1e-3, hard CE + 0.1 × CE(skill NONE)).

**ORACLE:** identical, plus M58's relabel step **on the two Stage 3 iterations only** (index 0 and 2). Hits =
alive → not-alive at one decision (the alive-flag rule of M58 / M59). If an iteration has more than 10 hits, a fixed
random subset of 10 is relabelled (`random.Random(60 + iteration index).sample` of the hits sorted by (episode seed,
decision); seeds 60 and 62) and the rest are counted. For each relabelled hit, the decision states k = 1..15 before
it (M57/M58 skip rules: before frame 0, or before the previous hit's respawn end) get the M58 oracle
(`m58.oracle_state`): each of the 18 moves held K = 8 frames, then a continuation for H = 120 frames
(`m25.continuation_policy`, alive_drop) from the set **{v3.1 teacher (unmasked first argmax, the M59 path), the
current student = the model that produced the rollout (mask on, argmax)}**; the student continuation runs only for
teacher-fatal moves (exact for the safe set). Label: the v3.1 label if oracle-safe, else the highest-v3.1-scoring
oracle-safe action (first maximum); empty safe set → v3.1 label kept and counted. **Relabelled states (non-empty safe
set) get loss weight 5**, all others 1 (Stage 1 states included), normalised to mean 1 per minibatch, multiplying
the per-sample movement CE (`m58.fit_weighted`, skill CE unweighted). Window 15, weight 5 and the 10-hit cap are fixed
a priori (no tuning). A longer window (M59) is deferred so that this task stays a replication of M58's factor.

**Training seeds:** 73600+ (48500), 74700+ (48600), 75800+ (48700), block width 800; Stage 3 and Stage 1 iterations
draw from the same block in order (one seed counter per parent). Fail-closed against dev 42152–42167, sealed
43000–43099, 47000–47999, 50500–58799, 60500–69699 and M58's 70500–73499.

**Primary evaluation:** the M54 episode child unchanged (`m54_stage3_curriculum.py` `cmd_episode`, wrapped so that its
Stage 3 seed list is the 16 dev seeds): **Stage 3 Easy, 16 dev seeds 42152–42167, 10k cap**, wall mask on,
deterministic argmax, skills NONE. **S = mean over the 16 episodes of the episode's alive frames; an episode
truncated at the 10k cap counts 10,000** (Stage 3 has no clears at 10k). Also **Stage 1 Easy, 16 dev seeds, 20k cap**
(M51/M54 path): clears C and deaths D.

**Criteria (brief verbatim):**
- **H60 SUPPORTED:** all of: ΣS(ORACLE) ≥ 1.10 × ΣS(CONTROL) over the 3 candidates; S(ORACLE) > S(CONTROL) on ≥ 2/3;
  Stage 1 C(ORACLE) ≥ C(CONTROL) − 1 on every candidate; Bombs 0; fatal outward-wall 0 (both over all primary
  episodes, Stage 3 and Stage 1, of both arms).
- **H60 FALSIFIED:** ΣS(ORACLE) ≤ ΣS(CONTROL).
- Otherwise INDETERMINATE; any incomplete candidate → INDETERMINATE.
- **H60b SUPPORTED** (per arm, decided now): the arm's mean of S over 42152–42159 (3 candidates × 8 seeds) ≥ 1.10 ×
  6,638.1 (= 7,301.91; the brief rounds to 7,301.9; the M54 parents' 8-seed arm mean) **and** Stage 1 clears ≥
  parent − 2 on every candidate (parents 16 / 13 / 14). **FALSIFIED:** arm 8-seed mean ≤ 6,638.1. Else INDETERMINATE;
  an incomplete arm → INDETERMINATE. (Comparisons are done exactly with rationals: S values are multiples of 1/16.)

**Report only (decided now; QA-16):**
- ORACLE vs parent and CONTROL vs parent (S on 42152–42159, Stage 1 C and D) next to every verdict.
- First divergent decision between the arms per eval seed (both stages) and per training iteration; distinct
  first-hit decisions per candidate (F2).
- Relabel counts per iteration (hits, hits capped by the 10-hit rule, window states, kept / changed / empty, skipped
  offsets).
- Post hoc, labelled as such: the M58 (Stage 1 ΣD) and M60 (Stage 3 ΣS) relabel contrasts side by side as two
  independent single-run replications.
- Mechanism: M59 avoidable-error rate at k = 1 and 15 on a fixed sample of 30 Stage 3 eval hits per arm
  (`random.Random(60).sample` of the arm's sorted (candidate, seed, hit) list), continuations {v3.1, that candidate's
  final model}; cap 500,000 oracle frames for both arms together (jobs alternate arms; a job whose worst case no longer
  fits is skipped and counted).
- Laser-proximate share of the Stage 3 eval hits (M54: the committed `m7.classify_fatal` class) for every hit, and
  NOMOVE / laser within 48 px at the hit decision's pre-step state (M59 definition) on the anatomy sample.
- DATASET_CARD per arm and candidate: QA-12 collapsed near-tie fields (on the training-label teacher's scores),
  relabel counts, oracle-fatal sample n = 100 = 50 states inside the k = 1..15 windows of the (capped) Stage 3 hits +
  50 other pre-step-alive vulnerable states (seed 6060), `M25_BESTOF_H120` lazy query of the training label and the
  teacher label (v3.1 on Stage 3 states, v3-m3 on Stage 1) via `e13b` with the state's stage and training cap.

**Budget:** CONTROL ≤ 600,000 decisions per candidate incl. eval; ORACLE ≤ 2,000,000 per candidate (rollouts + relabel
replays and oracle frames + eval + card); **hard stop 8,000,000 total including these pre-registration checks**
(the run's cap is 8,000,000 − checks). Every job is reserved at its worst case and starts only if the caps hold.
After ORACLE iteration index 0: if spent + 3 × 25,000 + (iteration-0 relabel cost) + 480,480 (worst-case eval) >
2,000,000, that candidate stops (INDETERMINATE by rule, no silent subsampling).

**Run time (written reason, brief: ≤ 2 h per job, never > 4 h):** a Stage 3 env step costs ≈ 7.6 ms here (measured),
so one ORACLE candidate needs ≈ 2.5–3 h of single-core compute (two Stage 3 relabel steps of ≈ 0.55M oracle frames at
≈ 200 frames/s, 4 rollouts, 32 eval episodes, card). Every native child process is ≤ 2 h (timeout); the six candidate
chains share the session's 2 cores through a priority slot pool (ORACLE work first; scheduling only), so the whole run
is expected to take ≈ 4–5 h of wall time. No candidate's compute is projected above 4 h.

**Next step by verdict (brief, fixed):** H60 SUPPORTED → the relabel becomes the default for the next Stage 3 round and
enters the anchored-PPO line as a weighted aux CE; QA-16 can close as replicated. H60 FALSIFIED → retire
hindsight/late-window relabelling; next Stage 3 rounds use plain v3.1 DAgger. INDETERMINATE → no further relabel
replicates; plain DAgger continues, relabel deferred. H60b SUPPORTED → the better arm is a Stage 3 scoreboard
improvement (candidate for a later G2 milestone on Stage 3).

## Pipeline checks before the preregistration (`checks/checks.json`, `SHA256SUMS.prereg`)

All PASS (`checks.json` → `all_pass: true`), **454,585 decisions** (counted inside the 8.0M hard stop). Library
sha256 `04a80495…71a5` (local `build_rebuilt_sim.sh` + shared SDL3 taisei-3.4.12; `validate_rebuilt_sim` PASS),
nothreads shim `a8e7beee…`, torch 2.9.1+cu128 (CPU), Python 3.13.

- **(a) Eval-path identity:** each parent through this driver's episode child (= M54's `cmd_episode`) on dev 42152
  reproduces its committed M54 trace, observer rows and report row for row, **6/6**: Stage 3 (10k) 5,395 / 9,239 /
  5,750 rows, Stage 1 (20k) 12,590 / 13,602 / 6,349 rows (48500 / 48600 / 48700).
- **(b) Determinism and chaining:** CONTROL iteration 0 (48500, Stage 3, 1,000 decisions) run twice → identical step
  logs; rollout → fit → rollout (Stage 1) → fit chained through the work-dir state (seeds 73600 → 73601; iteration 0
  on Stage 3, iteration 1 on Stage 1).
- **(c) Relabel step** on the ORACLE iteration-0 Stage 3 rollout of 48500 (25,000 decisions, seeds 73600–73603, 3
  completed episodes, **10 hits** → all 10 selected, 150 window states): the first hit's window (episode 73600, hit at
  decision 872): 15 states, 0 kept / **15 changed** / 0 empty, 53,640 oracle frames (3.6k per state, 251 s); an
  independent process with the full 18 × 2 evaluation on 5 window states gives identical safe sets **5/5**; fork-vs-
  fresh fidelity **20/20** (6 student pairs). That window has no collision-active laser, so (supplement,
  `checks-laser` / `checks-laser2`) further windows were relabelled in hit order (2134, 2691, 4126: no laser), a
  replay-only scan of all 10 windows found collision-active lasers in the windows of hits 8944 (episode 73601) and
  8941 (73602) (15/15 states, up to 16 active lasers); the 73601/8944 window was relabelled (13 kept / 2 changed / 0
  empty) and fork-vs-fresh fidelity on **5/5 laser-state pairs** (2 student) is equal. Across the 5 relabelled
  windows (75 states): 3.1k oracle frames per state.
- **Anatomy replay:** the anatomy child replays the committed M54 48500/42152 Stage 3 eval trace to its first hit
  (4,439 rows checked pre and post) and labels state 4,437.

Cost projection from the checks: ≈ 10 hits per Stage 3 iteration × 15 states × 3.1k frames ≈ 0.47M + replays per
relabel step → ORACLE ≈ 0.1M rollouts + 2 × ≈ 0.5M relabel + ≈ 0.3M eval + card ≈ 1.5M per candidate (≤ 2.0M);
CONTROL ≈ 0.45M (≤ 0.6M). SGT-day 2026-12-03: 0 before this task; checks 0.45M + run ≤ 7.55M ≤ 8.0M ≪ 45M.

## Result (run 2026-12-03 00:54–05:02 SGT; `result.json`, `SHA256SUMS`; `m60_stage3_relabel.py recompute` → result, cards and relabel reproduced, 0 manifest mismatches)

All 6 candidates trained and evaluated in full (0 failed or skipped jobs). All three ORACLE iteration-0 projections
passed (1.47M / 1.56M / 1.52M ≤ 2.0M). The run's ORACLE-48500 iteration-0 rollout is byte-identical to the check
rollout.

### H60 (relabel factor): **INDETERMINATE** (by the preregistered rule)

| parent | S CONTROL (16 seeds) | S ORACLE | ORACLE − CONTROL | seeds ORACLE longer / shorter | Stage 1 C CONTROL / ORACLE |
|---|---|---|---|---|---|
| 48500 | 5,860.94 | 6,584.13 | +723.19 | 10 / 6 | 16 / 16 |
| 48600 | 6,983.38 | 7,183.50 | +200.13 | 9 / 7 | 12 / 15 |
| 48700 | 7,321.44 | 7,331.38 | +9.94 | 7 / 9 | 16 / 16 |
| **Σ** | **20,165.75** | **21,099.00** | ratio **1.046** | | 44 / 47 |

- ΣS(ORACLE) ≥ 1.10 × ΣS(CONTROL): **no** (1.046 < 1.10) → not SUPPORTED.
- ΣS(ORACLE) ≤ ΣS(CONTROL): no → not FALSIFIED.
- S(ORACLE) > S(CONTROL) on 3/3; Stage 1 C(ORACLE) ≥ C(CONTROL) − 1 on every candidate; Bombs 0; fatal outward-wall 0.
- Every Stage 3 primary episode ended in game over (3 deaths each; 0 truncations at 10k).

### H60b (round effect, per arm)

| arm | mean S on 42152–42159 | vs 6,638.1 (parents) / 7,301.91 (threshold) | Stage 1 clears vs parent − 2 (14 / 11 / 12) | verdict |
|---|---|---|---|---|
| ORACLE | 6,719.79 | +1.2% / below | 16 / 15 / 16 ✓ | **INDETERMINATE** |
| CONTROL | 6,077.67 | −8.4% | 16 / 12 / 16 ✓ | **FALSIFIED** |

### Report only (decided before the run)

- **vs parent (S on 42152–42159; Stage 1 C, D):** ORACLE 0.814 / 1.004 / 1.298 of the parent's Stage 3 S (−1,407 /
  +30 / +1,623), Stage 1 clears 16 / 15 / 16 (parents 16 / 13 / 14), deaths 10 / 12 / 9 (parents 7 / 20 / 13).
  CONTROL 0.692 / 0.943 / 1.191 (−2,327 / −391 / +1,037), clears 16 / 12 / 16, deaths 8 / 23 / 19. Stage 1 deaths
  ΣD ORACLE 31 vs CONTROL 50 (parents 40); clear-as-cap ORACLE 20,000 / 19,450 / 20,000, CONTROL 20,000 / 17,854 /
  20,000.
- **First divergence between the arms:** training iteration 0 rollouts identical (the relabel acts on the first fit);
  iterations 1–3 diverge at decisions 269–375. Primary Stage 3 evals diverge at decision 290 on all 48 seed pairs, Stage 1
  evals at 350–377, all before the first hit (Stage 3 ≥ 739, Stage 1 ≥ 2,010), so (as in M58, QA-16) each seed pair compares different trajectories.
- **F2:** distinct Stage 3 first-hit decisions 16 / 16 / 16 (CONTROL), 16 / 15 / 15 (ORACLE).
- **Relabel counts (ORACLE, Stage 3 iterations 0 / 2):** 48500: hits 10 / 11 (capped 0 / 1), window states 150 / 150,
  kept 75 / 58, changed 75 / 83, empty 0 / 9; 48600: hits 11 / 6 (capped 1 / 0), 150 / 90 states, kept 77 / 37,
  changed 73 / 47, empty 0 / 6; 48700: hits 9 / 12 (capped 0 / 2), 135 / 150 states, kept 84 / 51, changed 51 / 86,
  empty 0 / 13. 0 skipped offsets. Weighted (relabelled) states 291 / 234 / 272 of 100,000 (0.23–0.29%). Rollout hits
  per iteration (S3, S1, S3, S1): CONTROL 10/2/12/0, 11/3/10/1, 9/3/9/1; ORACLE 10/3/11/2, 11/2/6/4, 9/1/12/1.
- **Post hoc (labelled): pooled relabel contrast as two independent single-run replications:** M58 Stage 1 ΣD ORACLE
  39 vs CONTROL 56 (ratio 0.696, favours ORACLE); M60 Stage 3 ΣS 21,099 vs 20,165.75 (ratio 1.046, favours ORACLE).
  Same sign twice; M60's effect is below its preregistered 10% bar.
- **Mechanism (M59 anatomy, 30 sampled Stage 3 eval hits per arm, random.Random(60); 48 jobs, 376,252 oracle frames ≤
  500,000, 0 skipped):** avoidable error at k = 1: CONTROL 22/30 (0.73), ORACLE 27/30 (0.90); at k = 15: 14/30 (0.47)
  vs 15/30 (0.50). Trapped (empty safe set) at k = 1: 4 vs 1; at k = 15: 4 vs 0. The relabel did not lower the
  late-error rate on Stage 3 (unlike M58's Stage 1 26/30 → 13/30 at k = 1).
- **Proximity at the hit decision (anatomy sample, M59 definition):** NOMOVE within 48 px 4/30 (CONTROL) vs 7/30
  (ORACLE); collision-active laser within 48 px 2/30 vs 4/30. Laser-proximate deaths (M54 rule, over
  all 48 Stage 3 eval deaths per candidate): CONTROL 0 / 0 / 0, ORACLE 0 / 0 / 1.
- **DATASET_CARDs** (one per arm and candidate, `*/DATASET_CARD.json`; 0 card label jobs missing): oracle-fatal sample
  (M25_BESTOF_H120, n = 50 window + 50 other): window-state teacher-label fatal rate 0.57 / 0.58 / 0.49 (CONTROL) and
  0.57 / 0.49 / 0.66 (ORACLE, v3.1 labels), ORACLE training labels 0.21 / 0.23 / 0.37; other states 0.00–0.04 both
  arms. Stay share 0.48–0.51; QA-12 collapsed near-tie < 1: 0.60–0.61, < 0.01: 0.006–0.010; label change vs teacher
  0 (CONTROL), 0.12–0.16% (ORACLE).

**Decisions:** run 6,800,015 (CONTROL 539,662 / 561,426 / 567,948; ORACLE 1,548,382 / 1,384,066 / 1,564,801; anatomy
633,730 incl. replays) + checks 454,585 = **7,254,600** ≤ 8.0M hard stop. Wall time 4 h 08 min on 2 cores.

**Next step by the brief's fixed rule (INDETERMINATE):** no further relabel replicates; plain v3.1 DAgger continues,
relabel deferred. H60b: neither arm is a Stage 3 scoreboard improvement (ORACLE INDETERMINATE, CONTROL FALSIFIED).
