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
