# Taisei RSI automation: pilot state

## Purpose
A bounded GitHub Actions pilot verifies that the genuine pinned Taisei simulator can be built, executes a 300-frame authentic-native smoke test, runs 1,024 PPO training decisions for a skill-aware model, and evaluates that checkpoint against random and geometric-heuristic policies on the same four **development** seeds (42100-42103).

## Scope and safeguards
- Research branch: `research/rsi-automation-v1`; base snapshot: `d463a2fd`.
- Workflow: `.github/workflows/taisei-rsi-pilot.yml`.
- Entry point: `research/rsi/run_pilot.sh`; result validation: `research/rsi/summarize_pilot.py`.
- Actual Taisei native library is mandatory; the job aborts on build/load/smoke failure. No toy fallback.
- Native simulator pinned via `my_test/UPSTREAM.lock`.
- This is **NOT** autonomous parameter search, a promotion decision, or proof of RSI improvement. It establishes working automation and comparable evidence.
- Final sealed seeds **43000-43099 are never evaluated or trained on**.
- The small 4-seed evaluation is diagnostic only; it cannot support a robust improvement claim.
- No secrets, tokens, or write access required by the workflow; GitHub Action has `contents: read`.
- Artifacts retained 14 days; copy meaningful results to permanent versioned evidence if research requires retention.
- The current skill-action mask is known to exclude early discharge of an already active Power Surge; fixing that behavior and reward-scale calibration should precede *scientific* RSI model comparisons.
- Do not automatically promote any pilot model to the champion.

## Operational steps
1. In GitHub Actions, open *Taisei RSI pilot (native, fail closed)* on the research branch.
2. Inspect failures in `native_build.log`, `native_smoke.log`, `pilot_training.stdout.log` in that order.
3. Verify `summary.json` and the generated checkpoint hash before making any claims.
4. Once infrastructure passes, add controlled one-factor experiments with matched seeds, multiple independent training seeds, explicit model identity, and champion non-regression checks.
5. Keep all RSI candidate comparisons on a development branch and do not touch `main` or final seeds.

## Current state
- Prior native smoke failed at SDL3 configuration because X11/Wayland development headers were missing. The research pilot now installs those development packages, but **successful build and training remain unverified until Actions completes**.
- The current agent-side container cannot directly compile the engine; the GitHub runner is the execution backend.

## Build troubleshooting 2026-10-25

- GitHub Actions run 40122026719 reached SDL3 CMake but failed due missing XTEST development package (`libxtst-dev`). No smoke or PPO run completed.
- Targeted workflow dependency fix: commit `48493153b9dc7dc5f2d6911c31b740fa9c611160` on `research/rsi-automation-v1`; subsequent run still needs native build/smoke/train verification.
- New independent competence research branch `research/rsi-competence-v1` contains the skill-oriented design and descriptive comparison evaluator. It must not overwrite this runtime branch or reuse the sealed final seeds.

## SDL3 static/PIC native build follow-up — 2026-10-25

- Repaired XTEST dependency run 40122420549 proceeded past SDL3 CMake and failed when Meson refused non-PIC `SDL3_static` while linking `libtaisei_sim.so` (pinned wrapper forces static SDL).
- Added `research/rsi/build_native_with_shared_sdl3.sh`: builds the SDL source tag named in Taisei's wrapper as an external **shared** library in the temporary CI runner, without modifying the pinned game source checkout. `run_pilot.sh` now supplies the package path and runtime loader path.
- Run 40122713708 is the first attempt of the shared-SDL workaround. Its native smoke, training and results are **unverified** until its job actually completes.

## User-directed canonical branch policy — 2026-10-25

- **Default for ALL future Taisei RSI development:** `research/rsi-automation-v1` (the branch containing this file).
- Standing instructions are in `research/rsi/BRANCH_POLICY.md`: **do not create an experimental branch** absent a verified technical reason documented in the trajectory, with an integration plan and review where consequential.
- Prior work in `research/rsi-easy-curriculum-fix`, `research/rsi-competence-v1`, `research/rsi-meta-controller-v1` and other experiment branches is historical source/evidence, **not automatically merged** into this currently older branch. Before reusing fixes, carefully review and integrate compatible, verified changes into this selected branch without rewriting history.
- Daily autonomous RSI research and hourly milestone monitor have both been updated to target this canonical branch. Check GitHub Actions branch triggers after each workflow integration.

## 2026-10-26 — E2 prediction-based defensive movement research (pending native comparison)

- **Research hypothesis:** published no-skill PPO policies exhibit strong boundary-pushing proxies and limited responsiveness; a transparent native-observation-only risk teacher with explicit projected collision and wall penalties may produce better native survival than the current geometric heuristic. No gain has yet been measured.
- **Source:** `research/rsi/risk_aware_teacher.py`; source-only guard tests: `test_risk_aware_teacher.py`, `test_e2_teacher_compare.py`. Tests passed in workflow [40212565935](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40212565935). This is not gameplay validation.
- **Native protocol:** `research/rsi/run_e2_teacher.sh`, `research/rsi/e2_evaluate_teacher.py`, `research/rsi/e2_compare_teacher.py`, workflow `.github/workflows/rsi-e2-teacher.yml`. Genuine pinned Taisei Stage1 Easy, Reimu A, 16 development seeds 42100-42115, equal initial conditions, no neural skill head or Bomb/Special actions, fixed controller coefficients, 60-minute job budget, no auto-promotion or sealed final seeds.
- **Active gate:** [native pilot 40212525844](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40212525844) was still in progress at latest inspection. Do **not** start the E2 native comparison while another native job is active.
- **CI failure diagnosed:** previous native pilot [40211694671](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40211694671) failed resource packing because installing `zstandard` did not satisfy Taisei's `backports.zstd` import. The canonical pilot workflow now installs/tests `backports.zstd` and **only responds to an explicit `PILOT_RUN_REQUEST.md`**, avoiding native builds after ordinary research edits. The ongoing older job predates this repair and can still fail.
- **Next:** after any active native job finishes, submit `E2_TEACHER_RUN_REQUEST.md` on this same branch to launch the reproducible E2 native evaluation, check the result artifacts and append observed outcomes. If teacher is better, study controlled distillation/auxiliary policy training as a separate L2/L0 challenger. If worse, falsify/revise the predictive movement objective before PPO HPO.
- **Live replay reference:** `research/rsi/evidence/rendered_challenger_replay_20261026.md` identifies 1016 uninterrupted Left input frames, 7 Bomb uses and no clear, but does not prove actual wall contact or checkpoint identity.

### E2 native teacher execution submitted — 2026-10-26

- Explicit request committed as `research/rsi/E2_TEACHER_RUN_REQUEST.md` (`9d391c69`) on this same canonical branch; the new opt-in GitHub Actions job is [40213025937](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40213025937).
- At latest inspection, source preflight and dependency installation passed. Real native build, deterministic smoke and paired 16-seed teacher evaluation are in progress; **no native E2 outcome or RL improvement is established yet**.
- The prior unintended native pilot [40212525844](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40212525844) failed for the same missing `backports.zstd` import and has finished. Pilot trigger/dependency have been corrected in subsequent commits. No overlapping native experiment was deliberately launched.
- Follow-up: download native E2 artifacts, verify 16 paired real-game episodes, extract mean aliveness/clear/deaths/resources and limitations, append a result event; then decide whether to pursue teacher-distilled PPO or revise the planner.

## E2 verified result and E3 learning-transfer experiment — 2026-10-26

- E2 native run [40213025937](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40213025937) **succeeded**: 16 paired Stage1 Easy seeds, no Bombs or Surge activations; existing heuristic mean alive 1,659.875 vs predictive risk teacher 7,598.1875 (+5,938.3125 alive frames; paired game-seed 95% bootstrap CI [5,083.94,6,787.94]). Both 0/16 clears; teacher two 10k-frame timeouts. Teacher is **handcrafted, not a learned neural improvement**. Permanent report: research/rsi/evidence/native_e2_teacher_40213025937.json.
- Evidence suggests explicit risk-conditioned and boundary-aware movement is a promising controller strategy, but we must validate whether a 528-feature PPO actor can learn it.
- E3 prepared: research/rsi/e3_distill_native.py, e3_compare.py, run_e3_distill.sh, test_e3_distill_plan.py and the explicit-trigger workflow .github/workflows/rsi-e3-distill.yml. Pilot native **training** budget=12,000 teacher demonstrations plus 8,000 PPO rollout decisions = 20,000 per candidate; 60-minute runner; native Stage1 Easy; independent teacher demonstration seed 48030 and PPO seed 48020.
- E3 outputs are a behavior-cloned legacy 18-movement policy and its PPO-fine-tuned successor, both evaluated on 16 development seeds 42100-42115. No Bomb/Special actions, no promotion, no final sealed seeds 43000-43099.
- Explicit E3 run request is required after confirming no active native job. Future experiment should add synchronized vulnerable-threat and border traces; mean alive frames alone cannot prove actual dodging, and 10k timeouts are not clears.

## E3 completed; E4 learning reweighting — 2026-10-26

- E3 recovery native run [40219788151](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40219788151) **passed** (fresh OS process resolved prior PPO segfault). BC 12,000 real-game teacher decisions and 16 epochs resulted in 83.9% random-frame imitation accuracy; PPO 8,000 native decisions then completed. Native 16-seed BC mean alive=1,346.5, PPO=1,047.56, both 0/16 clears, mean deaths=3, zero Bombs and zero boss damage. **PPO worsened paired survival by −298.94 alive frames** (95% bootstrap evaluation-seed CI [−401.81,−234.38]). No neural champion promotion; permanent artifact report `research/rsi/evidence/native_e3_bc_ppo_40219788151.json`.
- **Observed transfer failure:** successful teacher decisions did not generalize through 528-input MLP. E3 demonstration action 0 (stay) accounts for 8,321/12,000=69.3%. Offline saved-checkpoint holdout macro recall=40.6% across 14 present action classes; nonstay accuracy=60.3%. Random-frame split shares correlated temporal context and does not establish generalization.
- **E4 new hypothesis:** class-frequency-aware imitation reduces frequent-stay dominance without more native training interactions. Fixed 16-epoch objective = 0.5 ordinary CE + 0.5 capped sqrt-inverse-frequency weighted CE on same E3 dataset/seed. An exploratory offline run improved macro class recall to ~49.2% (baseline 40.6%) but no improvement in overall frame accuracy (~83.9%). May help or harm actual game survival.
- E4 source: `research/rsi/e4_rebalanced_bc.py`, `test_e4_rebalanced_bc.py`, `run_e4_bc.sh`, `e4_eval_teacher.py`, `e4_compare.py`; opt-in CI `.github/workflows/rsi-e4-bc.yml`. Reuses immutable E3 artifact and checkpoint hashes, evaluates original BC, weighted BC and unchanged teacher on **fresh** Easy development seeds 42132..42147. Sealed 43000..43099 remain untouched, no extra native training decisions, no automatic policy promotion. Run and record before choosing E5.


## E4 native matched-seed result archived — 2026-10-26 (supersedes E4 pending above)

- **Verified native run:** [40220975924](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40220975924) completed successfully from commit `b4974034299e18703d02bf771fe40a941ee0524f`. Pinned real Taisei Stage1 Easy, 300-frame smoke and 600-frame deterministic replay passed. No new native *training* interactions: reweighted BC reused E3's immutable 12,000 native teacher decisions; all three controllers evaluated on 16 paired **fresh development** seeds 42132–42147. Archived artifact [12609314728](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40220975924/artifacts/12609314728) includes native JSONL and checkpoints (ZIP SHA256 `1dc6ab9ffe7d5ab88d30c162246d0b2c7fe66c29556fb751b54886b4d2430789`).
- **Observed outcome:** original BC 1305.625 mean alive frames; frequency-aware BC 1387.5625 (**+81.9375** paired frames; evaluation-seed bootstrap 95% interval **[-31.125, 194]**, includes zero). Both neural checkpoints: **0/16 clears, 3 mean deaths, 0 Bombs, 0 boss damage**. Unchanged handcrafted risk teacher: 7252.1875 alive frames, 0/16 clears, 2 timeouts (not clears). Offline macro recall on supported actions improved 40.56%→49.17%, but correlated-frame accuracy remained 83.92%; offline recall is not gameplay evidence.
- **Decision:** E4 did not establish reliable learned native survival or dodging improvement. No champion promotion, no new PPO/HPO or overlapping native job. A simple class-reweighting repeat has low expected marginal return while teacher–learner gap remains ~5864.6 frames. Archive: `research/rsi/evidence/native_e4_rebalanced_bc_40220975924.json`; append-only event `T-20261026-32`.
- **Highest-value next action (L2/L3, cheap):** audit E3 native demonstration **trajectory coverage** (distinct episodes/resets, temporally correlated Stay/action proportions, hazard/risk contexts) and test whether a trajectory-disjoint validation split is possible. If only ~1 complete episode is represented, preregister diverse-seed, risk-balanced *native* teacher data collection within 20k decisions before any E5 neural training. Later test temporal/risk representation and actual vulnerable-hit/clear metrics; never interpret 10k-frame truncation as a clear.
- **Evidence boundary:** the E4 result was verified from completed CI job logs and emitted summary plus artifact metadata; the artifact's per-episode JSONL was not independently re-parsed in the archival turn. The existing UKS project note is older; GitHub canonical branch and trajectory supersede stale UKS snapshots until synchronized.

## E5 native replay and demonstration diversity diagnostic — 2026-10-26

- **Canonical branch only:** `research/rsi-automation-v1`; no new research branch, main merge, force-push, or champion overwrite.
- Recovered actual E3 artifact 12609092648 and E4 artifact 12609314728. Independently re-parsed dataset/logs and all 48 E4 native episode JSONL entries. Source SHA-256 checks pass. Recovered **one completed teacher episode (7,857 decisions, seed 48030) plus one unfinished (4,143 decisions, seed 48031)**; total 69.34% Stay. Episode-disjoint statistical validation is not credible with only two seed episodes.
- Verified archival E4 paired survival delta +81.9375 alive frames (10 positive, 6 negative, n=16), 0/16 neural clears and no neural boss damage. This is NOT a reproducible learned improvement; earlier 95% bootstrap interval includes zero. Full report: `research/rsi/evidence/e5_archived_native_reaudit_20261026.json`; append-only trajectory event `T-20261026-33`.
- Added `e5_audit_replay.py`, `test_e5_audit_replay.py`, `run_e5_native_replay.sh` and opt-in `.github/workflows/rsi-e5-native-replay.yml`. Three local source-fixture tests passed; no new native gameplay or training was claimed. The existing 600-frame deterministic engine smoke does not verify learned checkpoint replay.
- **E5 native gate:** After explicit request, GitHub Actions will use only immutable E3/E4 source checkpoints and real native Taisei, stage 1 Easy, development seeds 42132 and 42133. Evaluate each learned checkpoint twice using independent OS processes; compare every action and synchronized pre/post state plus terminal digests. Max per policy 2 seeds × 2 passes × 3000 frames = **12,000 native evaluation decisions**, zero training decisions, <=60-minute job, serial native concurrency, no sealed seeds.
- **Next if replay passes:** archive pass evidence, then preregister independently seeded native teacher demonstrations and a genuinely episode-separated holdout before training. If replay fails, analyze divergence; do not promote E4 or spend extra PPO/HPO budget.

## 2026-10-26 — L4 ledger CI recovery verified; E5 native source access blocked

- Canonical writable branch remains `research/rsi-automation-v1` under `research/rsi/BRANCH_POLICY.md`. No new branches, champion updates, main merges, sealed seed access, or native training were performed.
- **Verified governance improvement:** research ledger historical entries `T-20261026-33/34` lacked `metrics` and used historical evidence tags `tests/request`; preserving immutable lines required exact-identity exceptions in the validator. All new events remain strictly checked. [CI run 40257430687](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40257430687) passed 49 source-level tests (14 trajectory plus 35 other checks), append-only verification, digest generation and artifact upload. Ledger events `T-20261026-35/36` record hypothesis, failure diagnosis, patch and verified outcome.
- **E5 remains blocked, not failed gameplay:** [native replay run 40253496010](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40253496010) recovered immutable E3/E4 artifacts and built shared SDL3 but failed `git clone` of pinned `https://github.com/touhourl/taisei-sim.git` with `fatal: could not read Username for 'https://github.com'`. GitHub connector lookup currently returns 404. Prior [E4 native run 40220975924](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40220975924) cloned the same pinned source successfully on 2026-10-25. Access/visibility change is suspected, **not confirmed**.
- **Decision/next:** No repeat native job while source access is unverified. Next cheap L4 step: add a fail-fast pinned-source availability preflight, then recover an authorized copy of the exact upstream commit or restore access; local execution is preferred where feasible. Only then repeat the capped E5 action-level native replay on development seeds 42132–42133. No gameplay competence improvement was established.


## 2026-10-26 — E3/E4 native evidence escrow verified (L4; event T-20261026-41)

- **Why:** E3 artifact 12609092648 and E4 artifact 12609314728 were set to expire on **2026-11-15 UTC**. They contained the original native teacher demonstrations, BC/PPO checkpoints, native evaluation JSONL and training/build logs. Expiry would jeopardize E5 checkpoint replay even after simulator source recovery.
- **Action:** Downloaded and independently SHA256-verified both original ZIPs (E3 `ecb660decee9706dd62c8a98023d0fe0979b578c24eb6a037c089f1014b169d1`, E4 `1dc6ab9ffe7d5ab88d30c162246d0b2c7fe66c29556fb751b54886b4d2430789`). Added a fail-closed escrow copier, three source-only regression tests and one explicitly requested non-native GitHub Actions archival workflow.
- **Verified:** [Escrow run 40304908681](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40304908681) **SUCCESS**, fast-forward commit [39247a55](https://github.com/Borui66111/touhou_Taisei_rl/commit/39247a55afc8905b4507cded7e0be5549c2d7c85) on canonical `research/rsi-automation-v1`. All **33 original evidence files** (E3=17, E4=16) and per-file SHA256 manifest are now Git-tracked at `research/rsi/evidence/escrow_e3_e4_20261026_v1/`. [Post-ledger CI 40305021546](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40305021546) passed **76 source-only tests**, append-only validation and digest.
- **Research boundary:** Archival did **not** execute Taisei, restore the locked simulator, or establish improved neural survival, dodging, boss progress, item collection or clears. Runner still reports pinned upstream `git ls-remote` exit 128. No sealed seeds, champion, main merge, new branch, paid infrastructure or native job.
- **Next:** Recover and verify the exact pinned Git source and recursive submodules. If old Actions artifacts expire, adapt E5's recovery steps to use escrowed canonical checkpoint files with their SHA256 checks; then run the already capped two-process E5 native replay on development seeds 42132–42133. No additional PPO/HPO until reproducibility is established.

## 2026-10-26 — E5 permanently escrowed artifact staging integrated (L4; event T-20261026-42)

- **Verified change:** E5 native replay no longer downloads expiring E3/E4 GitHub Actions artifacts. Its opt-in workflow now runs `research/rsi/stage_e5_escrow.py` to check the complete permanent Git escrow manifest (E3=17, E4=16 files), original run/artifact identities, exact pinned Taisei commit, critical checkpoint hashes, every SHA256 and byte count, then stages both artifact directories without overwriting existing evidence. Stage executes before native-source access preflight; all native source/build/smoke/replay gates remain unchanged.
- **CI evidence:** [run 40314396792](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40314396792) completed **SUCCESS** with **83 source-only tests**, including seven new escrow staging tests against the actual Git-tracked evidence. The preflight again returned exit 2 because pinned upstream remains inaccessible. This is an **artifact provenance and E5 readiness improvement**, not a native gameplay improvement.
- **Governance:** Only `research/rsi-automation-v1` was modified. E5 native execution is still opt-in, serial, capped at <=60 minutes and <=12,000 evaluation decisions per checkpoint on development seeds 42132 and 42133. No native job, training, sealed final seeds, champion change, main merge or new branch.
- **Next:** Obtain an authorized complete Git checkout at `789200ff255c681b3ed4230a3f26f0b8c12c78fe` with recursive submodules, verify exact identity, build/smoke the genuine engine, and perform E5 two-process action/state replay. Only then design a diverse, episode-disjoint teacher demonstration curriculum. Further source-only validation without source recovery has diminishing returns.

## 2026-10-26 — E6 episode-disjoint offline BC comparison (L3; T-20261026-43)

- **Actual work:** Locally trained six **new** PyTorch movement-only BC checkpoints on E3's SHA-verified, genuine archived Taisei teacher states (no simulator, no toy physics, zero new environment decisions). Three matched initialization seeds (48030/48032/48033), two fixed objectives (plain CE vs E4-style half-weighted CE), 16 epochs each, 7,857 training frames from the **completed** seed-48030 episode; 4,143 **held-out partial-episode** frames from seed 48031. Model structure matches the legacy 528-input/18-action/128-width ActorCritic. Strict state-dict loading of original E3 checkpoint and all E6 checkpoint reloads passed locally.
- **Observed heldout means:** plain/weighted frame accuracy **82.81% / 82.77%**, non-Stay action accuracy **50.07% / 50.34%**, supported-action macro recall **26.26% / 29.92%** (+3.66 percentage points). High-projectile-density non-Stay agreement changes are **+6.41 / -3.21 / +5.83 pp** across initializations: unstable. Weighted loss improves macro recall on all three initializations but does **not** reliably improve movement agreement or demonstrate dodging. Both variants overpredict Stay relative to the heldout teacher's 70.72% Stay rate.
- **Permanent evidence:** `research/rsi/evidence/e6_episode_disjoint_bc_20261026.json` records all six checkpoint hashes, per-seed metrics, split, and software. Reproducible source `research/rsi/e6_episode_holdout.py` and six fail-closed tests `research/rsi/test_e6_episode_holdout.py` on canonical branch. [Source-only CI 40317884056](https://github.com/Borui66111/touhou_Taisei_rl/actions/runs/40317884056) **SUCCESS**, **89 source-only tests**. Local E6 binaries are **not yet permanently escrowed in Git**.
- **Decision:** This is **offline teacher-action imitation**, not a new native-gameplay champion. One partial heldout episode is insufficient for multi-episode generalization; projectile count is not verified threat severity. No new Stage 1 clears, confirmed pickups, boss progress or Bomb/Surge improvements. The E1 skill-aware survival-first checkpoint remains the stronger previously observed live-survival candidate, but it also has 0/16 clears and heavy Bomb use.
- **Next dependency:** exact native source commit `789200ff255c681b3ed4230a3f26f0b8c12c78fe` and recursive submodules remain inaccessible (preflight exit 2). Recover and verify source; execute bounded E5 deterministic replay, then collect multiple independent native teacher episodes for an episode-disjoint E7 and matched-seed closed-loop evaluation. More class-weight HPO on 1.2 episodes has low marginal value.

## 2026-11-26 — Session migration reconciliation and reward-objective audit (L2; T-20261126-61)

- **Migration check:** canonical head `396457e3` and last ledger event `T-20261106-60` match the 2026-11-26 handoff. This file had no entries after 2026-10-26 even though the ledger holds events T-…-44 through T-…-60 (survival-first shift T-20261102-59, ledger validator repair T-20261106-60); **the ledger is the authoritative record for that period.**
- **T-60 follow-up:** all 14 CI-listed validation suites (96 tests) plus the append-only check pass locally (Python 3.13). That covers source level only; a GitHub Actions run was not observable from this session.
- **E1 original archive:** the Actions artifact expired `2026-11-24T11:14:40Z`. The reported Nov 24 recovery to `/AI/Taisei_RSI_Survival_First_2026-11-02/E1_original_40187753883.zip` **could not be located or hash-verified** in any storage reachable from this session (no matching file in the user's Google Drive). Status: *claimed, unverified*. Expected hashes: control `5cf7eb84…995f`, challenger `be320e77…4478`.
- **Reward audit (archived native data, no simulator):** `research/rsi/reward_audit.py` reconstructs all 80 escrowed native episode returns from logged components (max residual 4.7e-4), confirming the live formula. Findings: (1) `EnvConfig.no_bomb_bonus` is never read, so **Bombs cost zero reward**; (2) with γ=0.995 per frame (horizon 200 frames ≈ 3.3 s), a **non-final death costs ≈66.8 reward, i.e. ≈1.1 s of survival**, and a final death costs 220; (3) survival is ~103% of learned-policy return and boss damage 0%; (4) the E1 challenger config prices one death at ≈15,057 survival frames, making it a death-avoidance objective. Heavy E1 Bomb use is reward-rational; this is not dodging evidence. Report: `research/rsi/evidence/reward_audit_20261126.json`.
- **Scheduled task:** no scheduled task exists on the Claude account used by this session; the ID `6afc08f8db948191bacb81060ad1dcfe` is not visible here. Nothing was created or duplicated.
- **Blockers:** exact simulator `789200ff` — authenticated check by the user's own linked GitHub account also fails (T-20261126-62), so remote access is exhausted; recovery needs a saved checkout, the owner, or a reviewed re-pin; push access to this branch from the migration session (denied); E1 archive verification.
- **Next:** push this commit; verify the E1 archive; when source is available, run skill-disabled E1 vs E2 on 42152–42153; afterwards run a preregistered **single-factor** Bomb-cost (or γ) ablation.

## 2026-11-27: Simulator rebuilt from public Taisei and validated against the original (L4; T-20261127-63)

- **User decision:** stop waiting for `touhourl/taisei-sim` and rebuild the simulator from the public game source.
- **Built:** `my_test/sim_rebuild/` pins public Taisei `5668c41b` (2026-10-15) with the same four submodule SHAs as the original build, plus a reconstruction patch (`src/sim/` libtaisei_sim ABI v1, inert `sim_hooks`). `build_rebuilt_sim.sh` builds it fail-closed from a fresh clone.
- **Validated against the original's archived evidence** (`research/rsi/validate_rebuilt_sim.py` → `evidence/rebuilt_sim_validation_20261127.json`, all 6 checks PASS on a fresh-clone build):
  - 12,000 E3 teacher decisions: all 528-d observations bit-identical;
  - E4 teacher, 16 closed-loop episodes: 0 mismatches across 20 metrics;
  - E2 heuristic and teacher aggregates identical;
  - smoke and determinism logs identical;
  - sim replays pass the real game's `--verify-replay`, with a negative control.
- **Reverse-engineered conventions** (each localized by the first diverging archived step): the reset warm-up frame, projectile velocity, boss `phase_type`+1 and timeout, instant dialogue, the 15-step game-over freeze, and the pre-2026-10-20 upstream base. See `my_test/sim_rebuild/README.md`.
- **Consequence:** W1 (native execution) is unblocked. E1–E4 numbers remain comparable, because the rebuild reproduces their archived trajectories exactly on every checked path. Bomb/Special, lasers, other stages and characters have no archived reference, only replay self-consistency.
- **Performance:** about 5k single-frame decisions per second per core including Python observation building (12,000 decisions in about 2.4 s).
- **Not changed:** `UPSTREAM.lock`, `build_taisei_sim.sh`, CI native workflows (still point at the unreachable original). No training, no sealed seeds, no champion change.
- **Next:** point the native workflows and local operator at the rebuild; apply the A2 audit-validity patch; then run A3 (E1 no-skill vs E1+edge-veto vs E2, pilot seeds 42152–42153).

## 2026-11-27: First RL on the rebuilt simulator: E7 DAgger and A3 baselines (T-20261127-65 plan, -66 result)

Mean alive frames, Stage 1 Easy, no skills, development seeds 42152-42167 (0 clears, 0 Bombs in every arm):

| Arm | Mean alive | Deaths from steering into a wall (audit v2) | Vulnerable steps wall-pinned |
|---|---|---|---|
| E2 risk teacher (handcrafted) | **7432.7** | 0/46 | 0.000 |
| **E7 DAgger seed 48700** | **4128.3** | 1/48 | 0.000 |
| E7 DAgger seed 48600 | 3827.3 | 0/48 | 0.000 |
| E7 DAgger seed 48500 | 2160.8 | 0/48 | 0.000 |
| heuristic | 1826.9 | 41/48 | 0.396 |
| E1-repro challenger (no skills) | 1328.8 | 44/48 | 0.444 |
| E1-repro control (no skills) | 1030.0 | 48/48 | 0.876 |

- **Preregistered verdict:** NOT SUPPORTED (E7 mean 3372 < 4000), not falsified. Still the best neural no-skill policy so far, and wall-pinning is gone.
- **E1 is not reproducible from a single seed:** regenerated with the same code and seed on the bit-exact simulator, control went 3454 -> 4292 and challenger 4477 -> 2077.
- **Audit fixes found by the first real traces:**
  - respawn positions below the viewport are valid while not alive;
  - deaths are attributed at the hit, not at the counter increment 12 frames later.
- **Edge veto:** cannot run, because the teacher fallback can also point outward and the veto is fail-loud by design.
- **Next:** E8 capacity vs data, then PPO fine-tuning from DAgger. Wider networks need a TSKILL2 contract change for live play.

## 2026-11-28: M1, T-66 numbers recomputable from committed code (L4; T-20261128-67)

- `run_e7_a3_eval.py` is the committed driver for every T-66 arm (explicit `--stage 1 --difficulty 1 --max-frames 10000`, deterministic argmax). `recompute` mode re-checks a v2 evidence directory from its gzip traces with no simulator.
- Bounded re-run (18,940 decisions) of E7-48700 on seeds 42152–42153, the teacher on 42152 and the heuristic on 42152–42155: all 7 per-seed alive frames match T-66 exactly. Evidence: `evidence/m1_e7_a3_rerun_20261128/` (traces, full audit v2, SHA256SUMS).
- Hygiene: `.gitignore` added; tracked `__pycache__/*.pyc` removed from the index.

## 2026-11-29: Budget amendment (T-20261128-69) and E8a imitation-gap verdict (L3; T-20261128-70)

- The user approved the standing budget amendment: ≤250k env decisions per candidate, ≤60 min per job, CPU only, no paid infrastructure (RESEARCH_OS.md §5).
- E8a (E7-48700, no training): agreement 0.81 on teacher-driven states vs 0.51 on student-driven states; high-regret (>5) rate 4.9% vs 11.5%. **Preregistered verdict: GENERALISATION** (covariate shift, not capacity). Width sweep deferred. Near-tie labels are common but cheap; costly errors concentrate in the 60 decisions before hits (63%). Evidence: `evidence/e8a_imitation_gap_20261128/`.

## 2026-11-29: M3, first verified replays and rendered frames of E7 (L4; T-20261128-71)

- E7-48700 and the E2 teacher on seed 42152: `.tsr` replays (15.6 KB, 11.5 KB) verify with the patched game (rc 0, no desync). A one-key tamper is caught (desync at frame 1200). The replays render on the genuine gl33 renderer (Mesa llvmpipe under Xvfb).
- The render matches the trace: 3 deaths via HUD lives then game over, episode length within the replay's checksum bounds, and the traced player position on the sprite at the first hit. The exact first-hit frame from the replay is unknown.
- E7's first death: pinned at the right wall during Cirno's spell card. Evidence: `evidence/m3_replay_render_20261129/`.
- M1–M3 of the 2026-11-28 brief are complete.
