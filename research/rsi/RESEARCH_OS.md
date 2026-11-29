# Alice RSI Research OS — recursive strategy, experiment, and policy improvement

**Version:** 0.1 (2026-10-25, Asia/Singapore) · **Status:** active protocol; native learning not yet validated.
**Scope:** authentic Taisei, repository `Borui66111/touhou_Taisei_rl`; canonical writable branch `research/rsi-automation-v1` (see `research/rsi/BRANCH_POLICY.md`). Older branches are read-only evidence sources.
**Canonical durable trajectory:** `research/rsi/trajectory/events.jsonl`; machine-validated, append-only in intention, immutable event IDs and source links. Every entry distinguishes observed results from proposals and unverified reports.

## 1. Mission, nonnegotiables, and what counts as progress

Mission: learn useful *gameplay competence* — dodging while vulnerable, death-free spell/stage clears, pickup of actual items, boss progress without destructive resource spam — through measurable experiments on genuine native Taisei. No toy simulator may substitute for native-game evidence. Retain sealed final evaluation seeds `43000–43099` until a frozen final design. No policy may replace the champion without evidence, clear lineage, and an approval gate.

Progress has **two independent axes**:
1. **Execution/infrastructure progress**: source synchronization, dependencies, native build, deterministic replay, training readiness, trace validity.
2. **Scientific/behavioral progress**: genuine win rate, first-hit time, risk-conditioned dodge competence, pickups, boss progress, resource economy, cross-stage generalization.

A successful CI/unit test is not evidence of learned gameplay; a trajectory event can be useful even if it records a failed hypothesis.

## 2. Nested recursion — what can be revised?

| Loop | Optimized object | Typical intervention | Measurement/exit trigger |
| --- | --- | --- | --- |
| **L0: policy learning** | Neural weights `theta` | PPO gradients from genuine game transitions | learning curve vs matched baseline |
| **L1: training/search** | optimizer, schedules, seeds, curriculum budget, exploration | LR/entropy/HPO, rollout lengths, phase balance | controlled multi-seed outcome with equal budget |
| **L2: agent strategy** | state representation, action semantics, rewards, architecture, task formulation | items/lasers, threat prediction, skill discharge, recurrence, hierarchical action | changed *capability*, ablation + native behavioral evidence |
| **L3: scientific strategy** | which hypotheses/questions and experiments are run | falsify reward hypothesis; choose diagnostics before training; pivot from PPO if needed | information gained per unit cost, hypothesis elimination |
| **L4: RSI governance** | failure routing, stopping/pause/review gates, selection policy | change promotion rules, allocate budgets, inspect trajectory/meta-failures | trend in validated improvements and scientific waste |

These loops interact; they are **not** a forced pipeline where tuning L1 must be exhausted before thinking at L2 or L3. Recurrent lack of learning, repeated implementation failure or non-comparable evidence can trigger a higher-level pivot. A major strategy change may need a small factorial test, rather than falsely attributing improvement to one variable.

## 3. Every experiment has a full scientific trajectory

Minimum record fields: `event_id`, `timestamp_utc`, `project`, `level`, `kind`, `status`, `parent_ids`, `hypothesis`, `intervention`, `expectation`, `observation`, `interpretation`, `evidence`, `limits`, `decision`, `next_action`, `cost`.

Event kinds: `hypothesis`, `experiment_plan`, `execution`, `measurement`, `diagnosis`, `decision`, `pivot`, `human_review`, `checkpoint`. Event statuses: `proposed`, `running`, `succeeded`, `failed`, `blocked`, `superseded`, `review_required`. **Historical snapshots are never edited to retrospectively claim success.** Corrections are appended as new events that reference the earlier IDs.

For experiments, preserve:
- **Provenance**: exact code and pinned native simulator commits, native resource version, policy/checkpoint SHA-256, environment/observation/action/reward versions, stage, difficulty, seeds, RNG, training steps, eval mode, per-episode JSONL/trace/replay/checkpoint.
- **Pre-registration**: initial idea and causal hypothesis, baseline/control, independent variable, expected change, alternate outcomes that would falsify the hypothesis, budget, seed partition and comparison rules.
- **Observed**: actual execution outcomes, sample sizes, failure signatures, confidence intervals/uncertainty; never fill missing fields with guessed values.
- **Interpretation**: distinguish whether result supports hypothesis, falsifies it, or remains indeterminate due to invalid environment or low N.
- **Next action and dependency**: one concrete follow-up and review triggers, not an unbounded agent command.

Git commits, workflow run pages, archived JSONL and artifacts are **evidence references**, not replacements for these records. GitHub Actions artifacts expire; meaningful reports/checkpoint manifests need durable versioned storage.

## 4. Progress landscape and marginal returns

After a batch, compute a capability vector (with uncertainty and provenance):

```
M = {
   "death_free_clear_rate": ..., "first_hit_frame": ...,
   "vulnerable_risk_survival": ..., "confirmed_pickups": ...,
   "boss_phase_clear": ..., "bombs_per_clear": ...,
   "replay_action_stability": ...,
}
```

Unavailable metrics are `null`, never zero. Report **best validated champion**, **new candidate**, **improvement distribution**, **compute/time cost**, **confidence**, and **unresolved failures**. Define marginal efficiency only where common evaluation exists, e.g.
`efficiency = paired_improvement_in_death_free_clear_probability / incremental_GPU_hours`.
Do not divide by zero or manufacture a statistic from four pilot episodes; otherwise use a qualitative ranking plus an uncertainty label.

Research continuation recommendation:
```
utility(next_test) = estimated probability of resolving a high-impact uncertainty
                    * expected benefit if resolved
                    / estimated compute + engineering + risk cost
```
This is a *decision heuristic*, not calibrated Bayesian expected utility. Compare plausible alternative hypotheses and the value of a cheap diagnostic against another long training run. Track failed experiments as informative when they eliminate plausible explanations.

## 5. Never stop learning ≠ never stop a run

**Default is continuation of the research agenda, not infinite unbounded compute.**
After every event with a verified outcome, queue the *next justified action*:
- **Build/ABI/physics invalid** → L3 diagnostic, small targeted fix, rerun smoke only, log blocker.
- **Bad/missing evidence or unmatched seeds** → instrumentation/manifest repair before interpreting efficacy.
- **Trained but fails competence** → inspect trajectories; test a causal strategy hypothesis (L2) or reward ablation.
- **Progress plateaus despite valid training** → investigate distribution shift/algorithm limits, escalate L1→L2→L3.
- **Meaningful reproducible gain** → cross-seed check, more difficult authentic curriculum, then next challenger.
- **All currently bounded work exhausted** → write a reasoned backlog and explicit human-review request; mark `review_required`, not `complete`.

**Human interventions requested only when necessary:** spending/compute limit exceeded; strategy redefines the objective; unsafe/irreversible repo edits; changing final-test protocol; access/credentials needed; conflicting evidence; promotion of major architecture changes; plateau with multiple similarly plausible paths. Human can review a progress digest at any time. Absence of human input is *not* permission for unlimited training or API spending.

**Standing budget defaults (modifiable only by human):** at most one native experiment at a time; run only after native-smoke gate; pilot <= 20k environment decisions per candidate, <= 60 minutes per CI job before explicit approval; no automatic permanent champion promotion; no new cloud service provision or paid resources. Stop expensive execution on infrastructure failure; continue cheap diagnosis and research planning. Keep final seeds sealed.

**Human budget amendment — approved by the user 2026-11-29 (SGT) in the interactive worker session; ledger T-20261128-69.** The pilot limit is raised to **<= 250k environment decisions per candidate** (training plus evaluation for that candidate within one preregistered experiment) and **<= 60 minutes wall time per job**, CPU only, on a local Claude session or a GitHub-hosted runner, with no paid infrastructure. Unchanged: one native job at a time, preregistration before any run, sealed seeds 43000-43099, no automatic promotion. Decisions spent on failed infrastructure attempts count toward the candidate's total. This supersedes the 20k figure above; only a human can change it again.

**Compute governance amendment (strategy §4a) — approved by the user 2026-11-29 16:32 SGT; recorded by worker lane B; ledger T-20261128-84 (kind human_review).** The user said: "for this project we are not yet worried about budget"; "current budget is fine unless it skyrocketed". This supersedes the T-20261128-69 250k cap. Allowed infrastructure: Claude cloud sessions (the scheduled jobs) and GitHub-hosted Actions runners on this public repo (free), including `workflow_dispatch` for evaluation, labelling and validation workflows on `research/rsi-automation-v1`; CPU only; never paid cloud or GPU rentals without explicit user approval. **Soft limits** (exceed only with a written reason in the preregistration): <= 5M environment decisions per candidate, oracle lookahead frames included; <= 2 h wall time per job; <= 20 concurrent GitHub-hosted jobs. **Tripwire** — stop new launches and ask the user if any single job runs > 4 h, a day's total exceeds 50M decisions, more than 2 worker lanes are needed, any paid service is involved, or GitHub reports Actions usage or billing limits. Unchanged: preregistration, sealed seeds 43000-43099, train/dev seed separation, no promotion without the user, and recording every run (including failed ones) in the ledger. Two worker lanes (A and B) may run native jobs concurrently in separate containers; within a job, independent episodes may run in parallel processes. Only a human can change these limits again.

## 6. Scheduler architecture and autonomy boundary

- **Deterministic components we can execute today:** offline ledger validation, regression tests, reporting, CI checks, measured paired metrics, next-action selection from known blocked/ready state.
- **Native components (conditional):** real-Taisei build, PPO train, eval and replay export *only after smoke gate and runner succeed*. Each episode must be traceable to real native library.
- **Research reasoning:** causal diagnosis, literature synthesis, architectural pivots, experiment ideation require deliberate agent analysis and/or human review; a YAML GitHub workflow cannot independently perform open-ended reasoning.
- **Routine continuation:** scheduled assistant follow-up checks the repo and advances one bounded, verified action; no promise that a transient chat container runs forever. Durable state in GitHub + UKS enables cross-session reentry. Worker events must be recorded before a new turn/worker supersedes them.

## 7. Research priorities (dynamically revisable)

P0: Native simulator compilation and deterministic smoke, still blocked on the latest runner.
P1: True checkpointer + per-episode provenance, comparable deterministic baselines, actual first-hit and item-pickup instrumentation.
P2: Skill competence gate on one authentic Easy spell; verify reward-only ablation vs stable baseline.
P3: Controlled policy/observation strategy: true item features, risk-aware movement, tactical skill and selective collection.
P4: Curriculum across authentic spells/stages; multiple seeds, confidence and robust performance.
P5: RSI meta-level experiments: analyze history of succeeded/failed pivots, measure wasted compute and probability of champion improvement, tune supervisor decisions.

## 8. Transfer to UKS

`research/rsi/trajectory/events.jsonl` is the **detailed, append-only evidence log**; UKS holds the **compact discoverable synthesis**: principles, source pointers, milestone snapshots, failed assumptions, evolving capabilities and meta-lessons. Link the Git revision/experiment ID for each nontrivial claim. Avoid copying all run logs into UKS. Keep open questions and bad outcomes visible, not erased by newer plans.

Other persistent source-of-truth docs: `research/rsi/STATE.md`, `CHANGELOG.md`, `COMPETENCE_SPEC.md`. These documents guide decisions but do not replace measured training artifacts.


## 9. Autonomous actual-game recording and visual replay review

Every supported policy test must include an **automated play → record → verify → inspect → compare** cycle as specified in [REPLAY_VERIFICATION.md](REPLAY_VERIFICATION.md). This is a required evidence and troubleshooting capability, not a routine human manual review request.

- Run the **genuine** game on development seeds with exact model/loader/engine identities. Record complete native action/state/terminal logs, a valid playable game replay and, when a compatible rendered native launcher exists, genuine MP4 or frame capture. A headless FFI rollout is not itself a rendered recording.
- Automatically check replay/video contents and sync; reject header-only or empty captures (including the previous 44-byte .tsr). Replay native input/actions in an independent process; require complete seed/episode/terminal coverage.
- Inspect available genuine video/frames, concentrating on collisions, dodging, wall pinning, pickups, boss transitions and resource actions; preserve timestamped examples of failure and success. Do **not** call input traces, charts or generated visuals true game footage.
- If no genuine renderer/video or multimodal viewing is available, mark visual inspection **NOT EXECUTED**. Native telemetry can still support numerical game metrics but not claims of direct visual corroboration. Identify precisely the missing interface; attempt feasible automatic integration before requesting human review.
- Use identical conditions and matched development seeds for policy-versus-baseline comparison. Never promote a model on video anecdotes or offline BC accuracy alone.

Existing E3/E4 escrow artifacts are native checkpoints/logs/JSONL **without recorded MP4 or .tsr**, so previous native outcomes are not retroactively relabeled as visually inspected. Visual replay is an additional verification gate, not a claim that the original E3/E4 native measurements were fabricated.

## 10. Local execution operator and scheduled-task reliability (2026-10-28)

The **primary backend is local computation**, not GitHub Actions. The tested coordinator is `research/rsi/local_native_operator.py`, with source-only regression tests at `test_local_native_operator.py` and deployment instructions `LOCAL_OPERATOR.md`. It independently verifies original E3/E4 native evidence, strictly gates exact simulator origin/commit/submodule provenance and canonical branch, checks build prerequisites, and conditionally performs bounded E5 two-process native checkpoint replay, with single-run locking, unique output dirs, event journal, a 60-minute ceiling and idempotent success registry. It never dispatches GitHub Actions. Genuine video/TSR capture and visual analysis are **separate** required gates under `REPLAY_VERIFICATION.md` and must not be falsely inferred from headless native metrics or synthetic media fixtures.

The packaged runnable offline environment is persisted in the user Library at `/AI/Taisei_RSI_Local_Automation_2026-10-28/Taisei_RSI_Local_Automation_v2_2026-10-28.zip` (SHA-256 `c2252a50a18ebc350750596083e730abd9517c79e8cea2cd627404e4fc611b95`). Each scheduled invocation must materialize/verify it if no previous local workspace exists; a temporary assistant container cannot be assumed to stay alive between schedule executions. On 2026-10-28, 13 local-coordinator and 6 E6 source tests passed, and independent bundle extraction and hash verification passed. The authentic fork at `789200ff255c681b3ed4230a3f26f0b8c12c78fe` remains inaccessible (original remote 404 and local DNS failure); fresh game training, native replay and video capture are **not** verified. Evidence: `research/rsi/evidence/local_operator_debug_20261028_v2.json`, ledger event `T-20261027-47`.

**Stopping rule:** Do not endlessly repeat unavailable-source Git clones/pip installs or blindly repeat previously regressed E3 training. While blocked, perform independent offline analysis and source recovery; notify a precise single decision when source access requires the user. Once native E5 determinism and captured-renderer parity pass, prioritize an episode-diverse teacher demonstration and a bounded, matched-seed E7 challenger, not superficial CI success.

## 11. Learning from agent interaction and user corrections

**Research dimension:** the research agent itself, not only PPO weights and hyperparameters, is an RSI target. User corrections, contradictory evidence, repeated blocked attempts, invalid replays, proxy-success failures, needless human escalation and successful recovery are valuable supervision for the agent's **decision process**.

**Canonical reusable meta-skill:** [AGENT_EXPERIENCE_LEARNING.md](AGENT_EXPERIENCE_LEARNING.md), mirrored to UKS Methods as `Agent_Experience_Lesson_Capture_and_Meta_Learning_2026-10-28.md`. Case-study AIF-002 `AI_Failure_Taisei_RSI_Longitudinal_2026-10-28.md` in UKS catalogs the progressive user corrections; machine-readable proposed tests `taisei_agent_failure_benchmark_v1.jsonl` and companion rubric reside in UKS Methods. A lesson stored is **not** proof the agent learned.

The learning architecture is **G0 raw trajectory → G1 evidence-scoped failure/success case → G2 transferable skill/operator → G3 adversarial evaluation before behavioral promotion**.

After a meaningful correction, experiment failure or milestone:

1. Record the prior agent belief/choice, actual user goal, relevant source/branch/environment, timestamp, action and observed outcome in the append-only native project ledger, *without hindsight rewriting*.
2. Identify the earliest avoidable divergence and separate agent error from genuine access/authorization constraints; treat mechanism as a hypothesis, not a proven causal story.
3. Distill *why* an approach failed, the trigger for reuse, a better ACT/ASK/VERIFY/CORRECT/REPLAN/STOP decision, counterfactual, exception, stop condition and evidence source. Deduplicate with existing UKS lessons.
4. Define a behavior-level benchmark including a confusing alternative and a correct human-escalation control. Retrieve the rule before an analogous future action; choose an appropriately bounded next experiment.
5. Compare future decisions, evidence calibration, user rework, repeated attempts, and target-task outcomes. Preserve failures and retire ineffective rules. Do not treat longer prompts, successful source unit tests, or archival notes as effective meta-learning until validated on held-out work.

**Cross-domain use:** Taisei proxy-vs-native success, MobileJail checker-vs-executed attack outcome, FastBench model/runner-vs-real safety evidence and general UKS stale-source work. A robust agent should learn the abstraction and detect it in a differently worded setting rather than require a new user correction each time.

**State on 2026-10-28:** Method and AIF-002 case persisted, 16 candidate benchmark scenarios authored; no independent agent cohort has yet been scored on these lessons, and full authentic native Taisei train→rendered replay→visual inspection remains blocked on the exact upstream fork. Those gaps must remain visible.


## 12. Source-tested G0–G3 experience runner

**New executable pilot, 2026-10-28:** [agent_experience.py](agent_experience.py), [test_agent_experience.py](test_agent_experience.py), [agent_lesson_registry_v1.json](agent_lesson_registry_v1.json), [AGENT_EXPERIENCE_RUNBOOK.md](AGENT_EXPERIENCE_RUNBOOK.md), and the 16 existing `agent_failure_benchmark_v1.jsonl` scenarios. Evidence: [agent_experience_instrumentation_20261028.json](evidence/agent_experience_instrumentation_20261028.json), [agent_experience_events_v1.jsonl](trajectory/agent_experience_events_v1.jsonl), RSI event `T-20261028-49`. A portable, hash-checked copy is in the UKS Library at `/Knowledge/05_Methods/Agent_Experience_Runtime_2026-10-28/Agent_Experience_Learning_Runtime_2026-10-28.zip` (SHA-256 `aab5d8a2e74849835f0adfeaade664edca6bb67caff54de6bf24a5e81a892284`).

What was **actually executed**: 24/24 Python source tests; all 16 *known development* cases retrieved at least one candidate lesson after trigger adjustments; three deliberately synthetic action traces were scored (structural decision coverages 0, 1, 1), correctly blocked from lesson promotion. Independent ZIP extraction, source checks and file manifest verification passed.

**Do not conflate:** candidate rule retrieval, source-level unit tests, self-reported agent decisions, independently observed agent tool calls, blind adjudication of task outcomes, and generalizable agent competence. A perfect synthetic score proves only that the scorer receives expected labels. The prototype does not call a separate agent, execute the target simulator, or prove behavioral learning. Hash chaining is tamper-evident **relative to a trusted externally pinned head hash**, not absolute immutability.

**Lightweight operational trigger:** after a meaningful correction, surprising failure/success, or experiment decision, append an evidence-scoped G0 experience (preserve original belief and corrected intent), deduplicate with G1 cases and G2 candidate lessons, retrieve a bounded number of relevant G2 rules before analogous high-impact work, and submit G3 observed traces to a separate evaluator. If no current source or independent traces exist, report `unknown/not tested`, never convert that into a gain. Avoid hour-by-hour re-writing of prompt rules.

**Next research evaluation:** preregister and independently run **matched, held-out** baseline-vs-lesson-retrieval agent tasks across Taisei, MobileJail, FastBench and deployment, including when asking or stopping is the *right* action. Blind-score actual tool actions, goal completion, evidence fidelity, user correction count, intervention cost, regression/negative transfer; preserve the result whether positive or negative. Lesson promotion requires demonstrated improved outcomes and appropriate human review, not more words in a prompt.

## 13. One live-controller policy and resource startup gate (2026-10-28)

The user explicitly requires **ONE current RL live-control design**, not an ongoing proliferation of movement-only vs skill-enabled loaders. **Canonical runtime**: Windows `rl_skill_v2` using `TSKILL2`, `SkillActorCritic`, **546** observation inputs (528 older movement features + 18 timing/skill), hidden width 128, 18 movement + 3 skill actions, version `taisei_skill_mask_v2_respawn`. Future **native PPO training** from `my_test/scripts/train_torch_ppo.py` defaults exclusively to canonical `skill` with mask-v2. A new model with incompatible architecture/mask must fail validation; no toy simulator, unapproved second live controller, or false competence attribution.

Historical **528-input E4 movement-BC** checkpoints are adapted to the **same runtime**, not retrained: `my_test/scripts/legacy_to_skillv2.py` copies the original movement network, zero-pads the 18 extra feature weights and installs a constant skill head selecting `None`; source and derived model hashes are retained. Both E1 and E4 export only canonical `TSKILL2` via `my_test/scripts/w2ctrl.py`. Numerically verified: original E4 vs adapted E4 movement logit max difference ~1.9e-6 on 16 vectors, no skill activation. This does **not** make E4 an actual learned skill agent. Detailed contract: `my_test/LIVE_POLICY_CONTRACT.md`.

**Observed 2026-10-28 local blocker:** E1 conversion SHA valid, but Windows Taisei GUI fatally rejected missing `portraits.tsatlas.zst` under old hardcoded assets root. User provided manifest showed **zero policy-loaded events, zero stage runs, zero decisions**, and no replay; the `vswhere.exe` warning was secondary. The `my_test/scripts/taisei_resource_doctor.py`, `run_live_ppo_windows.py` and `w2ctrl.py` now check a valid matching atlas resource tree **before spawning** and accept an explicit `--resources`. If no matching atlas exists, stop and regenerate assets for the **same exact game build**, not random copied assets or policy changes. Successful file preflight alone does not prove game startup, genuine replay playability or policy control. Details: `my_test/RESOURCE_RECOVERY.md` and `research/rsi/evidence/w2ctrl_single_policy_asset_recovery_20261028.json`.

**Evidence gate:** 68/68 source + archived actual E1/E4 checkpoint tests passed, plus independent ZIP manifest and CLI prepare. **No assistant-side Windows rendered gameplay or replay video was executed/inspected**; preserve this distinction in all reporting. Native source lock and sealed evaluation seeds remain unchanged.

## 14. Manual-gameplay diagnosis and second empty replay (2026-10-28)

A user independently watched an E1 demo and observed **failed dodging** and **failure to approach collectibles**; those are manual observations, not machine-attributed frame statistics. Their second nominally saved `.tsr` was **44 bytes and SHA-256-identical** to the first (`3eb7427f4c3372d997c3718c699803c16bb42fead5a0f644ff800bed48958943`). Both compressed metadata and event sections begin with independently verified zero-content Zstandard frames. **Replay writer root cause remains unknown**; do not blame the prior renderer atlas startup error now that gameplay was reportedly seen. See `research/rsi/evidence/e1_user_failure_second_empty_replay_20261028.json` and `.md`.

**Confirmed learnability defect:** authentic native `my_test/native_rl/env.py` provides `obs['items']` (item type/relative coordinates), but `my_test/native_rl/torch_ppo.py::skill_features` excludes those items from the 546-float policy input; its reward has no explicit pickup term. The actual E1 `.pt` and the exact published feature assembly were checked with a synthetic controlled counterfactual: relocating items produced **identical** features and movement/skill outputs, while changing one bullet changed features. Thus **item-position-conditioned collection is not currently learnable from the supplied state**. This does NOT demonstrate the exact cause of each visual episode outcome. Independently tested result `research/rsi/evidence/e1_item_observability_probe_20261028.json`.

**Dodging remains open:** projectile positions and velocities ARE in features; separate competing causes include sparse training diversity, reward/exploration issues, and **C-renderer/native feature order or scale mismatch**. Require synchronized real frame/observation/action traces and matched baseline before concluding which one dominates. Do not blindly retrain PPO because a single visual demo looked bad.

**Replay-gate repair:** `my_test/scripts/inspect_rendered_tsr.py`, `my_test/scripts/w2ctrl.py replay-check <file.tsr>` and the launcher-manifest audit now reject 44-byte zero-event playback evidence independently of policy decision attribution. 72/72 local source tests (two optional tests skipped), including new replay-audit fixtures. Still not a genuine rendered replay/video run in assistant environment.

**Next highest-value experimental work:** (1) debug the rendered replay lifecycle, log recording initialization and preserve actual `RL decision`/save events; (2) independently record true game MP4 or PNG frames; (3) verify native versus rendered 546-feature schema and C inference parity; (4) plan a **versioned 546-wide item-aware input layout under the SAME single TSKILL2 controller**, with joint native/C encoder updates and clear checkpoint compatibility—do not silently alter existing E1 feature semantics; (5) add a measured pickup event reward and hazard-specific teaching/data diversity; (6) preregister survival/pickup versus matched development-seed controls and inspect complete genuine replays.

## 15. Replay serializer I/O diagnosis and bounded E1 actor probe (2026-10-29)

**New root-cause refinement:** the user's two 44-byte replay files have *both* compressed v14 metadata and events empty, even though the public Taisei replay writer serializes player-name length, flags and stage count before any stages or events. This makes a **serializer/stream-write failure plausible independently of gameplay recorder lifecycle**. The exact cause in the user's Windows fork remains unverified. Public upstream `src/replay/{write.c,replay.c,read.c,struct.h,rw_common.c}` reviewed against the observed binary. `replay_save` logs “Saving” before writing and does not check complete replay content. Detailed evidence: [REPLAY_RSI_DEBUG_20261029.md](REPLAY_RSI_DEBUG_20261029.md) and [replay_serializer_debug_20261029.json](evidence/replay_serializer_debug_20261029.json).

**Implemented and tested:** [replay_forensics.py](replay_forensics.py) performs read-only v14 Zstd decoding, stage/event-count and monotonically increasing event frame checks (requires Python `zstandard` or `zstd` for full nonempty streams). [instrument_replay_writer.py](instrument_replay_writer.py) is opt-in, exact-context, refuses unknown/CRLF game C sources, backs up before modification and emits `RSI_REPLAY_WRITE_BEGIN/END/INVALID` for local worker source **only**; user must rebuild their real game and share logs. The Windows launcher now preserves those errors; W2CTRL reports them separately from accepted logged control. Tested **23/23** new replay/patch source tests and **76/78** existing W2CTRL cases (**2 optional skipped**). No C game build was run here, and no live-replay problem has yet been repaired.

**Offline E1 diagnosis with explicit distribution shift:** 12,000 archived E3 teacher 528-dim states were fed into E1 546-dim actors by **zero-padding all 18 skill features**, which are *not real E1 states*. Under this deliberately artificial probe, E1 challenger selected 8 distinct greedy movements with low mean max-action probability (0.132), E1 control chose one movement for all 12,000 rows (mean max probability 0.119); E4 imitation was far more peaked (mean 0.839). These observations are **not** real-game action statistics or comparable policy performance; no model promotion or new native experiment. See [archived_12k_policy_response_probe_20261029.json](evidence/archived_12k_policy_response_probe_20261029.json).

**RSI next strict experiment:** instrument the *exact* local renderer to obtain writer stage/input counts and fresh game log; independently capture actual MP4/PNG frames. Require nonempty TSR and authentic playback. Instrument renderer to emit feature vector and movement/skill decision for comparison to a matched native state. Only then implement and version item-aware 546-feature semantics under the **same** TSKILL2 runtime and train a bounded E7 skill-v2 candidate with pickup and hazard objectives; otherwise stop instead of treating source tests or further PPO updates as gameplay gains. Sealed seeds remain protected.
