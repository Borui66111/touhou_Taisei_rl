# M67 (G6 LONG) — teacher-v4 demonstrations → anchored-PPO students (ARM vs CONTROL)

Brief: `claude/taisei-rsi-worker-brief-20261204.md` rank 1 (supervisor Cycle 31). Governance G6 long-range task.
Driver: `research/rsi/m67_v4_demo_ppo.py`, a thin wrapper around the byte-identical `m61_stage3_ppo.py`
(sha256 `2cadecde…36f9`, the M61/M63/M64 anchored-PPO driver) and the byte-identical `m65_teacher_v4.py`
(sha256 `93ccb7d1…a03c`, teacher v4). Tests: `research/rsi/test_m67_v4_demo_ppo.py`.

## Preregistration (ledger T-20261128-203; written before any demo or training episode)

**H67 (brief):** adding teacher-v4 demonstrations to the E28r students' anchored-PPO recipe, as (a) extra aux-CE
targets and (b) rollout start states, raises Stage 3 Easy survival and Stage 1 Normal clears above an otherwise
identical CONTROL, without hurting Stage 1 Easy.

### Design
- **Parents:** the three verified E28r children `evidence/m63_e28r_replicate_20261203/e28r_s3ppo_of_{48500,48600,48700}/model.pt`
  (sha256 vs M63 SHA256SUMS, checked: all 3 match).
- **Recipe (both arms):** `m61.cmd_phase` unchanged: lr 1e-4 fresh Adam (restored across phases), γ 0.999, λ_GAE 0.95,
  entropy 0.01, λ_aux 1, aux batch 64, aux buffer 200k FIFO starting from the lineage's M54 aggregate
  (`m61.cmd_rebuild`), 49 × 512 = 25,088 decisions per phase, 12 phases, critic warm-up 25,088 on Stage 3 (shares
  process 0), training caps Stage 3 10k / Stage 1 20k, wall mask on, skills NONE, TSKILL3 v1. Phases alternate
  **Stage 3 Easy (even indices) / Stage 1 Normal (odd indices)**; the wrapper passes the difficulty explicitly
  (Stage 3 → 1, Stage 1 → 2; `m61._cfg` replaced) and checks `State.difficulty` and `stage_id` at every reset and
  pre-step state of every training process (demo prefixes included), fail closed. Aux labels as M63/M64: v3.1 on
  Stage 3, v3-m3 on Stage 1 (`m61.teacher_label`, the state's own difficulty).
- **Paired arms:** same parents, same rollout seed blocks (episode index → seed, identical), same torch seeds
  (100 p + j + 3,000,000), same aux-buffer start.
  - **CONTROL (`ctrl`)** = the M63/M64 path exactly (e17 aux factory, all rollouts start at frame 0).
  - **ARM (`v4`)**: (a) every aux minibatch = 32 states drawn by the CONTROL rule from the CONTROL buffer
    (`default_rng([p, j])`) + 32 drawn uniformly without replacement from the v4 demo buffer
    (`default_rng([p, j, 67])`), one CE over the valid labels of the 64 (e17 rule: mask-invalid labels excluded).
    The demo buffer = every decision of every replay-passed v4 demo, both stages pooled, label = v4's executed
    action. (b) Every rollout episode (warm-up included) draws u from `default_rng([p, j, 670])`; if u < 0.5 the
    episode starts from a demo state: a demo of the phase's stage uniformly (replay-passed demos in seed order),
    a start decision s uniformly in [0, min(demo length, training cap) − 300] (written interpretation: the
    training cap bounds the brief's "demo length − 300", because Stage 3 trains at 10k and a later start would
    truncate inside the prefix), the demo's action prefix stepped with fixed actions through the full training
    env (TSKILL3, difficulty check, reward preset; charged as decisions, no learning on the prefix), every prefix
    post state checked against the demo's replay trace (fail closed), then the student plays to death / cap.
    The training seed of that episode index is drawn but not played. Logged per phase:
    `<candidate>/demo_starts/phase<j>.jsonl.gz`, `<candidate>/aux_mix/phase<j>.json`.
- **v4 demonstrations (CP1):** `m65.cmd_episode` / `m65.cmd_replay` unchanged, called with (i) an M67 seed guard
  and (ii) one added phase entry `s3e20` = Stage 3 Easy, 20k cap, planner v3.1, per-episode search ceiling 140,000
  decisions incl. the replay (m65's Stage 3 entry is 10k / 80k; m65's worst-case search rule needs ≥ 87,152 to
  search at all at a 20k cap). Stage 1 Normal uses m65's `s1n` entry unchanged (20k, ceiling 100k). Seeds:
  **Stage 3 Easy 96000–96019, Stage 1 Normal 96100–96119**. Only demos whose from-scratch replay reproduced every
  post state and the report enter the buffer. The replay process also records, read-only, the TSKILL3 v1 features,
  the wall mask, the executed action, the post-step digest and pre-step alive/invulnerable of every decision
  (features kept in the work dir, ~6–11 MB per demo compressed; their sha256 is committed in
  `demos/<phase>/<seed>.features.json` and `demo_buffer.json`; CP2/CP3 re-record them by re-running the replay child
  and check the sha256, fail closed).
- **Validation seeds (training side; checkpoints and selection only):** Stage 3 Easy 96200–96203 (10k),
  Stage 1 Normal 96300–96303 (20k); deterministic, mask on. Parents evaluated on the same seeds in CP2.
- **Rollout seeds:** 97000–97999 (48500), **90000–90999 (48600), 91000–91999 (48700)**. The brief's suggested
  98000+ / 99000+ were scanned first and overlapped 10 integers stored under seed-named keys of
  `m37_teacher_policy_20261130/result.json` (arm keys `s1_m36seeds_m0/_m3`, decision counts 98010–99336): by the
  brief's rule the next free blocks were taken (0 overlaps; `checks/seed_scan.json`).
- **Checkpoint selection (both arms):** per candidate, final model = whichever of {phase index 5, phase index 11}
  has the higher validation score = Stage 3 val mean S (S = 10,000 if truncated) + 1,000 × Stage 1 Normal val
  clears; tie → phase 11. Both reported.
- **Primary evaluation (CP3):** all 6 selected children; Stage 3 Easy 16 dev seeds 42152–42167 at 10k (S16);
  Stage 1 Normal 16 dev at 20k (C_N, D_N); Stage 1 Easy 16 dev at 20k (guard: C_E, D_E); deterministic argmax,
  mask on, skills NONE, difficulty checked every step. Parents: M63's committed Stage 3 S16 and M64's committed
  Normal numbers.

### G6 checkpoints (pass thresholds fixed now)
| CP | Run | Content | Pass threshold | Budget |
|---|---|---|---|---|
| 1 | 1 | 40 v4 demos → demo buffer (sha256) → demo-prefix check at 20 cut points (10 per stage, `random.Random(6767)`, same start rule as training) through the ARM reset hook; the start-state features + mask must equal the buffer row → smoke chain (parent 48500, smoke seeds 47900+; process 0 Stage 3 Easy 1,024 warm-up + 1,024 PPO fresh Adam, process 1 Stage 1 Normal 2,048 PPO Adam restored; ARM forces a demo start on the first episode of each process) both arms twice identical | replay pass ≥ 38/40 demos; v4 deaths ≤ 0.25 per demo episode on each stage; Stage 3 demo mean alive ≥ 10,000 frames; prefix check 20/20; smoke twice identical in both arms | ≤ 4.0M decisions, ≤ 3 h |
| 2 | 2 | Both arms, phase indices 0–5 (warm-up + 6 PPO phases), validation of all 6 children at phase 5 and of the 3 parents; commit model + Adam state + `cp2.json` | ARM val score ≥ 1.03 × CONTROL val score (arm means) **or** ARM Normal val clears ≥ CONTROL + 2 (of 12); **and** no lineage collapsed (each child's val Stage 3 mean S ≥ 0.80 × its parent's on the same val seeds) | ≤ 4.0M, ≤ 3.5 h |
| 3 | 3 | Phase indices 6–11, validation at 11, selection, primary dev evaluation, cards, result | final criteria below | ≤ 4.0M, ≤ 3.5 h |

Total **≤ 12M decisions, ≤ 4 worker runs (one spare for a crash/resume), ≤ 2.5 days**; per-candidate compute may
exceed 5M only within this total. Each run commits resumable state, one `kind=measurement` ledger event citing
"M67 CP<n>", and wakes the supervisor. A crashed run resumes from the last committed checkpoint. Jobs ≤ 4 h; whole
native run per worker session ≤ 3.5 h (CP1 ≤ 3 h). Resumable state across runs: model + Adam state per phase
(committed), step logs (committed) and the aux buffer rebuilt by deterministic replay of the committed M54 parts and
phase step logs (digests checked); CP2/CP3 orchestration code (validation episodes, chains, rebuild of the phase
buffers, selection, primary evaluation) is added in runs 2–3 as new functions with tests; nothing above changes.

### Final criteria (brief verbatim; component verdicts)
- **Stage 3:** SUPPORTED iff ARM arm-mean S16 ≥ **1.10 ×** CONTROL arm-mean S16 **and** ≥ **1.10 ×** the parents'
  arm-mean S16 (M63 committed 6,736.625 / 7,302.9375 / 6,225.375 → **6,754.979**; 1.10 × = **7,430.477**) **and**
  ARM > CONTROL on ≥ 2/3 lineages. FALSIFIED iff ARM ≤ 1.02 × CONTROL or ARM < parents (6,754.979). Else
  INDETERMINATE.
- **Normal:** SUPPORTED iff ARM ΣC_N ≥ CONTROL ΣC_N + 5 **and** ARM ΣC_N ≥ **34/48** (parents 29/48 dev, M64)
  **and** ARM ΣD_N ≤ 0.85 × parents' 94 (= 79.9). FALSIFIED iff ARM ΣC_N ≤ CONTROL ΣC_N or ARM ΣC_N ≤ 29. Else
  INDETERMINATE.
- **Guard (both):** ARM Stage 1 Easy ΣC_E ≥ 45/48 and ΣD_E ≤ 30; Bombs 0; fatal outward 0; difficulty checked
  every step. A guard failure turns a SUPPORTED component into INDETERMINATE.
- Any incomplete candidate → INDETERMINATE. A G6 stop → INDETERMINATE (or FALSIFIED if the final criteria can no
  longer be met), reason written.
- Declared now: a SUPPORTED component + no BLOCKING audit → verified improvement (supervisor; auditor first, G5 a).

**Report-only** (cut in this order if needed): Stage 3 at a 20k cap for the selected children; v4 Stage 3 clears at
20k on the demo seeds (comes with CP1); mechanism (aux agreement with v4 on held-out demo states, share of rollout
decisions from demo starts, PG vs aux grad norm, clip factor); per-lineage learning curve on the validation seeds;
mask-off outward; cards. CP1 report-only: DATASET_CARD oracle-fatal rate of the v4 labels on 100 sampled demo states
(5 demos × 10 pre-step-alive vulnerable states per stage, `random.Random(6767)`, M25_BESTOF_H120 lazy query; run last,
only within the CP1 hard stop).

**Fallback (brief):** CP1 fails → stop, report, supervisor re-plans (v4 as a relabeller only). CP2 fails twice or flat
→ stop per G6. FALSIFIED on both components → next candidates are v4 relabel at student hits (k ≤ 60) or a better
student input.

### Checks before the preregistration (`checks/`, 113,305 decisions)
- `seed_scan.json`: new blocks disjoint from every used block; evidence scan of 5,175 json/jsonl files (seed-named
  keys) and ledger scan: 0 overlaps with the M67 blocks (after the 98000+/99000+ replacement above); m61/m65 sha256
  pinned OK; parents' sha256 OK; parents' S16 = M63 result.json; parents' Normal ΣC_N 29 / ΣD_N 94 = M64 result.json.
- Pipeline check on check seed 95100 (not a demo / training / validation seed): one v4 Stage 1 Normal episode
  (m65 path through the M67 guard; cleared, 0 deaths, 2 backtracks, 12,009 decisions) whose replay passed with the
  feature recorder (recorded actions = committed actions, 0 TSKILL3 cache misses); a one-demo buffer; 3 demo-prefix
  checks through the ARM reset hook at starts 0 / 11,166 / 11,709: every prefix post state equal to the replay trace,
  start-state features + wall mask equal to the buffer row, logical frame as expected (3/3).
- Attempt 1 of the checks (45,215 decisions, charged) failed in the recorder's exit hook (post-step digest is uint64;
  stored as int64 → OverflowError) after the replay itself had passed; fixed (uint64) and rerun. The features of the
  check demo were then moved to the work dir (the committed design keeps features out of git).

Environment: library `163146f5…2c61` (build_rebuilt_sim.sh + shared SDL3 3.4.12; validate_rebuilt_sim PASS), shim
`a8e7beee…c546`, torch 2.9.1+cu128 CPU, Python 3.13.
