# M112 — ARM-B-89 as the BOMB-COMBO base (lane B, eval only)

Brief `claude/taisei-rsi-worker-brief-20261212.md`, task M112 (rank 3, lane B; supervisor Cycle 72).
Driver `research/rsi/m112_b89_combo.py` (tests `test_m112_b89_combo.py`).

## Preregistration (written before any counted episode)

**H112 (brief, verbatim):** on the frontier stages, the best learned policy (M106 ARM-B-89, learned Bombs) is a better
base for the verified BOMB stack (S30F shield + fixed M98 Bomb rule) than M75 index-107. Rationale: ARM-B-89 is 1.37×
CONTROL learned-only on S3 Easy and Bombs on its own; M96 found no gain for a distilled base under the shield, but that
base had no skill. Eval only, no training.

**Arms (per lineage 48500 / 48600 / 48700), both through the identical BOMB stack:**
- **REF** = M75 index-107 (`m75_arm_of_<p>`, sha-gated by M85's committed manifest) + S30F + M98 rule, skill head forced
  0 = the M102 / M104 / M105 BOMB stack (pinned `m98_shield_bomb.py` f40ef906…, `tti_shield_bomb.py` c3c14a5b…, M93
  child 3e2b8383…, M97 observer dfb0df97…; stage observer from `m104_s56_easy_bomb.py` 3dac7351…; 30k-cap rebinds
  `value_cap` / `genuine30` from `m105_s56_cap30.py` acf74bbc…). None edited.
- **B89** = M106 ARM-B index-89 (`fanout/results/m106-cp1-20261211/cp1-<p>/m106_bomb_of_<p>/cp2_model_phase89.pt`;
  sha256 48500 a64701f3…, 48600 49891ff2…, 48700 e1cdcdd7…, each pinned AND equal to the M106 runner manifest) + the
  same S30F shield + the same M98 rule; its own skill head **unforced**: at every decision the policy's deterministic
  skill = argmax of its skill logits under the native skill mask (as `torch_ppo.evaluate` computes it). **Executed
  Bomb = rule request OR learned Bomb**: a learned Bomb is handed to the pinned Bomb env through the shared
  `BombState.pending` flag, so the pinned env executes, confirms (native `bombs_used` delta) and records it exactly as
  a rule Bomb. The source of every executed Bomb is logged (rule / learned / both). A learned "special" (skill 2) is
  not executed (the BOMB stack executes Bombs only) and is counted (report). Dead-state requests are no-ops and are
  reported.
- New code is read-only except the learned request: a forward hook that also keeps the skill logits (`CaptureSkill`,
  subclass of `m81.Capture`), a guard subclass of `tti_shield_bomb.BombGuard` (calls it unchanged, then adds the
  learned request), a load check of the checkpoint's skill-mask version (`taisei_skill_mask_v2_respawn`), and a
  trace-callback check that `evaluate`'s own masked skill argmax equals the learned decision at **every** decision
  (fail closed; `trace_checked == decisions` in every B89 episode file).

**Stages and seeds (lane B 129000–129999; scanned free before this preregistration):**
- val: S5 Easy 129000–129007, S6 Easy 129100–129107 (cap 30,000; value = 30,000 on clear), S3 Normal 129200–129207
  (cap 20,000), each × 3 lineages × 2 arms (CP1: 24 episodes per stage per arm);
- pipeline 129990–129999 (step 0 only, never counted);
- dev 42152–42167 × 3 lineages × 2 arms × 3 stages only in CP2 (48 per stage per arm), only after a succeeded CP1
  measurement event with `cp1_unambiguous` true; sealed 43000–43099 never; lane A's 137000–137999 never.
- Value = cap if cleared else alive frames (QA-15). Genuine clear = pinned `m98.genuine` (M97's checks, Bombs
  allowed, difficulty values == [d]) — at the 30k cap M105's `genuine30` (only "before_cap" moved to < 30,000) — AND
  M104's stage check (stage values == [stage] at reset and every step, final stage_id == stage).

**Checkpoints and criteria (brief 2026-12-12, verbatim):**

| CP | Content | Pass |
|---|---|---|
| 1 | val × 3 lineages, B89 vs REF (24 eps per stage per arm) | score = mean of the three per-stage mean ratios (S5, S6, S3N) ≥ **1.10** AND no stage < 0.95. Unambiguous iff ≥ 1.15 AND no stage < 1.00 |
| 2 | dev 42152–42167 × 3, both arms, same three stages (48 eps per stage per arm) | — |

- Per-stage ratio = B89 pooled mean value / REF pooled mean value (all lineages pooled).
- **SUPPORTED** iff CP2 score ≥ 1.10 AND no stage < 0.95 AND every reported clear genuine (both arms). **FALSIFIED**
  iff CP1 or CP2 score < 1.00. Else INDETERMINATE.
- A **first Stage 5 (or 6) capability** is claimed only with ≥ 3/48 genuine dev clears on that stage AND the
  lowest-seed clear replayed digest-equal (per arm; replays run at collection).
- **Report:** clears per stage, deaths by boss phase, Bombs by source, override rate, stay share.
- **Stops:** G6; a non-unambiguous CP1 pass stops for the supervisor; a CP1 non-pass with score ≥ 1.00 is
  INDETERMINATE (final unless the supervisor amends). **Fallback:** FALSIFIED → the M75-107 base stays.

**Budget:** ≤ 6.0M expected, hard stop 7.0M: step 0 ≤ 200,000; CP1 3 runner jobs × 1,281,000 (48 episodes, worst
1,280,720, so nothing is cut); CP2 launched only if decisions so far + 3 × the CP2 per-job stop + 60,030 (two 30k
replays) ≤ 7,000,000, with the per-job stop = min(2,561,440, (7,000,000 − so far − 60,030) // 3) AND each lineage's
projection 2 × (its CP1 decisions) × 1.10 ≤ that stop (`cp2_launch`, tested); otherwise stop for the supervisor. An
episode cut by a hard stop makes the checkpoint INCOMPLETE (no verdict), never a silent substitution.

**Execution:** GitHub-hosted runners (M80 fan-out, pinned math env, CPU recorded), one job per lineage, queue
seed-major (for each seed index: S5, S6, S3N; REF then B89), collected with manifests (`collect --cp cp1|cp2`).

## Step 0 (before the preregistration; local, pinned math env; all PASS) — `step0/step0.json`

**82,314 decisions** (identities 15,132 + B89 pipelines 33,591 + replays 33,591).

- **Environment:** simulator library sha256 33b8890d… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12;
  validate_rebuilt_sim PASS); torch 2.9.1 CPU, Python 3.13; ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT,
  ONEDNN_MAX_CPU_ISA=SSE41 (the runners' pinned math env).
- **Pins** (none edited): m98 f40ef906…, tti_shield_bomb c3c14a5b…, m97 dfb0df97…, m93 3e2b8383…, m104 3dac7351…,
  m105 acf74bbc…; `pins.json` = `m98.pins()` (the pinned m98 reads it as its own 3-key pin file).
- **Model gates 6/6:** REF = M85 manifest; B89 = pinned sha == M106 runner manifest line.
- **Seed scan 129000–129999: free** (37,095 files, 56,055 seed integers; 0 ledger seed-key / text hits, no overlap
  with used blocks).
- **REF identity (exact):** through this binding, the committed M105 CP1 S5 BOMB episode 48600 / 126000 (Intel 6975P-C
  runner; 5,942 frames, 1 rule Bomb) and the committed M102 CP1 S3N BOMB episode 48600 / 125607 (Intel 6975P-C runner;
  9,190 frames, 2 rule Bombs) are reproduced exactly: report, decisions, value, cap, trace, shield rows, Bomb record,
  M97 observer (the M102 episode had no stage observer; the added read-only stage observer changes nothing).
- **B89 plumbing (lineage 48600, pipeline seeds, never counted):** every decision's learned skill == `evaluate`'s
  masked skill argmax (trace_checked == decisions in all 3); checkpoint mask version `taisei_skill_mask_v2_respawn`;
  stage [5] / [3] / [6] at the reset and every state; difficulty [1] / [2] / [1].
  - S5 129990: 16,526 frames, game over; 4 rule requests → 4 Bombs confirmed natively (one at decision 5,882 also
    chosen by the learned head = "both"; one death-bomb at 13,341); no learned-only Bomb.
  - S3N 129992: 14,144 frames, game over; **4 learned-only Bombs (decisions 3,330 / 4,178 / 7,341 / 11,911) injected
    and natively confirmed (bombs_used delta 1 each)** + 1 rule Bomb (death-bomb, confirmed).
  - S6 129991: 2,921 frames, game over, no Bomb.
  - Learned "special" decisions: 0.
- **Replays (fresh process, open loop: executed moves + Bomb steps): digest-equal 3/3** (S5 16,526 steps, S3N 14,144,
  S6 2,921; frames, deaths, won, bombs_used equal).

## CP1 result (val × 3 lineages) — **PASS, not unambiguous → stopped for the supervisor**

Spec `m112-cp1-20261212` @ 849d4fd2 → fan-out run **48866321808**: 48500 AMD EPYC 9V45 38.0 min, 48600 AMD EPYC 7763
53.9 min, 48700 AMD EPYC 9V74 45.1 min; 144/144 episodes rc 0, nothing cut; collected with manifests
(`collect --cp cp1` → `cp1.json`, `cp1/`). Every episode: stage and difficulty as configured at every state; every B89
decision's learned skill == `evaluate`'s masked argmax; every reported clear genuine (both arms).

| stage (24 eps per arm) | REF mean | B89 mean | ratio | clears REF / B89 (genuine) |
|---|---|---|---|---|
| S5 Easy 30k | 12,870.67 | 12,824.83 | **0.996** | 1 / 0 |
| S6 Easy 30k | 17,341.92 | 16,750.29 | **0.966** | 0 / 0 |
| S3 Normal 20k | 12,049.75 | 17,778.00 | **1.475** | **5 / 16** |
| **score** (mean of ratios) | | | **1.146** | |

→ score ≥ 1.10 AND no stage < 0.95 → **PASS**; not unambiguous (score < 1.15 and S5 / S6 < 1.00) → per the
preregistration the task **stops for the supervisor** (G6 rule 3 / G7 2a); no dev episode. Not FALSIFIED (score ≥ 1.00).

**Per lineage (mean value; REF vs B89):** S5 48500 15,253 vs 15,362, 48600 11,616 vs 10,809, 48700 11,743 vs 12,304;
S6 48500 19,833 vs 15,706, 48600 17,761 vs 13,947, 48700 14,432 vs 20,598; S3N 48500 10,707 vs 15,996, 48600 12,084 vs
17,338, 48700 13,358 vs 20,000 (8/8 cleared). S3N genuine clears per lineage REF 0/2/3, B89 3/5/8 (clear frames B89
15,063–18,325). REF's single S5 clear: lineage 48600 seed 129002, 17,614 frames (genuine).

**Report (mechanism):**
- Bombs by source (natively confirmed / executed): B89 S5 rule 32/32, learned 42/42, both 10/10; S6 rule 25/202 (177
  dead-state no-ops), learned 23/23; S3N rule 30/74 (44 dead-state no-ops), learned 71/71, both 2/2. REF: rule only,
  S5 87/87, S6 28/130, S3N 47/47. Learned "special": 0. → B89's own head fires most of its Bombs (S3N 73 learned
  decisions vs 76 rule requests), and every learned Bomb is accepted natively.
- Deaths: S5 73 vs 74, S6 72 vs 72, S3N 66 vs 48 (REF vs B89).
- S30F override rate (all decisions): S5 6.8 % vs 5.0 %, S6 8.1 % vs 6.4 %, S3N 5.3 % vs 3.5 % (B89 needs fewer
  shield overrides on every stage).
- Stay share / action-change share: S5 0.635 / 0.232 vs 0.665 / 0.221; S6 0.803 / 0.135 vs 0.781 / 0.153; S3N 0.683 /
  0.194 vs 0.691 / 0.199 (no freeze).
- Max boss phase index reached: S5 6 / 6, S6 9 / 9, S3N 5 / 6. No episode alive at a cap; deaths by boss phase in
  `cp1.json` (`boss_at_death`).
- Reading: B89 is a much better base on Stage 3 Normal (1.48×, 16 vs 5 genuine clears, all 3 lineages better) but
  not on Stages 5 / 6 (equal on S5, −3 % on S6 with a mixed lineage picture: 48700 +43 %, 48500 / 48600 −21 %).

**Decisions:** step 0 82,314 + CP1 2,091,425 = **2,173,739** of 6.0M.

## Amendment A (supervisor Cycle 73, brief `claude/taisei-rsi-worker-brief-20261212-b.md` rank 3) — written before any dev episode

Quoted from the brief: *"M112 — Amendment A (supervisor decision, G6 rule 3: CP1 passed, not unambiguous). First: one
`experiment_plan` event "M112 Amendment A" (cites M112, prereg T-359, CP1 T-361) quoting this section, BEFORE any dev
episode; the CP2 gate may accept CP1 T-361 + this event (pure function + test). CP2 exactly as preregistered: dev
42152–42167 × 3, both arms, S5E/S6E 30k + S3N 20k, 48 eps per stage per arm. **Per-job stop raised to 1.6M** (CP2 ≤
4.8M; M112 total ≤ 7.0M hard stop). Queue order per job unchanged; if a cut is unavoidable, cut S6 last-first and report
it — a cut stage makes CP2 INDETERMINATE. **Criteria unchanged:** SUPPORTED iff CP2 score ≥ 1.10 AND no stage < 0.95
AND every reported clear genuine; FALSIFIED iff score < 1.00; else INDETERMINATE. Replay the lowest-seed B89 S3N dev
clear (digest-equal). First S5/S6 capability rule unchanged."*

**Implementation (no change to criteria, models, seeds, children or queue):**
- `m112_b89_combo.cp2_gate` (pure; `test_cp2_gate_amendment_a`): the preregistered path (CP1 succeeded with
  `cp1_unambiguous` true) is unchanged; in addition it returns the CP1 event id when an M112 CP1 measurement event with
  `metrics.cp1_pass` true is followed in the ledger by an `experiment_plan` whose intervention starts with
  "M112 Amendment A" and that cites it (parent_ids or metrics.cites). A failed CP1 never opens CP2. Every dev episode
  child (`seed_allowed`) and the CP2 runner entry check this gate.
- CP2 per-job stop **1,600,000** (`CP2_JOB_STOP_A`; the runner refuses more), replacing the `cp2_launch` formula line.
  Projection: 2 × the CP1 per-job decisions (48500 742,832 / 48600 640,157 / 48700 708,436) ≈ 1.28–1.49M per job.
  Queue order unchanged (seed-major: for each dev seed, S5E, S6E, S3N, REF then B89). Any cut episode makes CP2
  INDETERMINATE and is reported by key.
- `collect --cp cp2` additionally replays (fresh process, open loop) the lowest-seed genuine B89 S3N dev clear and
  reports it as `s3n_b89_lowest_clear_replay` (digest-equal check); the S5/S6 capability replays are unchanged.
- Budget: M112 used 2,173,739 (step 0 82,314 + CP1 2,091,425) + CP2 ≤ 4.8M + replays ≤ 7.0M hard stop (replays are
  run only if the played total leaves room).

## CP2 under Amendment A — **H112 SUPPORTED (final; review_required — auditor before it counts)**

Spec `m112-cp2-20261212` @ d0c1ae4b → fan-out run **48885354314**: cp2-48500 AMD EPYC 9V45 66 min, cp2-48600 AMD EPYC
9V45 74 min, cp2-48700 AMD EPYC 7763 107 min; 288/288 episodes rc 0, **nothing cut** (per-job charged 1,404,311 /
1,345,856 / 1,336,954 ≤ 1.6M). Collected with manifests checked (`collect --cp cp2`) → `cp2.json`, `cp2/`;
`recompute --cp cp2` → cp2_reproduced true.

| Stage (dev 42152–42167 × 3, 48 eps per arm) | REF (M75-107) | B89 (ARM-B-89) | ratio | genuine clears REF / B89 |
|---|---|---|---|---|
| S5 Easy 30k mean | 12,892.02 | 15,448.81 | **1.198** | 2 / **7** |
| S6 Easy 30k mean | 16,101.90 | 16,813.08 | **1.044** | 0 / 0 |
| S3 Normal 20k mean | 11,843.33 | 15,264.85 | **1.289** | 8 / **24** |
| **score** (mean of ratios) | | | **1.177** | |

Criteria (unchanged): score ≥ 1.10 ✔, no stage < 0.95 ✔ (min 1.044), every reported clear genuine ✔ (all 41) →
**SUPPORTED**. REF's S3N dev mean and clears reproduce M102's committed CP2 exactly (11,843.33, 8/48).

- **Lowest-seed B89 S3N dev clear replayed** (Amendment A): 42152 / 48500, open loop, **digest-equal** (17,367 steps,
  2 deaths, 5 Bombs incl. learned ones, won).
- **First Stage 5 capability rule (unchanged):** B89 S5 Easy **7/48 genuine dev clears** (48500 1, 48600 4, 48700 2;
  ≥ 3 ✔) and its lowest-seed clear 42152 / 48500 **replays digest-equal** (18,177 steps, 2 deaths, 4 Bombs, won) →
  **claim true for B89 / S5 Easy** (REF 2/48 → no claim). No Stage 6 clear in either arm.
- Per lineage 20k/30k means (REF → B89): S3N 11,609 / 13,651 / 10,269 → 14,972 / 14,859 / 15,964; S5 14,169 / 12,587 /
  11,920 → 13,763 / 15,495 / 17,088; S6 17,958 / 16,946 / 13,402 → 17,616 / 15,140 / 17,683. B89 S3N clears 7 / 8 / 9
  (REF 0 / 6 / 2).
- Bombs by source (natively confirmed): B89 S3N learned 142 + both 2 + rule 37 (REF rule 96); S5 learned 81 + both 14
  + rule 95 (REF 146); S6 learned 52 + both 2 + rule 36 (REF 34); dead-state no-op requests B89 S6 247 (REF 122).
  Deaths B89 / REF: S3N 106 / 133, S5 145 / 149, S6 144 / 144. Shield override rate B89 vs REF: S3N 3.7 % vs 5.5 %,
  S5 5.0 % vs 6.7 %, S6 6.0 % vs 6.8 %. Stay share 0.68 / 0.67 / 0.79 vs 0.68 / 0.64 / 0.82 (no freeze).

**Decisions:** CP2 4,087,121 + replays 35,544 → **M112 total 6,296,404** (step 0 82,314 + CP1 2,091,425 + CP2 +
replays) ≤ 7.0M hard stop.
