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
