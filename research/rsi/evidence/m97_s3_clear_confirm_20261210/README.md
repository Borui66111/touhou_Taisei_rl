# M97 — Stage 3 Easy clear-capability confirmation of COMBO (lane B, no training)

Brief `claude/taisei-rsi-worker-brief-20261210-f.md`, task M97 (rank 4, lane B). Dispatched by the supervisor (Cycle 61,
2026-12-10 16:4x SGT). Driver `research/rsi/m97_s3_clear_confirm.py`, tests `research/rsi/test_m97_s3_clear_confirm.py`.

## Preregistration (written before any M97 counted episode)

**H97 (brief, verbatim):** COMBO (M75 index-107 per lineage 48500/48600/48700, sha-gated, + the shield default) clears
Stage 3 Easy on unseen seeds at a non-trivial rate — a first verified Stage 3 capability.

**Shield arm (fixed now):** M94's committed result event **T-20261128-301** (on the branch, `3fc5bff0`) is
**INDETERMINATE** → by the brief's rule ("S30F iff M94 SUPPORTED AND its S3 secondary passed; else S30") the arm is
**S30** = `m81_tti_shield.ShieldGuard(h* = 30)` unchanged (= the M85 / M89 COMBO agent; `tti_shield.py` 1ceaa6d4…,
`m81_tti_shield.py` ac5913c9…).

**Design.**
- **Driver:** thin wrapper over `m93_shield_sweep.py` (sha256 `3e2b8383…` pinned; its pins and `pins.json` stay in force).
  M93's episode child runs unchanged (torch_ppo.evaluate deterministic argmax, wall mask on, skills NONE, TSKILL3 v1,
  M56 difficulty observer fail-closed, arm `s30`); only module constants are rebound (task, out dir, arm list = (s30,),
  seed gate, child path).
- **Models:** `evidence/m75_scale_ppo_20261209/m75_arm_of_<p>/cp3_model_phase107.pt`, sha256-gated against M75's
  `SHA256SUMS` (M85 / M93 gate).
- **One read-only addition:** a native-state observer installed **under** M93's / M56's wrappers (after TSKILL3, as
  VID-2) writes `<prefix>.m97obs.json`: final native `stage_clear`, `episode_status`, `game_over`, `practice_mode`,
  `continues_used`, `bombs_used`, `logical_frame`, digest; boss first-active frame / max phase index; and the count of
  alive frames that are invulnerable with no recovery and no bomb active (report only). The identity check below shows
  it does not change the trajectory.
- **Replay path (for the replay criterion):** `m97_s3_clear_confirm.py replay` = open-loop native re-simulation in a
  fresh process (`native_rl.env.TaiseiEnv`, the episode's config, the executed movement actions = trace column 0, skill
  0; no policy, no shield) — the M80 runner-replay method. Pass = final gameplay digest, frames, steps, deaths and `won`
  equal to the committed report. The native simulation is CPU-independent, so the replay runs locally after collection.
- **Execution:** GitHub-hosted runners (M80 fan-out, pinned math env, CPU recorded), spec `m97-run-20261210`, one job per
  lineage (32 episodes each), outputs committed back and collected with manifests (`collect`).

**Seeds.** Block **124000–124099** scanned before this preregistration (`checks/checks.json` → `seed_scan`): 0 hits in
the evidence + fan-out result files (seed-keyed integers), 0 ledger seed-key hits, 0 raw 6-digit ledger text hits, no
overlap with used / forbidden ranges, inside lane B (120000–129999). **Counted:** Stage 3 Easy **124000–124031**, each
played by all 3 lineages = **96 episodes**, 20k cap, deterministic. Check seed **124050** (pipeline only, not counted).
No dev seed, no sealed seed, no other arm.

### Criteria (single checkpoint = final; brief verbatim, readings fixed here before any data)

**SUPPORTED** iff clears ≥ **12/96** AND ≥ 1 clear in each of ≥ **2** lineages AND **Bombs 0** AND every counted clear is a
genuine stage-clear event (`cleared` true with the stage-end flag from the native observer, frame < 20,000 cap, no
invulnerability/cheat flag; check all clears) AND one cleared episode (lowest seed) replays digest-equal through the
replay path. **FALSIFIED** iff clears ≤ 3/96. Else **INDETERMINATE**.

Readings:
- **Genuine clear** (every reported clear is checked; `genuine_clear`): report `cleared` true AND native final
  `episode_status` = WON (2) AND `stage_clear` ≠ 0 AND `game_over` = 0 AND report `frames` < 20,000 AND
  `practice_mode` = 0 AND `continues_used` = 0 AND `bombs_used` = 0 AND difficulty [1] at every step AND stock
  configuration. "No invulnerability / cheat flag": the native ABI v1 has no cheat or invulnerability switch —
  `taisei_ffi` constructs GlobalConfig / SimConfig with flags 0 and EpisodeConfig with DEFAULT initial lives / bombs /
  power (source sha256 recorded in checks) and the EnvConfig has practice off; together with continues 0, bombs 0 and
  practice 0 at the end of the episode. Invulnerable frames without recovery / bomb are **reported, not a criterion**
  (their baseline in ordinary episodes is in `checks.json`).
- **Clears** counted = genuine clears; a reported clear that fails the genuine check makes SUPPORTED impossible
  (condition `all_clears_genuine`) and is listed.
- **Lineage condition:** ≥ 2 of the 3 lineages with ≥ 1 genuine clear.
- **Bombs 0** over all 96 episodes.
- **Replay:** the lowest-seed clear (ties: lowest lineage) replayed by `replay` → pass as defined above.
- **Episodes:** all 96 must exist (otherwise INCOMPLETE; no verdict).

**Report (no criterion):** clears per lineage, deaths per clear and per game over, mean 20k value (clear = 20,000), death
classes (`m7.classify_fatal`; laser-proximate share), override rate, fallbacks (0 for S30), stay share (freeze check),
boss reached / max boss phase index by the non-clears (M56 rows), clear frames. **Mechanism:** shield override share on
cleared vs failed episodes; number of clears with ≥ 1 death (lives used).

**Fallback (brief):** FALSIFIED → Stage 3 clears in earlier runs were seed luck; INDETERMINATE → report only. If
SUPPORTED, the supervisor (after the auditor) decides on counting "Stage 3 Easy: COMBO first clears" and plans SEALED-3 +
VID-3 (not this task).

**Budget:** ≤ **1.8M** decisions expected ≈ 1.35M (96 episodes × ≈ 13k + checks ≈ 0.07M + replay ≈ 0.02M), **hard stop
2.3M** (checks ≤ 0.1M + 3 jobs × 650,000 (32 × 20,015 = 640,480) + replay ≤ 25,000); 1 worker run; by 2026-12-13 18:00 SGT.

### Step 0 + checks (before this preregistration; `checks/checks.json`, all PASS; 56,047 decisions charged to M97)
- Pins: `m93_shield_sweep.py` 3e2b8383… + its pins (`tti_shield.py` 1ceaa6d4…, `m81_tti_shield.py` ac5913c9…,
  `m56_normal_gate.py` 7cfff759…, `pins.json`); `taisei_ffi.py` a62e82b8… / `env.py` dc3bd668… (stock-config fact).
  Local library `libtaisei_sim.so` sha256 1a8d1f47a0f8… (build_rebuilt_sim.sh + shared SDL3 taisei-3.4.12;
  `checks/validate_rebuilt_sim.json` PASS); torch 2.9.1+cu128 CPU; Python 3.13.18; Intel Xeon @ 2.10 GHz.
- Models: m75_arm_of_48500 / 48600 / 48700 = 57a8e07c… / ee5f5890… / 29329b3d… = M75 `SHA256SUMS`.
- Seed scan 124000–124099: free (20,076 files, 46,386 seed integers; ledger 0; no used-range overlap; lane B).
- Fixture: S30 = M81 on M85's committed fixture rows (M93 `fixture_check`) PASS.
- **Identity:** the S30 path through this binding **with the M97 observer** re-simulated M85's committed CP1 COMBO
  episode (m75_arm_of_48600, S3 Easy 108000, Intel runner) exactly — report (digest 15855146161172248544), trace and
  shield rows identical (10,554 decisions) → the observer does not change the trajectory. Observer on this game over:
  status 3 (LOST), stage_clear 0, game_over 1, practice 0, continues 0, bombs 0, invulnerable-unexplained frames 0.
- **Replay path:** (a) the re-simulated identity episode replays open-loop digest-equal (10,554 steps, deaths 3, won
  false); (b) a committed cleared S3 Easy S30 episode (M94 final, m75_arm_of_48600 / 134101, runner) replays open-loop
  digest-equal (digest 16805363384688542293, 16,716 steps, deaths 2, won true) and its observer reads status
  2 (WON), stage_clear 1, game_over 0, practice 0, continues 0, bombs 0 → `genuine_clear` true. So genuine-clear check and
  replay criterion work on a real clear before any counted episode.
- **Pipeline (disclosed, not counted):** check seed 124050, lineage 48500, S30: **cleared** (18,223 decisions, 2 deaths,
  566 overrides, guard rows consistent, difficulty [1], Bombs 0) and genuine by the rule above. Nothing was changed
  after it.
- Invulnerable-without-recovery/bomb alive frames: 0 in all four check episodes (baseline; stays report-only).

## Result — H97 SUPPORTED (single checkpoint = final)

Fan-out run **48513633619** (spec `m97-run-20261210`, pinned math env, one job per lineage): 48500 AMD EPYC 7763
(35.7 min), 48600 AMD EPYC 7763 (34.6 min), 48700 Intel Xeon Platinum 8573C (31.5 min); 96/96 episodes rc 0, nothing
cut; outputs committed back (`fanout/results/m97-run-20261210/run-<p>/`) and collected with manifests into `run/`
(`m97_s3_clear_confirm.py collect` → `final.json`; `recompute` reproduces it).

| condition | value | needed | |
|---|---|---|---|
| genuine clears | **23 / 96** (48500 **7**, 48600 **5**, 48700 **11** of 32) | ≥ 12 | ✔ |
| lineages with ≥ 1 clear | 3 | ≥ 2 | ✔ |
| Bombs | 0 (all 96) | 0 | ✔ |
| every reported clear genuine | 23 / 23 (status WON, stage_clear 1, game_over 0, frames 16,789–18,169 < 20,000, practice 0, continues 0, bombs 0, difficulty [1], stock config) | all | ✔ |
| replay of the lowest-seed clear (124002, lineage 48500) | open-loop re-simulation: 17,103 steps, digest 17185909355712677880 = committed, deaths 1 = 1, won = won | digest-equal | ✔ |

→ **H97 SUPPORTED.** (FALSIFIED would need ≤ 3 clears.)

**Report (no criterion):** mean 20k value **13,423.56** (48500 13,319.72 / 48600 12,427.0 / 48700 14,523.97);
deaths per clear 1.70 (39 / 23; **every clear used ≥ 1 life**), deaths per game over 3.0 (73 game overs); fatal
transitions 258: bullet-only 174, laser + bullet 54, laser-proximate only 5, neither 25 (laser-involved share 0.229);
override rate 2.86 % of alive decisions (cleared episodes 3.25 %, failed 2.67 %); fallbacks 0 (S30); stay share 0.692,
action-change rate 0.181 (no freeze); **all 73 non-clears reached the boss** (72 died at max boss phase index 3, 1 at
phase 5); invulnerable-without-recovery/bomb alive frames 0 in all 96 episodes. Cleared seeds: 48500 124002 / 004 / 005 / 006 / 014 / 022 /
024; 48600 124002 / 007 / 009 / 027 / 029; 48700 124003 / 009 / 010 / 013 / 015 / 017 / 019 / 020 / 024 / 025 / 027
(19 distinct seeds of 32).

**Decisions:** checks 56,047 + runs 1,247,320 + replay 17,103 = **1,320,470** (≤ 1.8M; hard stop 2.3M).
