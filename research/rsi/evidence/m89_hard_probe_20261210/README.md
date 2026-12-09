# M89 — Stage 1 Hard probe (lane B, G6 LONG)

Brief `claude/taisei-rsi-worker-brief-20261210.md` task M89 (rank 4, lane B, queued after M87; supervisor Cycle 53),
carried over unchanged by brief `claude/taisei-rsi-worker-brief-20261210-b.md` (supervisor Cycle 54).
Driver `research/rsi/m89_hard_probe.py`, tests `research/rsi/test_m89_hard_probe.py`.

## Preregistration (written and committed before any CP1 episode)

**H89 (brief):** the best learned agents (M75 index-107, with and without the M81 shield) already survive Stage 1 on
Hard well enough to clear some games — a first capability on a new difficulty.

**Agents (read only):** M75's committed index-107 models `evidence/m75_scale_ppo_20261209/m75_arm_of_<p>/cp3_model_phase107.pt`
(sha256 = M75's SHA256SUMS: 57a8e07c… / ee5f5890… / 29329b3d… for 48500 / 48600 / 48700). Arms:
- **NONE** = the policy alone: `torch_ppo.evaluate`, deterministic argmax, wall mask on, skills NONE every step
  (Bombs 0), TSKILL3 v1 (`m54._install`) — the M81 / M85 harness;
- **COMBO** = NONE + M81's test-time shield (`tti_shield.py` sha256 1ceaa6d4…, h* = 30, via `m81_tti_shield.Capture`
  / `ShieldGuard`, `m81_tti_shield.py` sha256 ac5913c9… pinned) — M85's COMBO agent.
Stage 1, **difficulty Hard (3)**, 20,000-decision cap. Every episode runs under M56's difficulty observer
(`m56_normal_gate.make_observer`, sha256 7cfff759… pinned): fails closed if `State.difficulty` ≠ 3 at reset or at any
pre-step state; the reported values are recorded per episode (`*.m56meta.json`, `*.m56obs.jsonl.gz`).

**Reference (report only):** teacher v4 (`m65_teacher_v4.py` unchanged, sha256 93ccb7d1… pinned; base planner v3-m3,
oracle hit-backtracking, from-scratch replay check) on the CP1 seeds, Stage 1 Hard 20k, phase entry `s1h` added at run
time (stage 1, difficulty 3, cap 20,000, ceiling 60,000 decisions per episode incl. the replay check). Run after the
48 arm episodes, each only if its ceiling still fits the CP1 line (cut first, reported).

**Seeds:** CP1 fresh **120000–120007** (lane B's block 120000–120999; scan below); check seed 120500 (step 0 only);
CP2 dev 42152–42167 (only for the CP1-selected arm, only after a succeeded CP1 measurement event; enforced by the
episode child). Sealed 43000–43099 never.

**Checkpoints (brief verbatim):**

| CP | Content | Pass | Cost |
|---|---|---|---|
| 1 | fresh 120000–120007, Stage 1 **Hard** 20k: NONE and COMBO × 3 lineages; v4 teacher report | best arm (pick rule: more clears, tie → higher mean 20k value) has ≥ 3/24 clears; Bombs 0 | ≤ 1.2M |
| 2 | dev 42152–42167 Stage 1 Hard 20k, the CP1-selected arm only (3 lineages) | **SUPPORTED** (new capability) iff ≥ 8/48 clears; report deaths, mean 20k value, v4 reference not run on dev. **FALSIFIED:** CP1 FAIL or CP2 < 3/48 | ≤ 1.5M |

Else INDETERMINATE. Readings fixed now: 20k value = 20,000 if cleared, else alive frames (clear-as-cap, QA-15); a full
tie in the pick rule (equal clears and equal mean 20k value) → NONE; Bombs 0 = over all 48 CP1 arm episodes (Bomb
evidence = attempts + confirmed uses + bombs_used); clears pooled over the 3 lineages. Any episode whose recorded
difficulty values are not [3] is an infrastructure failure (not evidence). Self-continue to CP2 only on an
unambiguous CP1 pass (best arm ≥ 4/24 clears, i.e. ≥ 1 count over 3, and Bombs 0); else stop and wake the supervisor.
**Report:** per arm and lineage clears, deaths, mean 20k value, death decision indices and fatal classes, shield
override counts; v4 clears / deaths / backtracks; CP2 deaths and mean 20k value.

**Budget:** step 0 ≤ 60,000; CP1 ≤ 1.2M (arms worst 48 × 20,015 = 960,720; v4 the rest); CP2 ≤ 1.5M (worst
960,720); **M89 ≤ 3M**, 1 worker run, by 2026-12-13 18:00 SGT. Execution local (2 cores; Stage 1 episodes take ~1 min).

### Step 0 (checks/checks.json; all PASS; 19,221 decisions charged to M89)
- Pins as above; models' sha256 = M75's committed SHA256SUMS (3/3).
- Inputs unchanged: the policy input path (`obs_tskill3.py`, `torch_ppo.py`, `ppo_v2.py`) never reads the difficulty
  (it is only passed to the simulator config); same TSKILL3 v1 schema and wall mask as on Easy / Normal.
- Difficulty Hard every step: pipeline episodes on check seed 120500 (lineage 48500), both arms: reported difficulty
  [3] at reset and on every pre-step state (M56 rows = decisions: NONE 5,982 / 5,982, COMBO 13,239 / 13,239); Bombs 0.
  Pipeline only, not a criterion: NONE game over at 5,982 decisions (3 deaths), COMBO cleared (2 deaths, 388 overrides).
- Seed scan (M86 / M83 rule): block 120000–120999 — 0 overlaps in 10,039 evidence files (34,157 seed integers), 0
  ledger seed-key hits, no used / forbidden range (incl. lane A 104000–109999, lane B 110000–119999).
