# SEALED-2 — sealed-seed generalisation check of milestone 2 (governance G2)

**Task:** brief `claude/taisei-rsi-worker-brief-20261210-d.md` rank 1, dispatched by the supervisor (Cycle 57,
2026-12-10 ~11:35 SGT) after auditor run 17 passed M89. **Driver:** `research/rsi/sealed2_eval.py` (tests
`research/rsi/test_sealed2_eval.py`). **G2 approval record:** ledger T-20261128-286 (human_review, first SEALED-2
commit 75c2898c), quoting the user's 2026-12-01 12:15 SGT approval and the dispatch.

## Preregistration (written before any sealed episode)

- **Milestone agent (fixed by the supervisor on dev only):** COMBO-48500 = M75
  `evidence/m75_scale_ppo_20261209/m75_arm_of_48500/cp3_model_phase107.pt` (sha256 `57a8e07c…7030`, = M75 SHA256SUMS)
  + the M81 test-time shield h* = 30 (`tti_shield.py` `1ceaa6d4…`, `m81_tti_shield.py` `ac5913c9…`,
  `m56_normal_gate.py` `7cfff759…`, all sha256-pinned and checked in every child), exactly M89's COMBO path:
  TSKILL3 v1 (`m54._install`), `torch_ppo.evaluate` deterministic argmax, wall mask on, skills NONE, Stage 1,
  **Hard (3)**, Reimu A, 20,000-decision cap, M56 difficulty observer failing closed at reset and at every pre-step
  state. Dev reference: M89 CP2's committed COMBO-48500 dev episodes (7/16 clears, 35 deaths).
- **Reference:** teacher v3-m3 (M37 path, margin 3, wall mask off as committed, 20k cap) on the same 16 seeds, Stage 1
  Hard, same observer. No committed v3-m3 Hard dev run exists → reported sealed only (no teacher gap).
- **Seeds:** block 2 = **43016–43031**, each played once. Order: the 16 agent episodes, then the 16 teacher episodes,
  2 processes; an episode is launched only if actual + reserved + 20,015 ≤ **500,000** sealed decisions — the
  teacher is cut first; seeds not run are reported, not imputed.
- **Report-only (no verdict):** clears, deaths, mean 20k value (20,000 if cleared else alive frames, QA-15), mean
  alive (report only), Bombs, fatal outward-wall decisions (`survival_dodge_audit`, `sealed_task='SEALED-2'`),
  distinct first-hit decisions, Wilson 95 % interval of the clear rate, agent shield overrides, fatal classes
  (`m7.classify_fatal`); generalisation gap = dev − sealed (agent). These numbers must never be used for training,
  tuning, early stopping, checkpoint selection or method choice.

## Pipeline checks (done; no sealed seed) — `checks/checks.json`: **all PASS**, 21,129 decisions

| Check | Result |
|---|---|
| Agent, dev 42152 Hard (re-simulated M89 CP2 episode) | report (incl. digest), M89-format trace 3,470 rows, shield rows, M56 observer rows, overrides, death decisions **identical** to M89's committed `cp2/combo/m75_arm_of_48500/42152.*`; difficulty [3] |
| Teacher, dev 42152 Easy (re-simulated M37 episode) | trace 12,487 rows, report, laser counts **identical** to M37's committed `eval/s1_m3/42152.*`; difficulty [1] |
| Teacher, lane-A check seed 133900 Hard (scanned free) | rc 0, difficulty [3] at reset and every step (3 deaths, 5,172 decisions) |

Environment: library sha256 `2947225e…b223` (`build_rebuilt_sim.sh` + shared SDL3 taisei-3.4.12;
`validate_rebuilt_sim.json` PASS), torch 2.9.1+cu128 CPU, Python 3.13, CPU Intel Xeon @ 2.30 GHz (the M89 dev
reference was also produced on Intel; identity above).
