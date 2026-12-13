# SEALED-3 — sealed-seed generalisation check of milestone 3 (governance G2)

**Task:** brief `claude/taisei-rsi-worker-brief-20261213.md` lane A §2 (= brief 20261212-f "SEALED-3 + VID-3"),
dispatched by the supervisor (Cycle 82, 2026-12-13). **Driver:** `research/rsi/sealed3_eval.py` (tests
`research/rsi/test_sealed3_eval.py`; the SEALED-2 driver is not edited). **G2 approval record:** ledger
T-20261128-394 (human_review, first SEALED-3 commit c18f01b3), quoting the user's 2026-12-01 12:15 SGT approval and the
dispatch.

## Preregistration (written before any sealed episode)

- **Milestone agent (fixed by the supervisor on dev only, Cycle 63):** COMBO-48700 = M75
  `evidence/m75_scale_ppo_20261209/m75_arm_of_48700/cp3_model_phase107.pt` (sha256 `29329b3d…bebfb`, = M75 SHA256SUMS,
  the M97 sha gate) + the M81 test-time shield h* = 30 ("S30"; `tti_shield.py` `1ceaa6d4…`, `m81_tti_shield.py`
  `ac5913c9…`, `m56_normal_gate.py` `7cfff759…`, sha256-pinned and checked in every child), **no Bombs** (skills
  forced NONE), exactly M85's COMBO path: TSKILL3 v1 (`m54._install`), `torch_ppo.evaluate` deterministic argmax,
  wall mask on, **Stage 3, Easy (1)**, Reimu A, 20,000-decision cap. Read-only observers fail closed: M56 difficulty
  (1 at reset and every pre-step state), stage guard (stage_id 3 at reset and every pre-step state), M97 native-state
  observer (genuine clear = M97's `genuine_clear` + final stage 3 + no unexplained invulnerability).
- **Dev reference (stated per the brief):** M85 CP2's committed COMBO-48700 dev episodes, Stage 3 Easy 20k
  (`evidence/m85_combo_shield_20261210/cp2/s3/m75_arm_of_48700/combo/42152–42167`): **4/16 clears, 44 deaths, mean
  20k value 13,326.19**, mean alive 12,700.69, 0 Bombs, Wilson 95 % [0.102, 0.495].
- **Reference:** teacher v3-m3 (M37 path, margin 3, wall mask off as committed, 20k cap) on the same 16 seeds, Stage 3
  Easy, same observers. M37's committed v3-m3 Stage 3 runs used a 10k cap → no 20k teacher dev reference (sealed only).
- **Seeds:** block 3 = **43032–43047**, each played once, only at ≥ **2026-12-13 15:00 SGT** (enforced in code).
  Order: the 16 agent episodes, then the 16 teacher episodes, 2 processes; an episode is launched only if actual +
  reserved + 20,015 ≤ **500,000** sealed decisions — the teacher is cut first; seeds not run are reported, not imputed.
- **Report-only (no verdict):** clears and genuine clears, deaths, mean 20k value (20,000 if cleared else alive frames,
  QA-15), mean alive (report only), Bombs, fatal outward-wall decisions (`survival_dodge_audit`,
  `sealed_task='SEALED-3'`), distinct first-hit decisions, Wilson 95 % interval, agent shield overrides, fatal
  classes (`m7.classify_fatal`), boss phase reached; generalisation gap = dev − sealed (agent). These numbers must
  never be used for training, tuning, early stopping, checkpoint selection or method choice. The auditor reviews
  before the sealed result counts.

## Pipeline checks (done; dev seeds only, no sealed seed) — `checks/checks.json`: **all PASS**, 30,415 decisions

| Check | Result |
|---|---|
| Agent, dev 42152 S3E (re-simulated M85 CP2 episode) | report (incl. digest), M85-format trace 10,780 rows, shield rows, overrides **identical** to M85's committed `cp2/s3/m75_arm_of_48700/combo/42152.*`; difficulty [1]; stage 3 checked at all 10,780 steps; not cleared (game over), as committed |
| Agent, dev 42158 S3E (M85 CP2 committed **clear**) | report, trace 17,299 rows, shield rows, overrides **identical**; won; M97 observer: **genuine clear** (status won, stage_clear, no game over, before the cap, not practice, no continues, 0 Bombs, Easy, stage 3, 0 unexplained invulnerable frames) |
| Teacher, dev 42152 S3E at the 10k cap (re-simulated M37 episode) | trace 2,336 rows, report, laser counts **identical** to M37's committed `eval/s3_m3/42152.*`; difficulty [1]; stage 3 at every step |

Environment: library sha256 `b26f261c…ffb8` (`build_rebuilt_sim.sh` + shared SDL3 taisei-3.4.12;
`validate_rebuilt_sim` PASS), torch 2.9.1+cu128 CPU, Python 3.13, CPU Intel Xeon @ 2.30 GHz, pinned math env
(ATEN_CPU_CAPABILITY=default, MKL_CBWR=COMPAT, ONEDNN_MAX_CPU_ISA=SSE41). The M85 dev reference was produced on an
Intel 6975P-C runner; identity above.
