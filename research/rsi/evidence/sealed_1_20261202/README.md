# SEALED-1 — sealed-seed generalisation check of milestone 1 (governance G2)

**Task:** brief 2026-12-01-d rank 1. **Driver:** `research/rsi/sealed_eval.py` (tests `research/rsi/test_sealed_eval.py`).
**Ledger:** human_review **T-20261128-183** (the user's G2 approval, recorded before any sealed episode) →
preregistration **T-20261128-184** (kind experiment_plan) → result (kind measurement, intervention `SEALED-1`).

**User approval (governance G2, 2026-12-01 12:15 SGT):** "Sealed-seed milestone checks (governance G2), approved by
the user 2026-12-01 12:15 SGT: one pre-chosen agent per milestone, blocks of 16 sealed seeds used once, report-only,
≤ 1 per 72 h."

**REPORT-ONLY.** Nothing downstream may use these numbers for training, tuning, early stopping, checkpoint selection
or method choice. There is no verdict; the generalisation gap (dev − sealed) is reported.

## Preregistration (written before any sealed episode)

- **Milestone agent** (chosen by the supervisor in brief 2026-12-01-d, Cycle 20, before any sealed result; rule:
  most dev clears, then fewest deaths): E24 `research/rsi/evidence/m54_stage3_curriculum_20261201/e24_s3cur_of_48500/model.pt`,
  sha256 `c41c68ca39893a82dab228d80347724903c6e5f99944330f1b529cdef2832fe8` (matches M54's SHA256SUMS; the driver
  refuses any other sha256). Dev (committed M54): Stage 1 Easy 16/16 clears, 7 deaths.
- **Task:** Stage 1, Easy (difficulty 1, passed explicitly), Reimu A, skills NONE, deterministic argmax, 20k cap,
  **wall mask on** — the M54 Stage 1 evaluation path (`m54_stage3_curriculum.cmd_episode`, copied into
  `sealed_eval._agent_episode` with the sealed-block guard in place of the dev-seed guard).
- **Seeds:** block 1 = **43000–43015**, each played once. No other sealed seed.
- **Reference:** teacher v3-m3 (M37 path: margin 3, wall mask off as committed, skills NONE, 20k cap) on the same 16
  seeds. Dev reference (committed M37): 15/16 clears, 8 deaths.
- **Order and budget:** the 16 agent episodes first, then the teacher; 2 processes. Sealed episodes ≤ 500,000
  decisions: an episode launches only if actual + reserved + 20,000 ≤ 500,000; any teacher seed not run is reported.
  Pipeline checks are separate (≤ 30,000).
- **Guards (tested):** seeds outside 43000–43015 refused; a check episode accepts only dev 42152; `run` refuses if any
  `evidence/sealed_1_*/result.json` exists; a child never overwrites a per-seed report; model sha256 must equal the
  milestone agent's; no non-test module imports the driver or names a block-1 seed.
- **Report fields** (agent and teacher, dev and sealed): clears, deaths, clear-as-cap mean (20,000 if won, else alive
  frames), mean alive (report-only), Bombs, fatal outward-wall decisions (`survival_dodge_audit`), distinct first-hit
  decisions (F2; M54's first-hit definition), Wilson 95% interval of the clear rate. **Generalisation gap** = dev −
  sealed for clears, deaths, clear-as-cap and mean alive.

## Pipeline checks (dev 42152 only; no sealed episode)

See `checks/checks.json`.

**PASS** (25,077 decisions ≤ 30,000; library sha256 `398343e0…357c`, local `build_rebuilt_sim.sh` build with headless
SDL3 3.4.12, `validate_rebuilt_sim` PASS; torch 2.9.1+cu128 CPU):
- agent child on 42152 = M54 committed `e24_s3cur_of_48500/eval_s1/s1_42152`: trace 12,590/12,590 rows, report,
  observer rows 12,590, laser log 12,591 rows and fatal.json all identical (won, 1 death, 12,519 alive frames);
- teacher child on 42152 = M37 committed `eval/s1_m3/42152`: trace 12,487/12,487 rows, report and laser counts
  identical (won, 0 deaths).

## Result (report-only, G2) — 2026-12-02 08:45–08:54 SGT

32/32 episodes rc 0 (16 agent, then 16 teacher; 2 processes; longest 48 s). **Sealed decisions 403,801** (≤ 500,000;
no teacher seed skipped) + checks 25,077. Every sealed seed 43000–43015 played exactly once per policy.

| Stage 1 Easy, 20k cap | Clears (Wilson 95%) | Deaths | Clear-as-cap mean | Mean alive (report-only) | Bombs | Distinct first-hit decisions (no-hit episodes) |
|---|---|---|---|---|---|---|
| Agent E24-48500, **dev** 42152–42167 (M54) | 16/16 (0.81–1.00) | 7 | 20,000 | 12,431.4 | 0 | 7 (9) |
| Agent E24-48500, **sealed** 43000–43015 | **16/16** (0.81–1.00) | **13** | 20,000 | 12,368.1 | 0 | 11 (5) |
| Teacher v3-m3, **dev** (M37) | 15/16 (0.72–0.99) | 8 | 19,413.6 | 12,446.0 | 0 | 4 (12) |
| Teacher v3-m3, **sealed** | 16/16 (0.81–1.00) | 9 | 20,000 | 12,771.8 | 0 | 7 (9) |

**Generalisation gap (dev − sealed):** agent clears **0**, deaths **−6** (more deaths on sealed), clear-as-cap 0, mean
alive +63; teacher clears −1, deaths −1, clear-as-cap −586, mean alive −326.

- The milestone agent clears every sealed seed, as on dev: no clear-rate gap at n = 16. It dies more often on the
  sealed block (13 vs 7; deaths per seed 0/1/0/1/1/1/0/2/0/1/1/1/0/2/1/1), while the teacher's death count is
  about the same (9 vs 8). So the agent's sealed deaths are 1.44 × the teacher's (dev: 0.88 ×). Small counts: one
  episode per seed, Poisson-scale noise on 7 vs 13 is large.
- Agent first hits on the sealed block come at decisions 7,266–11,417 (late stage and boss fight); none earlier.
- **Fatal outward-wall decisions:** dev 0 (agent and teacher, from `survival_dodge_audit`). On sealed seeds this field
  is **unavailable**: `survival_dodge_audit.analyze` refuses sealed-seed rows by design (`InvalidTrace: sealed final
  seed data are not allowed for RSI diagnostics`, a pre-G2 guard). It was not circumvented. The agent runs with the
  wall mask on (the same 12 px outward rule), so an outward command within the margin cannot be executed.
- Post-preregistration driver change (report plumbing only, no criteria exist): `_per_seed` now records why
  fatal outward is unavailable instead of a bare null; `finalize` re-run on the same episode files.

Nothing here may be used for training, tuning, early stopping, checkpoint selection or method choice. The next sealed
check (block 2 = 43016–43031) needs a new G2 milestone and ≥ 72 h after this one.

Files: `checks/` (dev 42152 pipeline check), `agent/` and `teacher/` (per-seed trace, report, laser log, observer and
fatal.json for the agent, .tsr of won episodes), `run_meta.json`, `result.json`, `SHA256SUMS`.
`python3 research/rsi/sealed_eval.py recompute research/rsi/evidence/sealed_1_20261202` → result_reproduced.
