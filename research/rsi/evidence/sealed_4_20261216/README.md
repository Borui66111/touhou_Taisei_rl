# SEALED-4 — sealed-seed generalisation check of milestone 4 (governance G2)

**Task:** brief `claude/taisei-rsi-worker-brief-20261216-c.md` lane A 3 (= brief 20261215 lane A 3), dispatched by the supervisor (Cycle 106,
2026-12-16). **Driver:** `research/rsi/sealed4_eval.py` 72dff500… (unchanged since it was written under brief 20261216; tests
`test_sealed4_eval.py`). **G2 approval record:** ledger event "SEALED-4 (worker lane A): record …" (T-20261128-484, human_review, first SEALED-4 commit),
quoting the user's 2026-12-01 12:15 SGT approval and the dispatch.

No sealed episode is played before 2026-12-16 15:16 SGT (enforced in code, in `run` and in every sealed child).

## Preregistration (T-20261128-485; written before any sealed episode)

- **Milestone agent (fixed by the supervisor on dev only, Cycle 98):** B89-COMBO lineage 48600 = M106 ARM-B index-89 (sha256 `49891ff2…148a`, M112's
  committed gate) in M136's K1 stack: S30F shield + M98 Bomb rule + M112 learned-request layer, **Bombs allowed**, deterministic argmax, wall mask on,
  **Stage 2, Hard (3)**, Reimu A, 20,000-decision cap. The episode is M136's K1 child sequence; the only difference is the seed gate. `m136_new_rows.py`
  7da7ab59… is sha256-pinned. Read-only observers fail closed: difficulty 3 and stage 2 at reset and at every pre-step state, M97's native observer.
- **Dev reference:** the committed M136 CP2 S2H episodes of the same lineage (42152–42167): **12/16 genuine clears, 33 deaths, mean 20k value
  17,894.56**, mean alive 13,896.69, 59 Bombs, Wilson 95 % [0.505, 0.898]. This lineage was the best of three on dev, so some regression is expected.
- **Reference:** teacher v3-m3 (M37 path, margin 3, wall mask off as committed, no Bombs) on the same 16 seeds, Stage 2 Hard, 20k. It has no committed
  Stage 2 Hard dev run, so it is reported sealed only.
- **Seeds:** block 4 = **43048–43063**, each played once, only at ≥ **2026-12-16 15:16 SGT** (enforced in code). Order: the 16 agent episodes, then the 16
  teacher episodes, 2 processes; an episode is launched only if actual + reserved + 20,015 ≤ **500,000** sealed decisions. The teacher is cut first; seeds
  not run are reported, not imputed. If the run cannot finish by 16:15 SGT it is not started (brief).
- **Report-only (no verdict):** clears and genuine clears, deaths, mean 20k value (20,000 if cleared else alive frames), mean alive (report only), Bombs,
  fatal outward-wall decisions (`sealed_task='SEALED-4'`), distinct first-hit decisions, Wilson 95 % interval, shield overrides, boss phase reached;
  generalisation gap = dev − sealed (agent). These numbers must never be used for training, tuning, early stopping, checkpoint selection or method
  choice. UNVERIFIED until the auditor has reviewed the driver and the result.

## Pipeline checks (done before this preregistration; dev seeds only, no sealed seed) — `checks/checks.json`: **all PASS**, 25,904 decisions

| Check | Result |
|---|---|
| Agent, dev 42152 S2H (re-simulated M136 CP2 episode) | identical to the committed episode on all 20 compared fields (report, trace, shield rows, Bomb / learned / native / stage records); not cleared, as committed; stage 2 + Hard checked at all 8,586 steps |
| Agent, dev 42153 S2H (the committed **clear**, VID-4) | identical on all 20 fields; **genuine clear**; 14,982 steps checked |
| Teacher, dev 42152 S3E at the 10k cap (re-simulated M37 episode) | trace 2,336 rows, report and laser counts identical to M37's committed `eval/s3_m3/42152.*` |

Order note: the brief lists human_review → prereg → checks; I ran the checks first (as SEALED-3 did), so that a driver fault would have been found
before the preregistration. They touch dev seeds only. The driver needed no change.

Environment: library 0a1eba21… (validate_rebuilt_sim PASS), torch 2.9.1+cu128 CPU, Python 3.13.18, Intel Xeon @ 2.30 GHz, pinned math env.

## Result — REPORT-ONLY (G2), run 2026-12-16 07:16:05 → 07:29:48 UTC (15:16–15:30 SGT); UNVERIFIED until audited

**No verdict, no selection.** These numbers are a generalisation report on sealed block 4 and must never be used for training, tuning, early stopping, checkpoint
selection or method choice. Per-seed rows: `result.json`; per-job decisions and wall time: `run_meta.json`; every file: `SHA256SUMS` (`recompute` → reproduced, 0
manifest mismatches; a separate raw recount gives the same clears, deaths and mean value). Ledger: T-20261128-484 (G2 record), T-20261128-485 (preregistration), T-20261128-495
(result).

| Stage 2 Hard, 20k cap | Clears (genuine) | Deaths | Mean 20k value | Mean alive (report only) | Bombs | Fatal outward | Distinct first hits | Wilson 95 % (clear rate) | Decisions |
|---|---|---|---|---|---|---|---|---|---|
| B89-COMBO-48600, **sealed** 43048–43063 | **7/16 (7)** | 37 | **14,872.81** | 12,533.88 | 60 | 0 | 16 | [0.231, 0.668] | 203,052 |
| B89-COMBO-48600, dev 42152–42167 (M136 CP2) | 12/16 (12) | 33 | 17,894.56 | 13,896.69 | 59 | — | — | [0.505, 0.898] | 224,638 |
| teacher v3-m3, **sealed** 43048–43063 | 0/16 | 48 | 1,531.19 | 1,531.19 | 0 | 0 | 15 | [0.000, 0.194] | 27,699 |

**Generalisation gap (dev − sealed), agent:** clears **+5**, mean 20k value **+3,021.75**, deaths −4. The agent does worse on the sealed block than on dev. The gap points the way
the preregistration expected, because this lineage was the best of three on these same dev seeds; the two intervals still overlap, so 16 seeds cannot size it well. The
committed fresh-seed run of the same agent (M144, seeds 181000–181031) had 18/32 = 56 %, between the two. So dev 12/16 overstates this agent, but it does clear Stage 2
Hard on seeds nobody had played.

Agent detail: the 7 clears (43048, 43049, 43052, 43055–43058) all pass the native checks (stage clear, no game over, before the cap, not practice, no continues, final stage 2, 0
unexplained invulnerable frames), with 1–2 deaths each; the 9 non-clears are game overs with 3 deaths, five of them at boss phase 4 or 5. All 32 jobs rc 0, nothing
cut, 230,751 sealed decisions ≤ 500,000. Block 4 is spent.
