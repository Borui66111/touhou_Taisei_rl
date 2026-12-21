# M178 — SAFE-215 v SHORT-143 as the base of the final stack, whole game on one credit, Hard + Lunatic, fresh seeds, both arms played (lane A)

Brief `claude/taisei-rsi-worker-brief-20261219-b.md`, lane A 1 (supervisor Cycle 136). Driver `research/rsi/m178_safe_base_fresh.py`: a thin wrapper over
M176's pinned driver (sha 750e496f…), which itself wraps M167's (M161's whole-game module, the QA-19 account, the genuineness test, the open-loop replay; the
stack FULL + LASER). SAFE = M176's SAFE path (SAFE-215 installed as M173's episode child does). REF = M176's REF path (SHORT-143 under M167's stack; M176
step 0 (a) proved it equals M167's games on 170 of 170 comparisons; this task's step 0 (a2) repeats that proof through M178's names). Both arms play the same
fresh seeds: Hard 173096–173191, Lunatic 173192–173287 (16 games × 3 lineages per difficulty and arm, 96 paired games). Pipeline 175480–175485 (REF, 48600,
Hard). Rule (M176's, unchanged), budget and the launch gate: the driver's docstring and the preregistration.

## Step 0 — PASS (323,371 decisions of 400,000; `checks/checks.json`; runner job m178-step0-20261219, run 50427715968)

- **(a2) REF path = M167's games:** M167's committed Hard game 48500 / 175590 (lost on Stage 6; 99,091 decisions) played through M178's REF path (SHORT-143
  under FULL + LASER, `--identity`; AMD EPYC 9V45 runner, 2,206 s) is equal on **170 of 170 comparisons**: every stage's fields and records (M136's
  comparison + every layer record), the game record with its account, and the replay file's events. So the REF child is SHORT-143 in M167's stack from its
  first Stage 1 decision to the end of the game.
- **(a1) REF pipeline game** (48600, Hard 175480–175485, check mode): **6 stages cleared on one credit** (not counted), 7 lives lost, lives at the stage ends
  2 / 3 / 3 / 4 / 3 / 2; chain, account and stage-change balance clean; every stage genuine; M167's LASER switches on every stage; AIM restarts on every stage;
  open-loop replay equal at all six stage starts and ends; the game's own `--verify-replay` passes on the single `.tsr` (stages 1–6; the control without
  instant dialogue desyncs, as expected). 112,140 decisions + 112,140 replay steps, 3,463 s for the game.
- **(b) Seed scan:** 173096–173287 and 175480–175489 free (412,684 files, 199,192 seed integers, the ledger; no hit, no reservation).
- Models: SAFE-215 of each lineage (M173's gate), SHORT-143 (M150's gate), all equal to the committed shas.
- Not done, disclosed: step 0 ran on runners (the brief says local; this container has 2 CPUs); no SAFE pipeline game for this task (SAFE's path is M176's
  pinned one, whose step 0 (b) / (c) cover it; every SAFE stage's skip and swept records are checked on load).
- Local build for the checks: normal lib 508c2fb6…, whole-game lib b83532f7…; torch 2.9.1; math env as M176.

## Separate raw recount
`recount/raw_recount.py` (no project imports) was committed with the step-0 checks, before any counted game was played.

## Result — SUPPORTED (final; `result.json`, recompute equal, separate raw recount `recount/raw_recount.py` equal; awaits the supervisor and audit 37)

Collected 2026-12-21 12:12–12:21 SGT (lane A, Cycle 139 dispatch) from the 48 committed shards (every runner rc 0, no game error, no cut, 192 of 192 games, 96 pairs).
Prereg T-20261128-591 unchanged. The supervisor had read these outcomes with the same raw recount before this collection (Cycle 139); the numbers are equal.

| Condition (pooled 96 paired games) | Bar | SAFE v REF | Holds |
|---|---|---|---|
| L = lives lost, SAFE / REF | ≤ 0.93 | 644 / 713 = **0.9032** | yes |
| D = clears SAFE − REF | ≥ 0 | 93 − 85 = **+8** | yes |
| paired-game bootstrap 95 % upper bound of the ratio | < 1.00 | **0.9520** (lower 0.8550) | yes |
| all clears genuine, both arms (one credit; chain, QA-19 account, stage-change balance clean) | all | 178 of 178; 0 chain / account failures | yes |
| lowest-seed SAFE clear per difficulty replays digest-equal and passes `--verify-replay` | both | Hard 48500 / 173096, Lunatic 48500 / 173192: open-loop replay equal on all 6 stages, the game's own verifier passes on stages 1–6 (the control without instant dialogue desyncs, as expected) | yes |
| guard: no lineage loses > 2 clears | each ≥ −2 | 48500 **+3** (31 v 28), 48600 **+4** (32 v 28), 48700 **+1** (30 v 29) | yes |

| Arm / difficulty | Clears (48500 / 48600 / 48700) | Lives lost | Lost by stage 1 / 2 / 3 / 4 / 5 / 6 | Clears with ≤ 1 life in reserve | Bombs | Frames per lost life |
|---|---|---|---|---|---|---|
| SAFE Hard | 47 of 48 (15 / 16 / 16) | 269 | 4 / 1 / 36 / 14 / 91 / 123 | 2 | 1,022 | 19,067.9 |
| REF Hard | 48 of 48 (16 / 16 / 16) | 314 | 0 / 9 / 42 / 18 / 102 / 143 | 10 | 1,120 | 16,704.3 |
| SAFE Lunatic | 46 of 48 (16 / 16 / 14) | 375 | 12 / 13 / 55 / 26 / 110 / 159 | 18 | 1,342 | 13,665.3 |
| REF Lunatic | 37 of 48 (12 / 12 / 13) | 399 | 4 / 23 / 61 / 28 / 105 / 178 | 13 | 1,367 | 12,901.9 |

- **Report only:** ratio by lineage 0.893 / 0.879 / 0.939 (48700 alone 216 v 230, clears 30 v 29); pooled with M176's 96 pairs (192 pairs): 1,281 v 1,437 = 0.8914, bootstrap
  [0.8559, 0.9272].
- **Stage 6 lives lost by killer (laser / end-point / swept-only):** SAFE Hard 66 / 54 / 3, REF Hard 78 / 57 / 8; SAFE Lunatic 95 / 57 / 7, REF Lunatic 105 / 67 / 6.
- **Not better everywhere:** Hard clears 47 v 48; SAFE loses more on Stage 1 (16 v 4 lives over both difficulties) and on Lunatic Stage 5 (110 v 105); the Lunatic life ratio alone is
  375 / 399 = 0.94. All lost SAFE games end on Stage 6 (REF: one on Stage 5, ten on Stage 6, all Lunatic).
- **Decisions: 21,184,000** (step 0 323,371 + games 20,646,751 + two replays 213,878); soft 22M and hard 24M held. Runner wall 4,699–9,016 s per shard (longest cp1-s20, 2.5 h); six CPU
  types. Local collection: normal library 86793555…, whole-game library e6bd0f24…, game executable dd5fdc34…; torch 2.9.1; math env as preregistered.
