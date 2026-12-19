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
