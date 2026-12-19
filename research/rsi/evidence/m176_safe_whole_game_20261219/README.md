# M176 — SAFE-215 as the base of the final stack, whole game on one credit, Hard + Lunatic (lane A)

Brief `claude/taisei-rsi-worker-brief-20261219.md`, lane A 1 (supervisor Cycle 132). Driver `research/rsi/m176_safe_whole_game.py`: a thin wrapper over M167's
pinned driver (M161's whole-game module, the QA-19 account, the genuineness test, the open-loop replay; the stack FULL + LASER) in which every stage installs
SAFE-215 exactly as M173's episode child does (M157's swept inputs with M170's sync-check answer, M166's installer, the swept record, M169's skip loader and
M173's policy record). SAFE plays M167's seeds (Hard 175500–175595, Lunatic 175600–175695); REF = M167's committed games, not replayed. Rule, budget and the
two launch waves in the driver's docstring and the preregistration.

## Step 0 — PASS (368,289 decisions of 700,000; `checks/checks.json`)

- **(a) REF needs no replay:** M167's committed Hard game 48500 / 175590 (Intel runner; lost on Stage 6; 99,091 decisions) replayed in this driver with
  SHORT-143 under FULL + LASER is equal on **170 of 170 comparisons**: every stage's fields and records (M136's comparison + every layer record), the game record
  with its account, and the replay file's events. The module state after importing M173 then M167 equals the state after importing M167 alone (checked once on
  every attribute of every repository module; only the print order of nested sets differs).
- **(b) SAFE pipeline game** (48600, 175462–175467; runner run 50357908344, check mode with the independent swept recomputation): **6 stages cleared on one
  credit** (not counted), 5 lives lost, lives at the stage ends 2 / 3 / 4 / 4 / 5 / 4; chain, account and stage-change balance clean; every stage genuine; the
  skip record (SAFE-215 2f979091…, skip weight e85d10ea…) and the swept record present and checked on load on every stage; open-loop replay equal at all six
  stage starts and ends; the game's own `--verify-replay` passes on the single `.tsr` (stages 1–6; the control without instant dialogue desyncs). 104,537
  decisions, 6,174 s on the runner.
- **(c) SAFE in the whole-game process = SAFE in M173's stack:** M173's committed SAFE pipeline episode s6h / 48600 / 187560 played in this driver's
  whole-game process (fresh reset, whole-game library) and by M173's own child (re-run here, normal library) — both equal the committed episode on 29 of 29
  fields and records (swept and skip records included), and the two runs are equal on **every input vector and movement logit of all 30,062 forward passes**.
- Seed scan 175461–175469: free. Models: SAFE-215 of each lineage (M173's gate), SHORT-143 (M150's gate).

## Disclosures
- **The first local step-0 attempt was killed** after my own `git stash -u` removed its files mid-run (≈ 13 min in; Stage 1 of the identity game finished,
  12,765 decisions, plus partial Stage 2, partial (c) episodes: ≤ 0.1M decisions in all, not in the step-0 total). The second attempt ran from a clean directory.
- **The first runner launch of (b) (pipeline 175460) was cancelled in its plan job, before any game:** 175460 is named in M174's unplayed pipeline range
  (T-20261128-580), so the pipeline moved to 175462–175467.
- REF's outcomes (M167: 46 + 43 of 96 cleared, 724 lives lost) are known before SAFE plays; same seeds on purpose (brief).

## Result — INDETERMINATE (final; `result.json`, recompute equal, separate raw recount `recount/raw_recount.py` equal)

**Every primary condition holds, but the preregistered guard is breached: lineage 48700 loses 4 clears (> 2), which turns SUPPORTED into INDETERMINATE.**
Collected 2026-12-19 08:53–09:05 SGT (lane A, Cycle 135 dispatch) from the 32 committed shards (24 wave 1 + 8 wave 2; every runner rc 0, no game error, no
cut, 96 of 96 SAFE games). Prereg T-20261128-587 unchanged.

| Condition (pooled 96 paired games) | Bar | SAFE v REF | Holds |
|---|---|---|---|
| L = lives lost, SAFE / REF | ≤ 0.93 | 637 / 724 = **0.8798** | yes |
| D = clears SAFE − REF | ≥ 0 | 91 − 89 = **+2** | yes |
| paired-game bootstrap 95 % upper bound of the ratio | < 1.00 | **0.9343** (lower 0.8280) | yes |
| all SAFE clears genuine (one credit, chain + QA-19 account + stage-change balance clean) | all | 91 of 91; 0 chain / account failures | yes |
| lowest-seed SAFE clear per difficulty replays digest-equal | both | Hard 48500 / 175500, Lunatic 48500 / 175600: open-loop replay equal on all 6 stages; the game's own `--verify-replay` passes on stages 1–6 (the control without instant dialogue desyncs, as expected) | yes |
| **guard: no lineage loses > 2 clears** | each ≥ −2 | 48500 **+5** (32 v 27), 48600 **+1** (31 v 30), 48700 **−4** (28 v 32) | **no** |

FALSIFIED needs ratio ≥ 1.00 or D ≤ −3: neither holds.

| Arm / difficulty | Clears (48500 / 48600 / 48700) | Lives lost | Lost by stage 1 / 2 / 3 / 4 / 5 / 6 | Clears with ≤ 1 life in reserve | Bombs | Frames per lost life |
|---|---|---|---|---|---|---|
| SAFE Hard | 47 of 48 (16 / 16 / 15) | 277 | 2 / 3 / 37 / 22 / 97 / 116 | 4 | 1,034 | 18,528.5 |
| REF Hard | 46 of 48 (14 / 16 / 16) | 329 | 2 / 7 / 47 / 18 / 100 / 155 | 13 | 1,131 | 15,838.9 |
| SAFE Lunatic | 44 of 48 (16 / 15 / 13) | 360 | 9 / 11 / 52 / 24 / 103 / 161 | 13 | 1,321 | 14,152.4 |
| REF Lunatic | 43 of 48 (13 / 14 / 16) | 395 | 7 / 18 / 57 / 37 / 102 / 174 | 20 | 1,335 | 13,126.3 |

- **Lives in reserve at the clears:** SAFE Hard 0:1, 1:3, 2:7, 3:14, 4:10, 5:6, 6:4, 7:2; REF Hard 1:13, 2:17, 3:7, 4:8, 5:1. SAFE Lunatic 0:6, 1:7, 2:6, 3:13,
  4:4, 5:8; REF Lunatic 0:3, 1:17, 2:15, 3:6, 5:2.
- **Stage 6 hits by killer (laser / end-point / swept-only), lives lost by killer in brackets:** SAFE Hard 131 / 90 / 17 (71 / 38 / 7); REF Hard 154 / 142 / 11
  (92 / 58 / 5); SAFE Lunatic 176 / 143 / 19 (95 / 59 / 7); REF Lunatic 180 / 146 / 16 (95 / 72 / 7).
- **Games whose outcome differs (12; every one ends on Stage 6):** SAFE clears, REF does not: 48500 / 175500 (H), 175590 (H), 175600 (L), 175672 (L), 175690
  (L); 48600 / 175600 (L), 175642 (L). REF clears, SAFE does not: 48600 / 175660 (L); **48700 / 175506 (H), 175642 (L), 175654 (L), 175660 (L)**. Lineage 48700
  wins no game that REF lost.
- **Decisions: 10,809,683** (step 0 368,289 + wave 1 7,664,701 + wave 2 2,562,548 + the two replays 214,145); soft 12M and hard 13.5M held. Games: Hard
  5,132,395, Lunatic 5,094,854. Runner wall 3,800–6,809 s per shard (longest cp1-w1-s15, 1.9 h); CPUs Xeon 6975P-C, Xeon Platinum 8573C, EPYC 7763, 9V45, 9V74.
- **Local collection:** normal library sha256 f77344d2…, whole-game library fb2d3a0c…, game executable 147331a7… (built in this session from the pinned
  scripts; library shas differ per build, as before). torch 2.9.1, math env as preregistered.

## Reading (not part of the verdict)
- SAFE-215 as the stack base loses 12 % fewer lives over whole games and keeps more lives in reserve at its clears (≤ 1 in reserve: 17 v 33 of the clears),
  with the gain concentrated on Stage 6 (277 v 329 lost there) and Stage 3. Clears move little (+2 of 96) because REF already clears 89.
- The guard breach is one lineage: 48700's SAFE-215 clears 4 games fewer than its SHORT-143 (all four end on Stage 6, three on Lunatic), while 48500 gains 5.
  The preregistered guard treats that as a lineage-level regression risk, so the base swap is not counted as an improvement from this run.
