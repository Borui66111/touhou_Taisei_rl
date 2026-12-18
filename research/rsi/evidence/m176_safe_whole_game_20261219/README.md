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
