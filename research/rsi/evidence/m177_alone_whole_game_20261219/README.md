# M177 — SAFE-215 alone on the whole game, Easy, one credit (lane A; report-only map)

Brief `claude/taisei-rsi-worker-brief-20261219.md`, lane A 2 (supervisor Cycle 132). Driver `research/rsi/m177_alone_whole_game.py`: every stage is M169's pinned
evaluation child (`m169_safe_eval.py`: policy argmax, native wall mask, learned Bomb head unforced, no shield, no rule, swept inputs, skip loader) run inside M161's
whole-game process (`whole_game.py`: one native player, next stage by `taisei_sim_next_stage`, repository modules restored between stages, QA-19 account on every
step). Seeds 173000–173095 (16 games × three lineages), pipelines 175470–175475. Rule, budget and launch gate in the driver's docstring.

## Step 0 — PASS (233,885 decisions of 400,000; `checks/checks.json`)

- **(b) identity:** M169's committed CP3 S5E episode 48500 / 182482 (Intel runner, 15,224 decisions) played by the child inside the whole-game process (fresh
  reset, whole-game library) and by M169's own child (separate process, normal library, run mode with its input/logit recorder switched on): every input vector
  and movement logit equal on **all 15,224 forward passes** (the brief asks for the first 2,000); both equal the committed episode on every tti row and record field
  (only `task` differs). The M169 child was charged its worst case (30,015) because its record is assembled afterwards.
- **(a) pipeline game** (48600, 175470–175475; runner run 50359429532, Intel Xeon): **5 stages cleared, lost on Stage 6** (not counted); chain and account clean
  at every step and stage change (lives gained by score 0 / 1 / 1 / 1 / 0 at the five stage changes); every cleared stage genuine; swept inputs with the
  independent recomputation on every stage; open-loop replay equal at all six stage starts and ends; the game's own `--verify-replay` passes on the single `.tsr`
  (stages 1–6 entered; control without instant dialogue desyncs). 94,323 decisions.
- Seed scan 173000–173095 and 175470–175479: free. Models = M169's SAFE-215 of each lineage (its gate).

## Limits
- One pipeline game was seen (it reached Stage 6 alone); it is not counted.
- 12 shards at their stops (7.2M) do not fit under the 6M hard stop: shards 0–8 start first, shards 9–11 only when `launch_gate()` holds.
- The stage's own genuine-clear check is M169's (`m110.genuine_learned` through M153's `assemble`); the whole-game tests (chain, account, balance) are M161's.
