# M190 — MOVE's final stack over the whole Lunatic game on one credit (lane A)

Brief `claude/taisei-rsi-worker-brief-20261223.md`, lane A 2 (supervisor Cycle 153). Driver `m190_move_whole_game.py` (thin over the pinned
`m178_safe_base_fresh.py` → `m176_safe_whole_game.py` → M167 → M161; no pinned file edited); probe child `m190_m186_probe.py` (M186's own MOVE stack child,
step 0 (b) only); tests `test_m190_move_whole_game.py`; separate raw recount `recount/raw_recount.py` (stdlib only, committed before any counted game).

**H190.** The final stack with MOVE (M186's MOVE stack path, all six layers) loses fewer lives over the whole Lunatic game on one credit than the same stack
with SAFE-215 (M178's SAFE arm).

- **Arm MOVE-WG:** M178's whole game (one credit, QA-19 account, stage-change balance, FULL + LASER, instant dialogue) with M176's stage function replaced, for
  MOVE only, by M186's MOVE stack child call for call: M175's 18 appended moving-laser hit times, M170's sync-check answer, M166's installer, swept record,
  M169's skip loader, M175's 630-input loader, `<prefix>.m186.json`, M173's loaded-policy record. MOVE = M182's MOVE per lineage (M182's gate).
- **Seeds:** M178's Lunatic games 173192–173287 (16 × 3 lineages = 48; six consecutive seeds per game), MOVE only. **Comparator = M178's committed SAFE
  Lunatic games** (`evidence/m178_safe_base_fresh_20261219/cp1/safe`, sha-checked against M178's manifest, loaded by M178's own loader, reproducing its
  result.json: 375 lives lost, 46 of 48 clears). Pipelines 190694–190699.
- **Bars (48 paired games):** SUPPORTED iff L = lives lost MOVE / SAFE ≤ 0.93 AND D ≥ 0 AND the paired bootstrap 95 % upper bound of L < 1.00
  (10,000, random.Random(176)) AND every clear genuine (both arms) AND no lineage loses > 2 clears AND the lowest-seed MOVE clear replays equal and passes
  `--verify-replay`. FALSIFIED iff L ≥ 1.00 OR D ≤ −3. Else INDETERMINATE. M176's `final_rule` is called with MOVE in its arm slot, SAFE-215 in its reference slot.
- **Budget:** soft 6.5M, hard 7.5M. `main` = the first 46 games of the queue (one game per shard, stop = own worst case 150,090); `rest` = the last 2 games
  (48600 / 173282, 48700 / 173282), one job after all 46 are committed, stop = min(300,180, 7.5M − used − 150,090), else INCOMPLETE.

## Step 0: PASS (328,659 decisions <= 400,000; local Intel Xeon @ 2.30 GHz, pinned math env, torch 2.9.1; normal library ca5eb781..., whole-game library be576fde...)

`m190_move_whole_game.py local` then `step0` -> `checks/checks.json`:
- **(a) identity:** M178's committed SAFE Lunatic game 48600 / 173228 (Intel runner cp1-s19, cleared, 102,860 decisions) played through M190's SAFE names equals it
  on all 182 comparisons (game record incl. account, every stage's records and skip / swept side records, the replay file's events).
- **(b) probe:** the first 200 forward passes of the MOVE-WG child (the pipeline game's Stage 1, whole-game library) and of M186's own MOVE stack child
  (`m190_m186_probe.py`, normal library) on Stage 1 Lunatic 48600 / 190694: inputs (630), movement logits and skill logits equal on every row.
- **(c) pipeline:** MOVE-WG 48600 / 190694 (--check, independent swept recomputation) cleared the whole game on one credit (6 stages, 102,892 decisions):
  chain and balance clean, every stage's side records clean (630 inputs, add_in, skip layer, swept record), open-loop replay equal at every stage start / end,
  the game's own --verify-replay passes (and desyncs without instant dialogue, as the control expects). Not counted.
- **(d)** seed scan of 190694-190699 free; model gates (M182's MOVE, M173's SAFE-215) equal; 328,659 + 46 x 150,090 + 150,090 = 7,382,889 <= 7.5M.

Decisions: identity 102,860; pipeline 102,892; its replay 102,892; probe 20,015 (charged at its worst case: the probe ends after 200 forward passes).
