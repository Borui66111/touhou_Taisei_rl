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

## Result: H190 INDETERMINATE (lane A, 2026-12-23; collected locally on Intel, pinned math env, torch 2.9.1, normal library 93baa403…, whole-game library 0d815bfd…)

Games: `m190-main-20261223` (46 shards, one game each, rc 0 × 46, nothing cut, longest 3.0 h; Intel / AMD runners) + `m190-rest-20261223` (rest-s0, run
51244467615, the last 2 games 48600 / 173282 and 48700 / 173282, rc 0, nothing cut, 1.7 h, Intel). `collect` (manifests checked) → `cp1/move`, `rest/move`,
`result.json`; `recompute` reproduces it (`result_reproduced: true`); the separate stdlib recount `recount/raw_recount.py` → `raw_recount.txt` agrees
(362 / 375, D 0, bootstrap [0.9015, 1.0325], per lineage as below).

| | MOVE-WG | SAFE-215 (M178, committed) |
|---|---|---|
| lives lost (48 games) | **362** | 375 |
| one-credit clears | **46** | 46 |
| clears by lineage 48500 / 48600 / 48700 | 14 / 16 / 16 | 16 / 16 / 14 |
| lives lost by lineage | 137 / 121 / 104 | 126 / 124 / 125 |

- **L = 362 / 375 = 0.9653** (bar ≤ 0.93: **missed**); paired bootstrap 95 % [0.9015, 1.0325] (upper < 1.00: **missed**); **D = 0** (bar ≥ 0: met);
  lineage guard −2 / 0 / +2 (no lineage loses > 2: met); every clear of both arms genuine, no chain / account failure (met); the lowest-seed MOVE clear
  48500 / 173192 replays equal at every stage start / end (6 stages, 104,251 steps) and passes the game's own `--verify-replay` (desyncs without instant
  dialogue, as the control expects) (met). FALSIFIED needs L ≥ 1.00 or D ≤ −3: not met. → **INDETERMINATE**.
- **Report only.** Lives lost by stage MOVE / SAFE: S1 1 / 12, S2 4 / 13, S3 53 / 55, S4 19 / 26, S5 108 / 110, S6 177 / 159 (MOVE's saving is in Stages
  1–4; it loses more lives in Stage 6). Games lost: Stage 6 only, 2 / 2. Bombs used by stage MOVE / SAFE: 117 / 132, 29 / 54, 192 / 183, 103 / 137, 338 / 352,
  552 / 484 (total 1,331 / 1,342) — MOVE keeps Bombs through the early stages and spends more in Stage 6. Learned / rule Bombs (attributed stages) by stage
  MOVE: 105 / 7, 29 / 0, 123 / 6, 83 / 10, 155 / 84, 283 / 106; SAFE: 91 / 22, 49 / 1, 105 / 11, 84 / 17, 147 / 78, 176 / 64. Clears with ≤ 1 life in reserve
  16 / 18. Frames per lost life 13,753 / 13,665. Per-lineage L 1.087 / 0.976 / 0.832; without 48700: L 1.032 over 32 pairs, clears 30 / 32.
- **Reading:** M186's stage-level gain carries only partly to the whole game: MOVE loses ~3.5 % fewer lives than SAFE-215, from the early stages, but not the
  preregistered 7 %, and the gain comes from lineage 48700 (48500 loses more lives and 2 clears). Neither SUPPORTED nor FALSIFIED.

Decisions: step 0 328,659 + main 4,777,085 + rest 201,567 + replay 104,251 = **5,411,562** (soft 6.5M, hard 7.5M).
