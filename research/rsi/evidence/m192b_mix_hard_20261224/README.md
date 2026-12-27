# M192b — the per-stage policy composition over the whole HARD game on one credit (lane A)

Brief `claude/taisei-rsi-worker-brief-20261224.md`, lane A 2 (supervisor Cycle 163, the SUPPORTED branch of M192). Driver `m192b_mix_hard.py`, a thin wrapper
over the **pinned** `m192_mix_stage_policy.py` (sha256 `ecd73534…`, itself pinning `m190_move_whole_game.py` → `m178_safe_base_fresh.py` → M176 → M167 → M161
and M190's probe files); tests `test_m192b_mix_hard.py` (31 pure tests, its own process); separate stdlib raw recount `recount/raw_recount.py` (committed before
any counted game, and asserting the driver's own gating set — see below). No pinned file is edited; the wrapper only puts its own constants over M192's module
and calls M192's own `rebind`, so the switch, the children, the models, the per-stage checks, the queue, the shards, the loader and M176's pinned bootstrap are
M192's, unchanged.

**H192b.** The whole-game stack that uses **MOVE's stack child for Stages 1–5 and SAFE-215's for Stage 6** loses fewer lives over the whole **Hard** game on one
credit than the all-SAFE-215 stack (M178's Hard arm). No training: the same composition of two already verified components that M192 measured on Lunatic
(T-20261128-650: lives lost 339 v 375, L 0.904, bootstrap upper 0.9683, clears 48 of 48 v 46 of 48, SUPPORTED-unverified). The reason to test Hard is that M192's
gain was measured on one difficulty and the clear headroom there was lineage 48700's alone; the Hard comparator already clears **47 of 48**, so on this panel the
lives ratio carries the test and the clears bar is a guard.

- **Arm MIX-6:** M192's composition exactly (one credit, QA-19 account, stage-change balance, FULL + LASER, instant dialogue, one native process per game, the
  open-loop replay and the game's own `--verify-replay`), with the child chosen by the stage number at each stage start: **stages 1–5 = M190's MOVE branch**
  (M186's child, call for call), **stage 6 = M176's SAFE stage unchanged** (= M178's SAFE arm). The model is chosen per stage in the parent: MOVE = M182's MOVE
  of the lineage (M182's gate), SAFE = M173's SAFE-215 (M173's gate).
- **Seeds:** M178's **Hard** game starts **173096–173191** (16 games × 3 lineages = 48; six consecutive seeds per game), played once more by MIX only.
  **Comparator = M178's committed SAFE Hard games** (`evidence/m178_safe_base_fresh_20261219/cp1/safe`, sha-checked against M178's manifest, loaded by M178's own
  loader, reproducing its `result.json`), **not replayed**. Pipeline **190706–190711** (strict scan first: free). No dev seed (42152–42167), no sealed seed.
- **WHICH CHECKS GATE AND WHICH ONLY REPORT** — the standing rule the supervisor set in Cycle 163 after M192's hand-over disagreement. The driver prints both
  lists in `checks/checks.json` and `result.json`, and `recount/raw_recount.py` asserts **exactly** this gating set, so a disagreement would surface in step 0 and
  never at collect.
  - **GATE (verdict):** L = lives lost MIX / SAFE ≤ **0.95** AND the paired-game bootstrap 95 % upper bound of L < **1.00** (10,000 resamples,
    `random.Random(176)`, ratio of sums — M176's pinned bootstrap) AND D = MIX − SAFE genuine one-credit clears ≥ **0** AND every clear of both arms genuine
    (one credit, no continue / practice / game over, chain, account, balance, no unexplained invulnerability) AND no lineage loses more than **2** clears AND the
    lowest-seed MIX clear replays digest-equal and passes the game's own `--verify-replay` AND the **hand-over gate** below holds in every counted game.
  - **HAND-OVER GATE (per game, at the Stage 5 → 6 change):** deaths and Bombs used carry **exactly**; **lives, Bombs and life fragments never fall**; every
    `bomb_fragments` fall is exactly **−400 fragments with the Bomb count +1** (fragments converting into one Bomb — a gain); M161's balance reports no failure
    at the stage change.
  - **REPORT, never gating:** `stored_power` (and the score-like quantities) falling at the stage change. That is the engine's own stage-change accounting, not
    the composition: the same strict rule fires on the **switch-free** SAFE-215 comparator, whose one child plays Stages 5 and 6, in **18 of its own 48 Hard
    games** and 19 of its own 48 Lunatic games (recomputed by this driver and by the recount from M178's committed game files; the ruling is recorded in
    T-20261128-650 and `evidence/m192_mix_stage_policy_20261223/checks/handover_defect.json`). Also report-only: L ≤ 0.93 (M190's bar); lives lost / Bombs
    (learned / rule) / games lost by stage; resources carried into Stage 6; clears with ≤ 1 life in reserve; frames per lost life; by lineage and without 48700.
  - **FALSIFIED** iff L ≥ 1.00 OR D ≤ −3. Anything else, or an integrity failure, is **INDETERMINATE**.
  - **No MOVE-WG comparator exists on this panel:** M190 (MOVE over the whole game) is Lunatic only, so there is no whole-game MOVE arm and no additive
    prediction here. M192's Lunatic ones are not applicable and are not reported.
- **Budget:** soft **5,500,000**, hard **6,500,000** in all (step 0 + 48 games + one replay), expected ≈ 5.4M.
  **Written deviation from the dispatch's "M192b ≤ 5.0M", before any counted game:** a 48-game Hard panel cannot fit in 5.0M. M178's own 48 committed SAFE Hard
  games cost **5,129,274** decisions (mean 106,860, max 110,735) and M192's 48 MIX Lunatic games cost 5,015,718, so the games alone are ≈ 5.0–5.1M before step 0
  and the replay. The budget is therefore M192's, unchanged, the panel is **not** cut (cutting it would unpair it from the comparator), and the deviation is
  disclosed in the preregistration and at END. Governance caps are untouched (G7: ≤ 20M per candidate, day total far below the 135M launch margin).
  48 own worst cases (150,090 each) do not fit the hard stop, so the games run in two waves of **one game per shard, every stop equal to one game's own worst
  case** (no game is ever refused): `main` = the first **39** games of the queue; `rest` = every game still missing (normally the last 9), launched only when
  `rest-stops` shows that step 0 + the charged decisions of finished main shards + the stops of unfinished ones + all rest stops + the replay reserve stay inside
  6,500,000, else INCOMPLETE. 400,000 + 39 × 150,090 + 150,090 = **6,403,600 ≤ 6,500,000** (40 main games would not fit). A crashed game follows
  T-20261128-470 / T-20261128-538: its folder is moved unchanged and the shard is relaunched unchanged.

## Step 0 (limit 400,000; local Intel Xeon @ 2.10 GHz, pinned math env)

- **(a) identity:** with the switch forced to SAFE for every stage, M178's committed SAFE **Hard** game **48700 / 173168** (Intel Xeon 6975P-C runner, cleared,
  103,273 decisions) played through this file equals it on every field, stage record, side record and replay-file event, and on its decision count.
- **(b) the switch itself:** one MIX Hard pipeline game **48600 / 190706** (`--check`: independent swept recomputation) records MOVE for stages 1–5 and SAFE for
  stage 6 (per-stage model sha and that child's side records), with chain / account / balance clean, no unexplained invulnerability, the open-loop replay equal
  at every stage start / end and the game's own `--verify-replay` passing.
- **(c) the hand-over GATE** is clean on that game (the gate above — not the strict rule the supervisor ruled defective).
- **(d)** the seed scan of 190706–190711 is free (strict: no seed-keyed integer in any committed evidence or fan-out result file, no 6-digit number in any other
  task's ledger event). **(e)** both model gates equal (file sha = committed sha, per lineage and child).
- **(f) report only:** M192's committed probe evidence, sha-checked against M192's manifest. **No probe game is played here:** this file's MOVE branch *is*
  M192's, pinned by sha256, and M192's step 0 (b) already compared it with M190's two committed probe files (630 inputs, movement and skill logits, 200 rows).
  That, and gating step 0 (c) on the hand-over gate instead of the strict rule, are the only differences from M192's step 0, and both are written down here
  before any counted game. Expected spend ≈ 320,000 of 400,000: identity ≈ 103,000 + pipeline ≈ 105,000 + its replay ≈ 105,000.

## Files

- `checks/checks.json` — step 0: pins, driver shas, library shas, the seed scan, the model gates, the identity game, the pipeline game, the hand-over gate,
  M192's probe reference, the comparator's own rate on the strict rule, the charged decisions, and the GATING / REPORTING lists.
- `checks/identity/`, `checks/pipeline/`, `replay.json` — the step-0 games and the pipeline game's open-loop replay.
- `cp1/mix`, `rest/mix` — the 48 counted games, copied from the committed runner outputs (manifests checked).
- `result.json` — the verdict under the bars above, with `gating_checks`, `reporting_checks`, `handover_gate` and the report.
- `recount/raw_recount.py` — the independent stdlib recount (no project import) of L, D, the bootstrap, the per-stage switch and the hand-over **gate**.
- `SHA256SUMS` — manifest over every file in this folder.

## Result — INDETERMINATE (ledger T-20261128-659)

Every gating condition of T-20261128-653 is met **except the paired bootstrap**, so the preregistered verdict is **INDETERMINATE**; FALSIFIED is excluded.

| | MIX | SAFE-215 | bar | met |
|---|---|---|---|---|
| lives lost (48 paired Hard games) | **248** | 269 | L ≤ 0.95 | **L = 248/269 = 0.9219** ✓ (also ≤ 0.93) |
| paired bootstrap 95 % interval of L | [0.84502, **1.00778**] | | upper < 1.00 | **✗ — 1.0078** |
| genuine one-credit clears | **48** of 48 | 47 of 48 | D ≥ 0 | **D = +1** ✓ |
| per-lineage clears | 16 / 16 / 16 | 15 / 16 / 16 | no lineage loses > 2 | ✓ |
| per-stage model = the child the switch names | **288 of 288** | — | all | ✓ |
| hand-over GATE | **48 of 48 clean** | — | every counted game | ✓ |
| lowest-seed clear 48500 / 173096 | digest-equal + `--verify-replay` | — | — | ✓ |

`recompute` → `result_reproduced true`. The independent stdlib recount (committed before any counted game, asserting exactly the driver's gating set) agrees on
every number: L 248/269, bootstrap [0.845018, 1.007782], D +1, per-lineage 16/16/16 v 15/16/16, 288 stage models, hand-over gate 48/48.

**Reading.** The point estimate carries over from Lunatic almost unchanged (L 0.922 v 0.904; D +1 v +2) and the per-stage pattern is the same — lives lost MIX v
SAFE by stage **S1 0 v 4, S2 4 v 1, S3 36 v 36, S4 7 v 14, S5 93 v 91, S6 108 v 123** — but on Hard the paired variance is larger and 48 pairs do not put the
95 % upper bound below 1.00. The result is consistent with M192 and does not establish it on Hard; nothing here weakens M192, which is verified on its own panel.
Report only: without 48700 L is 0.955 (per-lineage L 0.978 / 0.931 / 0.857), and the strict "nothing the player holds falls" rule flags 13 of 48 MIX games
(`stored_power` only) against 18 of 48 on the switch-free SAFE-215 Hard comparator — the defective check the supervisor ruled on in Cycle 163.

**Decisions:** 5,467,375 in all (step 0 312,727 + 48 games 5,050,978 + the replay 103,670), inside the 6,500,000 hard stop. The 39 main shards and the 9-game rest
wave all succeeded; nothing was cut and no episode failed.
