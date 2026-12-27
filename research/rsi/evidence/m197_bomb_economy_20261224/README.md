# M197 — the Bomb-economy counterfactual (what a hold rule could at most win) and the supply headroom

Lane B, **report-only**. Brief `claude/taisei-rsi-worker-brief-20261224-d.md` § B1 (supervisor Cycle 166).
**No game was played, no replay was run, no model was loaded, nothing was trained, no pinned file was edited, no bar was applied
and there is no verdict.** Decisions spent: **0**.

## Ex ante

M195's CP0 shard outputs are landing on this branch while this ran. `analyze/m197_bomb_economy.py` routes **every** file read
through one function that refuses any path containing `m195` (any case) and counts the evidence directory of each file it opens.
`economy.json: inputs` records the result: `no_m195_path_read` **true**, `forbidden_substring_seen` **empty**, `read_roots`
`{m178_safe_base_fresh_20261219: 1584, m190_move_whole_game_20261223: 1488, m192_mix_stage_policy_20261223: 1489,
m196_lives_diagnosis_20261224: 1}`, 4,562 files in all. **The Q1 prediction below is therefore independent of CP0's outcome.**

## Inputs (committed, `sha256sum -c` verified before use)

| arm | what | source | manifest |
| --- | --- | --- | --- |
| `mix` | M192's 48 MIX Lunatic whole games on one credit — the verified best whole game, T-20261128-650 | `evidence/m192_mix_stage_policy_20261223/{cp1,rest}/mix` | 6,213 files OK |
| `safe` | M178's 48 SAFE-215 Lunatic whole games on the same starts | `evidence/m178_safe_base_fresh_20261219/cp1/safe` | 21,525 files OK |
| `move` | M190's 48 MOVE-stack Lunatic whole games on the same starts | `evidence/m190_move_whole_game_20261223/{cp1,rest}/move` | 6,158 files OK |

Exactly the three arms M196 used, plus two files for the three mandated cross-checks:
`m192_mix_stage_policy_20261223/result.json` (per-stage lives and Bombs, as M196 read it) and
`m196_lives_diagnosis_20261224/diagnosis.json` (5 files OK — the brief states cross-check 1 against M196's own numbers).

Read per stage: `<seed>.bomb.json` (every hit with the stock before it, every confirmed Bomb with `alive` and `bombs_before`),
`.hold.json`, `.db.json`, `.m97obs.json`, the episode report `<seed>.json`, and each game's own per-stage `start` / `end` /
`account` snapshots. Stdlib only, `python3 -I`, no project import.

## Definitions

* **Fatal hit** = **lost life** = an unsaved, engine-charged hit (M196's definitions, recomputed here: saved = a Bomb requested
  while not alive and confirmed inside the native 12-frame window; free = the uncharged closing-tail hit of a cleared Stage 3).
* **Proactive alive Bomb** = a confirmed Bomb cast while the player **was** alive (`bombs[] with alive[0] and bombs_used_delta > 0`),
  at the stock `bombs_before`. A death-bomb is not proactive.
* **Same life, same stage** (the brief's primary window) = from the previous fatal hit in that stage, or the stage start, to this
  fatal hit. Saved and free hits do not end a life, so they do not close the window. A life may begin in an earlier stage, so this
  window **understates** that life's Bombs; `same_life_any_stage` is the same count with the window allowed to cross a boundary.
* **Bomb units** = `whole_game.py`'s pinned accounting: 1 Bomb = **500** fragments, 1 life = 5 life fragments, a death sets the
  stock to **3** Bombs; item worths VOLTAGE (type 6) 1 unit, BOMB_FRAGMENT (7) 100, BOMB (9) 500, LIFE_FRAGMENT (8) 1 life unit,
  LIFE (10) 5.

## Cross-checks — all three pass (`economy.json: cross_checks`, `cross_checks_passed` true)

1. **Per-stage fatal hits = M196's `fatal_transitions` − `saved` − `free_tail`**, on all three arms, computed three ways that agree:
   this script's own charged-hit count, the same quantity rebuilt from the episode reports' `fatal.fatal_transitions`, and M196's
   committed `diagnosis.json`. MIX 1/4/53/19/108/154 = **339**, SAFE 12/13/55/26/110/159 = **375**, MOVE 1/4/53/19/108/177 = **362**.
2. **Per-stage lives lost = M192's committed `result.json`** for `mix` and `safe`, and the MOVE arm = the same result's report-only
   copy of M190.
3. **Per-stage Bombs confirmed = that same result's `bombs_used`**: MIX **1,270**, SAFE **1,342**.

`integrity_problems` and `missing_inputs` are both **empty**.

---

## Q1 — the hold counterfactual: the upper bound is **232 of MIX's 339 lost lives (68.4 %)**

Fatal hits that had **at least one proactive alive Bomb earlier in the same life and the same stage** — the hits at which a
hold-everything rule could at most have had a Bomb in hand:

| arm | fatal hits | with ≥ 1 prior proactive Bomb | share | 0 | 1 | 2 | 3+ | same life, any stage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **mix** | 339 | **232** | **68.4 %** | 107 | 39 | 191 | 2 | 338 (99.7 %) |
| safe | 375 | 250 | 66.7 % | 125 | 35 | 207 | 8 | 371 (98.9 %) |
| move | 362 | 258 | 71.3 % | 104 | 44 | 213 | 1 | 362 (100 %) |

MIX by stage (fatal hits → with a prior proactive Bomb): S1 1 → 1, S2 4 → 0, S3 53 → 25 (47.2 %), S4 19 → 8 (42.1 %),
**S5 108 → 74 (68.5 %)**, **S6 154 → 124 (80.5 %)**. By boss split: **231 of the 232 are at a boss** (320 of the 339 fatal hits are
boss-seen; pre-boss 1 of 19). The prior Bomb is not adjacent to the hit — the gap from the nearest one to the hit runs
613 / 2,772 / 4,918 / 7,010 / 19,912 decisions (min / Q1 / median / Q3 / max).

**The sharpest fact: all 427 of those prior proactive Bombs were cast at stock ≥ 2, and none at stock 1.** The shipped HOLD1 layer
is already saturated — it cancels every stock-1 request, so there is no stock-1 proactive spend left for a tighter rule to take.
This is also why the distribution is almost binary at 2: a life starts with 3 Bombs, the stack spends two of them proactively, and
HOLD1 holds the third; the life is then lost once that third has gone as a death-bomb. 827 proactive Bombs were cast in all; the
427 above are the ones inside a window that ends in a fatal hit.

### Prediction for M195 (explicitly a **bound, not a bar**)

**If M195's `wgdb` arm (every alive Bomb cancelled) converted every one of those occasions, it would win at most 232 of MIX's 339
lives — i.e. lives lost ≥ 107, L ≥ 0.316.** That is the ceiling and nothing more. It is **not a bar**, and T-20261128-655's bars
(CP0: L ≤ 0.97 and 24 of 24 genuine and integrity clean) are frozen; M197 cannot and does not alter them, before or after CP0.
Three reasons the realised number can fall anywhere from strongly negative to this bound:

1. Cancelling every alive Bomb also gives up whatever hits those 827 proactive Bombs prevented. A Bomb clears the screen and makes
   the player invulnerable while it is active, and that is not a small part of the game: MIX spends **379,620 of its 4,990,851
   alive frames (7.6 %) with a Bomb active**, and 419,738 alive frames invulnerable (`bomb_active_alive_frames` /
   `invulnerable_alive_frames`, summed over the panel). The hits avoided in those frames are not in these records at all.
2. A Bomb in hand is only a life saved if the request is also **made and confirmed inside the 12-frame death-bomb window**. The
   stack's own death-bomb behaviour is how the 443 saves of M196 already happened, but the held Bomb has to be requested again.
3. M194 measured the nearest neighbour of this arm on M186's Stage-6 row and it clears **one fewer** than HOLD1 (61 v 62) while
   dying 25 % less (151 v 201 deaths) — the two metrics moved in opposite directions, which is exactly the trade this bound cannot
   price.

---

## Q2 — the supply headroom: the leak is the **death reset**, not the items left on screen

### The Bomb-unit identity closes to the unit on all three arms

For MIX (`economy.json: q2_supply.bomb_unit_identity`, `closes` true):

| in | units | out | units |
| --- | --- | --- | --- |
| start grant + death refills (3 Bombs × (48 + 339)) | 580,500 | Bombs cast (1,270 × 500) | 635,000 |
| Bomb units the Account attributes to collected items | **118,379** | held at the game end (41 Bombs + 376 fragments) | 20,876 |
| **in** | **698,879** | **out** | **655,876** |

The remainder, **43,003 units = 86.0 Bombs' worth = 126.9 fragments per death = 36.3 % of every item unit collected**, can only have
been destroyed by the death reset itself. The reset sets the stock to 3 Bombs; any fragment surviving a death would make the pinned
Account's own dead branch (`bomb = units_after − 500 × 3`) positive, i.e. an unexplained gain, and `unexplained` is **empty in all
864 stages of the panel**. The refill is exact here because M196 measured every one of the 339 deaths at stock 0. SAFE loses
**105.5** Bombs' worth this way (46.4 % of its item units) and MOVE **81.9** (34.8 %) — the arm that dies less wastes less.

### What collecting could add, and what is actually on the floor

* Items were worth **236.8 Bombs** of units over MIX's 48 games (≈ 4.9 per game), of which **150 Bombs materialised**
  (`confirmed + held at end − granted`, M196's residual, reproduced here) and 86.0 were wiped as above.
* **Stranded at the game end: 376 fragments across 48 games (0.75 Bombs' worth, 0 extra Bombs).** SAFE 527 (1 extra Bomb), MOVE 28.
  Nothing meaningful is left in the fragment pot at the end.
* The economy is dominated by **VOLTAGE** (1 unit each): **77,979** of MIX's 118,379 item units; BOMB_FRAGMENT items (100 units)
  contribute **329 items = 32,900 units**, and whole BOMB items only **15 in 288 stages** (7,500 units; all 15 in Stage 4).
* **Power is saturated, so there is no power headroom:** `stored_power` sits at 479–517 per game-stage against a maximum of 600
  observed anywhere in the panel; it rises from 100 to ≈ 513 inside Stage 1 and then moves by less than 4 % a stage.
* At a stage boundary the carry is exact for `deaths` and `bombs_used` in all 240 boundary rows, and the only falls are
  `stored_power` (101 rows, −95 to −200 — the score-like accounting the supervisor ruled a defective check in Cycle 163) and
  `bomb_fragments` (**26 rows, every one exactly −400 with the Bomb count +1**). That signature is **consistent with 500 units per
  Bomb and a 100-unit BOMB_FRAGMENT item**, not with a 400-unit Bomb: fragments go 400 → 0 as one item pays the last 100. M192's
  recount names its constant `FRAGMENTS_PER_BOMB = 400`; the constant's **name** understates the threshold while its arithmetic
  (a delta of −400 beside +1 Bomb) is exactly right, so none of M192's numbers is affected. Worth fixing the name if that file is
  ever touched.

### What the records do NOT carry (the honest part of the answer)

* **There is no per-item spawn / collect record for Bomb, power or point items.** Only **LIFE items (type 10)** have one, in
  `life5.items[] = [id, first_step, x, y, alive, last_step, collected]`. So **"how many items were missed" cannot be answered from
  these files**, for any currency but lives.
* `account.items_at_end` gives the item **types still on screen when a stage ended**, not what spawned or was missed during it. For
  MIX that is 47 / 37 / 21 / 38 / 25 / 1 BOMB_FRAGMENT items (type 7) across the 48 games of Stages 1–6 and 127 VOLTAGE items
  (type 6) at the end of Stage 3 — single-digit per game, and an end-of-stage snapshot cannot say whether they were missable.
  Types 1, 2, 4 and 5 also appear there; the pinned accounting does not name them, so this task does not label them.
* **Fragments at the moment of a death are not snapshotted** (only at stage boundaries), so what any one death destroyed is not
  observable — only the panel total and its per-death average, both derived from the closed identity above.
* `items_gone_at_a_gain` is an **attribution, not a clean count**: it adds every item that vanished on a frame where the player's
  life or Bomb units rose, so it misses an item collected at a full stock and can include one that merely expired on a gain frame.
  The unit identity closing to zero residual is the check on it.

**To answer the items-missed question, the per-item reading would have to be attached to the whole-game episodes.** The project
already has it: the pinned `my_test/pickup_meter.py` reading that **M154** used (appeared / collected / lost per stock item, with
the closest approach to the living player and whether the shield saw a hit within 30 frames). M154 ran it on single-stage replays,
not on whole games, and its **item gate failed** — lost stock ≥ 0.5 Bombs-or-lives per episode on only 1 of 4 rows (S3L 0.14,
S4L 0.23, S5N 1.06, S6E 0.33), with the S5N row carried by one full LIFE item. Running the same reading over the 48 whole games
costs their replays and nothing else, and is the only way to size a collection rule honestly. (M154's README was read by the
operator for this paragraph; the analysis script did not read it, and no number above depends on it.)

---

## Files

| file | what |
| --- | --- |
| `analyze/m197_bomb_economy.py` | the whole analysis, stdlib only, `python3 -I` (the ex-ante path guard lives in `read_json`) |
| `economy.json` | every aggregate above, per arm, with `inputs`, `cross_checks`, `integrity_problems`, `missing_inputs`, `limits` |
| `fatal_hits.json` | one row per fatal hit (1,076 rows): stage, band, boss, stock at the hit, the life window and its prior proactive Bombs with their stocks |
| `stage_flow.json` | one row per stage (864 rows): start / end carry snapshots, Bomb units, item attribution, items on screen at the end |
| `boundaries.json` | one row per stage boundary (720 rows): what fell, the fragment and power deltas, the exact-carry check |

Reproduce: `python3 -I analyze/m197_bomb_economy.py --repo research/rsi --out economy.json` (0.6 s, no network, no native library).
