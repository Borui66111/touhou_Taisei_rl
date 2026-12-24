# M198 — the Bomb-supply floor: how much Bomb currency spawns and is NOT collected

Lane A, brief `claude/taisei-rsi-worker-brief-20261224-e.md` § A1 (supervisor Cycle 167). LONG, run 1 of ≤ 3. Evaluation only, **no training and no new game**:
every decision of this task is an **open-loop replay** of one of M192's own committed MIX games (ledger T-20261128-650, the project's verified best whole game)
with a **read-only** item observer attached.

**H198.** Enough Bomb currency (bomb items and Bomb fragments) spawns uncollected in M192's whole Lunatic games that a pickup layer has a target worth building:
≥ 1 full-Bomb equivalent per game.

**Why now.** M196 (T-20261128-654) measured that a Bomb in stock at a hit becomes a save essentially 1:1 — 443 of 787 hits were converted, and **0 of 339 lost
lives had any stock**. M197 (T-20261128-656) bounded the *spend* lever: a hold-everything rule could at most have had a Bomb in hand at 232 of 339 lives, and every
one of those 427 proactive Bombs was cast at stock ≥ 2. Supply is the one side of the Bomb economy with no committed measurement at all.

## Design

| | |
|---|---|
| Arm | one: M192's committed MIX games, replayed open-loop with the observer attached |
| Observer | the **pinned** `pickup_meter.make_meter_env` (M70's read-only subclass factory, M156's `track_life_items` pattern) over `native_rl.env.TaiseiEnv`, fed by the **pinned** pure `pickup_meter.diff`; this file adds only a per-type accumulator |
| Read-only gate | digest equality of the replay to the committed game at every stage start and end, the decision count, and M161's balance — **gating**, not assumed |
| Panel (CP1) | 12 games = the lowest four starts of each lineage: 48500/48600/48700 × 173192, 173198, 173204, 173210 |
| Step-0 game | 48500 / 173192 (105,078 decisions), M192's lowest-seed committed clear — the one M192 itself replayed |
| Budget | step 0 ≤ 250,000 + CP1 ≤ 1,810,000; soft 2,000,000, hard 2,400,000; every shard replays ONE game with its own worst case (150,090) as its stop, `label_procs` 1 |
| Seeds | replays of M192's committed Lunatic starts 173192–173287 (evaluation only, re-used on purpose) + pipelines 190712–190717 (scanned strictly, claimed, unused — a replay plays no new seed) |

**Stopping condition (the brief's first question): ANSWERED — item types 7 and 9 are observable with NO pinned file edited.** `pickup_meter.items_of` reads
`item_type`, `position`, `attracted`, `collect_frame`, `pickup_value` and `spawn_id` straight out of the FFI snapshot the env already keeps in `self.prev`, and
`pickup_meter.make_meter_env` subclasses the env class, feeding every `(pre, post)` snapshot pair to a meter *after* `super().step(action)` returns. Because
`m161_one_credit.cmd_replay` imports `TaiseiEnv` from `native_rl.env` at call time, rebinding that module attribute to the subclass is enough: the pinned replay
loop runs unchanged. No hook, no layer, no edit.

## Measurement

A vanished item is **collected** iff it was attracted or its last-seen distance to the player was ≤ the grab radius of 10 px (pickup_meter's pinned rule,
M70); otherwise it is **lost**. An item still on screen at a stage's last frame is **stranded**. Per type and per stage the identity
`initial + spawned = collected + lost + stranded` is checked exactly.

* **Primary (gating): missed = lost** Bomb currency of types 7 and 9, in full-Bomb equivalents, as the brief words the hypothesis.
* **Report only:** stranded currency and lost + stranded; type 6; the per-stage and per-quartile split; the last-seen distance of every missed item; the
  collected counts against the pinned Account.

### Three documentation findings, all before the preregistration and before any counted decision

1. **The brief's labels for the two types are swapped.** In the game's own enum (src/item.h:21–30, quoted in `pickup_meter.py`), **7 = ITEM_BOMB_FRAGMENT** and
   **9 = ITEM_BOMB**. The *pair* the brief fixes is exactly the Bomb currency it means, so the measured set is unchanged.
2. **500 fragment units = 1 Bomb, not 400.** `whole_game.py` (the pinned source constants) has `LIFE, BOMB, START_BOMBS = 5, 500, 3` and
   `ITEMS = {..., 'bomb_fragment': (7, 100), 'bomb': (9, 500)}`: a bomb item = 1 Bomb = 500 units, a fragment item = 100 units = 1/5 Bomb. The −400/+1 signature
   M192's `handover_defect.py` established is the same constant seen through a conversion (400 held fragments + a 100-unit item = 500 = one Bomb). Gating numbers
   use 500; the brief's 400-unit convention is reported beside every one of them.
3. **A third item source the brief does not name: type 6 = ITEM_BOMB_VOLTAGE, 1 unit each.** Over M192's 48 committed games the pinned Accounts attribute
   **77,979** voltage items (≈ 1,625 per game ≈ 3.25 Bombs per game) against 329 fragment items and 15 bomb items. Type 6 is therefore observed and reported —
   **never gating**: the verdict is read on types 7 and 9 exactly as the brief fixes it.

## Preregistered reading (T-20261128-657)

With the read-only gate clean on all 12 games: mean missed **≥ 1.0** full-Bomb equivalents per game → **SUPPORTED** (the pickup direction is worth a layer);
**< 0.5** → **FALSIFIED** (the Bomb-supply lever is closed for good); **0.5 ≤ mean < 1.0** → **INDETERMINATE**, the supervisor's ruling. If any game is not
digest-equal, the observer is not read-only → **INDETERMINATE** whatever the counts say.

**GATING:** `read_only_digest_equal`, `decisions_equal`, `balance_clean`, `reconciliation`, `games_complete`, `mean_missed_equivalents`.
**REPORTING:** stranded, lost + stranded, type 6, by stage, by quartile, missed distances, the 400-unit convention, collected counts, per game.
The independent stdlib recount (`recount/raw_recount.py`, run with `python3 -I`, no project import) asserts exactly that gating set.

## Files

```
checks/checks.json                 step 0: every condition, the spend, the pins and the driver sha
checks/budget_local*.json          step-0 budgets (every attempt charged; a key charged twice is refused)
checks/replay-attempt1/            attempt 1's outputs, unchanged (see "Attempts" below)
checks/supply/48500_173192.json    the pinned replay record of the step-0 game (digest equality, balance)
checks/supply/*.supply.json        the observer record: per stage, per type, with the per-event detail of types 7/9
cp1/supply/<lineage>_<first>.*     the 12 counted replays and their observer records
result.json                        the verdict, the rule, per game and the report-only tables
recount/raw_recount.py             the independent stdlib recount (asserts the driver's gating set)
```

## Attempts

**Attempt 1** of the step-0 replay ran to completion (rc 0, 105,078 decisions = the committed count, all six stages digest-equal) on a driver that differed from
the committed one **in one line**: the observer looked the env module up with `import native_rl.env as nenv` instead of `importlib.import_module`, which cannot
change a played frame (it only lets a stand-in module be injected in the pure tests). The game was nevertheless **replayed from scratch** on the final driver
rather than reused, attempt 1 is **charged in full** (its budget file is `checks/budget_local.json`) and its outputs are kept unchanged under
`checks/replay-attempt1/`. Step 0 therefore charges 2 × 105,078 = 210,156 ≤ 250,000.

## Reproduce

```bash
TAISEI_CI_SDL_ONLY=1 bash research/rsi/build_native_with_shared_sdl3.sh
bash my_test/sim_rebuild/build_rebuilt_sim.sh <dir>
bash my_test/sim_rebuild/build_whole_game_sim.sh <dir2> <dir>          # the replays use the WHOLE-GAME library
cd research/rsi
ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPAT ONEDNN_MAX_CPU_ISA=SSE41 LANG=C.UTF-8 \
  python3 m198_bomb_supply.py local  --library <dir2 lib> --resource-path <dir2 share> --budget-tag attempt2
python3 m198_bomb_supply.py step0    --library <dir2 lib> --resource-path <dir2 share>
python3 m198_bomb_supply.py stops                       # the 12 shards and their games
python3 m198_bomb_supply.py collect  --library <dir2 lib> --resource-path <dir2 share>
python3 m198_bomb_supply.py recompute
python3 -I evidence/m198_bomb_supply_20261224/recount/raw_recount.py cp1
```

## Result

Pending: CP1 is launched only after lane A's M192b rest wave has landed and freed its runner slots (brief § A3, rule 4: ≤ 12 one-game shards per wave, never
launched while the other lane's wave is queued).
