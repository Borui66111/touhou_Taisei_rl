# M203 — is M199's cell selection a 12-game artefact? (lane A, report-only, eval only)

Preregistration **T-20261128-669** (`experiment_plan`), brief
`claude/taisei-rsi-worker-brief-20261225-c.md` § "LANE A — A2", supervisor Cycle 174.

**The question.** M199's three target cells (**T-20261128-666**: `s6:midboss:a4`, `s6:midboss:a11`,
`s5:boss:a3`) were derived by the frozen rule of T-20261128-664 from the **twelve** games of M200's
fitting set, on M195's own committed WGDB arm. If that selection is an artefact of those twelve
games, M199's CP2 verdict is a test of the wrong cells.

**The instrument, and it is the cheapest the project owns.** M200's **committed read-only boss
observer**, unchanged and with no new observer code — the pinned `pickup_meter.make_meter_env` over
`native_rl.env.TaiseiEnv`, a path already proven twice (M200's own CP1 under T-20261128-663 and
M199's CP1 under T-20261128-665) — attached to the **open-loop replay** of M195's own committed WGDB
games (T-20261128-662, verified and counted by audit 43). The panel is M195's **36 held-out**
committed games, the same starts M199's CP2 plays, **disjoint** from the 12 the cells were fitted on;
together the two sets are M195's own 48-game panel and nothing is new. **No new game, no new seed, no
new evaluation block, no model, no training, no counted play, no DATASET_CARD (there is no dataset),
no pinned file edited.** Digest-equality of each replay to its committed game at every stage start
and end is a **GATE**.

**The frozen reading** (the brief's, fixed before any game, not this task's to move): the three cells
hold **≥ 25 %** of the Stage 5 + Stage 6 **boss-side** fatal hits of those 36 games → **SUPPORTED**;
**< 10 %** → **FALSIFIED**; 10–25 % → the supervisor's ruling; **any game not digest-equal →
INDETERMINATE whatever the counts say**. The share is an exact `Fraction`. In sample, on M199's
committed `cp1.json`, the three cells hold **22 of 41 = 53.66 %** — the figure under test, not a bar.

## Step 0 — PASS on all twelve conditions, 105,974 decisions, one clean attempt

One local replay of M195's lowest-seed committed clear **48500 / 173192** — a **fitting** game, so no
panel game is charged twice. Digest-equal at every stage start and end; the replay at the committed
decision count with every per-stage death and step count equal; `unexplained` empty and M161's balance
clean; boss-active frames > 0 in every stage; all 5 fatal and 12 saved hits attributed to exactly one
cell, 0 unattributed; the timeline partitioning `[0, decisions]` once per stage; **the observed first
boss-active logical frame equal to the committed `m97obs.boss_first_active_frame` in all six stages
(2700 / 2701 / 2700 / 3200 / 2900 / 3800)**; the NO-USE seed conditions of Ruling 2; the panel the
held-out 36 and disjoint from the fitting 12; all 36 panel games verifying against M195's own
SHA256SUMS; the T-666 cells agreeing with the committed `cp1.json` selection (fail closed); and the
budget inside its limits.

**One zero-charged crash before it** (`checks/crashed-attempt0/`): attempt 0 died in **1.0 s** inside
`whole_game.GameNative` with `undefined symbol: taisei_sim_next_stage` — the local replay was handed
the **normal** rebuilt library instead of the **whole-game** one, which is M198's pinned lesson from
the other side. No episode was initialised and no frame was played, so it is charged **zero**, exactly
as M195's attempt 0, M198's CP1 run 1 and M199's own attempt 0 were. Its budget file and log are kept
unchanged. The driver now **fails fast** (`assert_whole_game_library`) before reserving a single
decision, and the step-0 CLI takes `--game-library` / `--game-resource-path` so the requirement is
visible in the command itself.

**One disclosed budget deviation, +90 decisions (0.06 %).** The brief's step-0 allowance is a rounded
0.15M; `m199.replay_one` reserves `GAME_WORST` = **150,090** before it runs, by standing rule 2 (the
stop stays the game's own worst case so a replay can never be refused mid-flight), so 150,000 refuses
the reserve outright. `CHECKS_LIMIT` is therefore exactly 150,090 and **the actual charge is 105,974**.
T-669's reading, panel, bars, phase cap and the 4,600,000 hard stop are untouched.

## Budget

The CP charge is known **exactly ex ante**, because an open-loop replay's decision count is fixed by
the committed game: **3,837,728** over the 36 games (101,141–110,451 each), inside the **4,000,000**
phase cap, and equality with those committed counts is itself a gating comparison. A phase whose
charged total would pass its cap is **INCOMPLETE rather than cut**. Soft 4,000,000 / hard 4,600,000.

## Layout

- `checks/` — step 0: `checks.json` (the twelve conditions), `budget_local.json`, the replay outputs,
  and `crashed-attempt0/` kept unchanged.
- `cp/phase/` — the 36 observed replays, one per committed game (filled by the runner waves).
- `result.json` — the measurement, the cells table with exposure beside every count, and the verdict.
- `recount/` — the independent stdlib recount (`python3 -I`, imports no project module).

## Result — **SUPPORTED**, and not close (ledger **T-20261128-671**)

**The three T-20261128-666 cells hold 61 of the 143 Stage 5 + Stage 6 boss-side fatal hits of the 36
held-out games: 61/143 = 42.66 %, against the 25 % bar.** All twelve gating conditions true: 36 of 36
replays digest-equal at every stage start and end; every replay at exactly its committed decision count
(**3,837,728** over the 36, the figure T-669 fixed ex ante, and equality with the committed counts is
itself a gating comparison); every per-stage death and step count equal; M161's balance clean and every
committed stage Account's `unexplained` empty; **all 212 fatal hits attributed to exactly one cell** (0
unattributed, no problems); the per-stage boss timeline partitioning `[0, decisions]` once; the observed
first boss-active logical frame equal to the committed `m97obs.boss_first_active_frame` in every stage of
every game; 36 of 36 games complete and all 36 one-credit clears; the panel exactly M195's held-out
starts; and the T-666 cells agreeing with the committed `cp1.json`.

| cell | attack | spell_id | fatal | saved | frames / 36 games | fatal per 10k | in the target set |
|---|---|---|---|---|---|---|---|
| `s6:midboss:a4` | spellcard | 7 | **29** | 43 | 48,729 | **5.95** | yes |
| `s6:midboss:a11` | spellcard | 19 | **18** | 42 | 54,116 | **3.33** | yes |
| `s6:midboss:a9` | spellcard | 15 | 16 | 38 | 57,961 | 2.76 | no |
| `s5:boss:a3` | spellcard | 7 | **14** | 35 | 50,445 | 2.78 | yes |
| `s6:midboss:a10` | normal | — | 14 | 25 | 60,799 | 2.30 | no |
| `s6:midboss:a16` | survival spell | 23 | 14 | 25 | 157,716 | 0.89 | no |
| `s5:midboss:a0` | survival spell | 19 | 11 | 26 | 37,476 | 2.94 | no |

Over the 36 games: **212 fatal hits, 528 saved, 7 free closing-tail**; boss-side fatal by stage
**0 / 1 / 20 / 2 / 39 / 104**, non-boss fatal by stage **0 / 0 / 2 / 4 / 33 / 7**.

**Report only, and the sharpest thing here.** Applied to *these* 36 games, M199's own frozen selection
rule would pick `s6:midboss:a4` (5.95), `s6:midboss:a11` (3.33) and **`s5:midboss:a0`** (2.94), with
`s5:boss:a3` **fourth on rate** at 2.78 though second on raw count at 14. So **the top two cells are
confirmed out of sample on both measures**, and the third slot flips to the very cell M199's CP1 found
**dead** on the fitting twelve (`s5:midboss:a0`: 0 fatal hits there, 11 here). The ranking below the top
two is unstable in both directions — which is exactly what M200's own session warned about an ordering
taken from 12 games. **This task re-aims nothing**: M199's arm is frozen by T-666 and its driver reads
that event, not this one.

**Read the share for what it is.** It is a share of **boss-side** late hits, by the preregistered
definition. On *all* late deaths it is 61 of 183 = **33.3 %**, because Stage 5 is still half a non-boss
problem (33 of its 72 fatal hits are outside any boss phase; Stage 6: 7 of 111). And it is **lower out of
sample than in it** (42.66 % against the fitting twelve's 22/41 = 53.66 %), which is the expected
direction for a fitted selection and is reported, not explained away.

**Verification.** `recompute` → `result_reproduced true`. The independent stdlib recount — which imports
no project module and reads the three cells out of the committed ledger itself — reproduces the share,
both totals, every cell's fatal count and frame exposure, the whole gate, the out-of-sample ranking and
the verdict (`driver_agrees.all` true, `problems` empty).

**Decisions: 3,943,702** — step 0 105,974 local + CP 3,837,728 on the runners — of soft 4,000,000 / hard
4,600,000, with the CP phase at 3,837,728 of its 4,000,000 cap. 36 shards, rc 0 on every one, nothing
cut, no failed episode.
