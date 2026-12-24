# M195 — hold every Bomb for the hit: DBONLY over the whole Lunatic game on one credit (lane B, LONG, evaluation only)

Brief `claude/taisei-rsi-worker-brief-20261224-b.md`, lane B 3 (supervisor Cycle 164). Driver `research/rsi/m195_wg_dbonly.py` — thin over **two pinned files,
neither edited**: `m192_mix_stage_policy.py` (`ecd73534…`, the verified composition) and `m194_hold_threshold.py` (`48d1b3e9…`, the threshold guard). Tests
`research/rsi/test_m195_wg_dbonly.py` (36 pure tests). Independent recount `recount/raw_recount.py` (stdlib only, `python3 -I`).

**H195.** In the verified best whole-game composition (MIX, M192: MOVE's stack child on Stages 1–5, SAFE-215's on Stage 6), cancelling **every** alive Bomb
request — M194's threshold guard at threshold `None`, M152's DBONLY rule, M150's death-bomb layer still firing while not alive — loses **fewer lives** over the
whole Lunatic game on one credit than the shipped HOLD1 rule, without losing a clear.

**Why this.** The mechanism is measured, not argued: on M186's S6H row with everything else equal, M194's `dbonly` died **151** times against HOLD1's **201**
over 72 games (−25 %; 0.0705 v 0.0952 lives lost per 1,000 alive) while clearing 61 v 62 (T-20261128-651 / -652) — it was screened out on a *clears* bar. The
project's headline capability is now lives lost over the whole game on one credit (M192, T-20261128-650), where clears are already 48 of 48 and **339 lives**
are what is left to win, and over a whole game the Bomb economy compounds in a way one stage cannot show.

| arm | threshold | cancels a pending request while alive at | note |
|---|---|---|---|
| `idwg` (step-0 identity only, never counted) | 1 | Bomb stock 1 | exactly M152's HOLD1 — what M192's committed games played |
| `mix` = **WGDB** (counted) | `None` | any Bomb stock | M152's DBONLY rule: no proactive Bomb ever, every Bomb kept for the death-bomb |

**Comparator.** M192's **own 48 committed MIX games** (T-20261128-650, `evidence/m192_mix_stage_policy_20261223`): the same 48 starts, the same children, the
same models, HOLD1. Paired, manifest-checked, its result reproduced (339 lives lost, 48 clears), **never replayed**.

**Reachability — the brief's one stopping condition, and the answer.** The composition installs a stack **per stage and per child**, but every stage of both
children reaches the same single pinned call: MOVE through `m190.play_stage → g61.full.install`, SAFE through M176's `play_stage → g61.full.install`, both
`→ m167.install → m166.install → full_stack.install → m152.install_hold`. This driver therefore installs M194's `install_hold_wrapper` on that one call in its
own `play_stage`, once per stage, so the guard reaches **both** children on all six stages. M161's whole game plays its six stages in **one process**
(`wg.run_child` is not a fork) and restores every repo module between them (`wg.RepoState`), so one wrapper per stage is exactly one guard per stage. The
switch dict is M192's with `hold1=False` (the pinned layer installed as M152's REF: it logs, it cancels nothing), put on M161's module at every rebind, and the
wrapper fails closed if the pinned layer is ever installed as HOLD1. **No pinned file is edited.**

**Seeds.** The shared Lunatic whole-game evaluation panel **173192–173287** (M178 / M190 / M192's starts; evaluation only, re-used on purpose, same caps,
Stage 6 at 40,000) + pipelines **187762–187767** (lane B's own range, strict scan first). 173xxx is listed as lane A's block, but this is a shared *evaluation*
panel that M178, M190 and M192 all played, and lane A plays 173096–173191 (Hard, M192b) this cycle, so there is no collision (supervisor, Cycle 164 item 5). No
dev seed, no sealed seed.

## Which checks GATE and which only REPORT (the standing rule of Cycle 163)

`GATING` / `CP0_GATING` / `REPORTING` are explicit lists in the driver, printed in `checks/checks.json`, `cp0.json` and `result.json`, and
`recount/raw_recount.py` **asserts exactly the gating set** while naming what it defers to the driver (per-episode genuineness, M161's balance, the replay and
the game's own `--verify-replay`).

* **CP0 GATE** (24 of the 48 games = the first 8 starts of each lineage = the first 24 of M192's own queue): L(24) ≤ **0.97** AND genuine one-credit clears
  **24 of 24** AND integrity clean. CP0 **chooses nothing** (there is one arm) and its 24 games are **re-used** in CP1's 48, not replayed.
* **FINAL GATE** (the other 24 games; the verdict is over all 48): L ≤ **0.93** AND the paired-game bootstrap 95 % upper bound of L **< 1.00** (M176's pinned
  bootstrap, `random.Random(176)`, 10,000 resamples, ratio of sums) AND **D ≥ 0** genuine one-credit clears (MIX = 48 of 48, so WGDB must clear all 48) AND
  every clear genuine AND **no lineage loses more than 1 clear** AND the lowest-seed WGDB clear replays digest-equal and passes `--verify-replay` AND the
  **hand-over GATE** in every counted game AND the **guard GATE** in every counted stage.
* **GUARD GATE** (per counted stage): `check_hold2` passes, the record's threshold is `None`, **every** alive request was cancelled, **no** request while not
  alive was cancelled (M150's death-bomb layer sets `pending` itself while not alive — M194's disclosed behaviour, kept), and the pinned hold record is REF with
  nothing cancelled.
* **HAND-OVER GATE** (per game, at the Stage 5 → 6 change; M192b's integrity version, not the strict rule the supervisor ruled a defective check in Cycle 163):
  deaths and Bombs used carry exactly; lives, Bombs and life fragments never fall; every `bomb_fragments` fall is exactly −400 with the Bomb count +1; no M161
  balance failure at the change.
* **SUPPORTED** iff every final gate condition holds. **FALSIFIED** iff L ≥ 1.00 OR D ≤ −2. Else **INDETERMINATE** — in particular **D = −1 with a large lives
  gain is INDETERMINATE and goes to the supervisor for a ruling**, not decided here.
* **REPORT, never gating:** L ≤ 0.88 (the mechanism's prediction if Stage 6 alone improves by 25 %); per-lineage L and clears; without 48700; the strict
  hand-over rule and `stored_power` falls; the mechanism table (hits and lives per 1,000 alive by stage from M161's own `game_map`, Bombs by source,
  death-bombs per hit, the guard's cancellations by stock and by stage, Bombs held at each stage change and at the end), with M192's lives-by-stage row beside
  this arm's.

## Step 0 (limit 600,000, raised from 450,000 — see the second deviation below)

(a) **reachability + identity in one game** — the guard at threshold 1 (= HOLD1) replays M192's committed MIX game **48500 / 173192** (105,078 decisions,
cleared, the lowest-seed clear M192 itself replayed) on every field, stage record, side record and replay-file event and on its decision count, with the hold
layer compared by M194's derived equivalence `identity_hold_equal` (byte equality of that one record is **expected false** and reported as such: the pinned
layer is REF here and logs only the survivors); (b) one **WGDB pipeline whole game 48600 / 187762** (`--check`, independent swept recomputation) — chain,
account and M161 balance clean, no unexplained invulnerability, the per-stage child / committed sha / side records right on all six stages, the hand-over GATE
clean, the open-loop replay digest-equal and the game's own `--verify-replay` passing; (c) the guard's record **per stage and per child** on that game; (d) the
strict seed scan of 187762–187767; (e) the model gates; (f) report only: the comparator's manifest and reproduced result.

**Written down before the preregistration and before any counted game.** Attempt 0 of step 0 crashed in **0.2 s** with a Python `NameError` in this driver's
CLI dispatch (`THRESHOLD` left over from a rename), **before the simulator was initialised**: rc 1, no game file, no stage record, no library load, **zero
decisions played**. Its budget file and both logs are committed unchanged under `checks/crashed-attempt0/` as the evidence for that, and it is charged **zero**.
Every attempt that reaches the simulator keeps being charged its own worst case (T-20261128-538, as M192's and M194's attempt 1 were); the pinned `run_checked`
charges worst case for any non-zero rc, which is why attempt 0's own budget file reads 2 × 150,090 and is kept beside the logs rather than carried into step 0's
budget. One line of the driver changed between attempt 0 and attempt 1 (the rename itself); no rule, bar, seed, threshold or budget changed, and nothing had
been preregistered or played.

**Second written deviation, also before the preregistration and before any counted game.** **Attempt 1 of the identity game** played Stages 1–5 with MOVE's
child (76,189 decisions over five stage records) and was **refused at the Stage 6 switch** with `model / arm mismatch (M75 index-107 committed models only)` —
exactly M192's own attempt-1 failure (T-20261128-645). The pinned episode gate compares the model's **path** *and* its **committed sha**, both for the stage
being played, and M192's `committed_model_sha` answers `committed_sha_of(p, who)` for any arm that is not MIX, so for the new identity arm `idwg` it returned
MOVE's sha on Stage 6 while `model_path` returned SAFE-215's path. **Fix, one function:** this driver's `committed_model_sha` answers for the stage being played
for **both** of its arms (M192's `_STAGE`, its `AnySha` in the parent's loaders, its `check_mix_stages` still the strict per-stage gate); two new tests cover it,
including that the rebound name is the one the pinned gate reads. The failed attempt is **charged its own worst case 150,090** (T-20261128-538) and its five
stage records are kept unchanged under `checks/identity-failed-attempt1/`; attempt 2 ran in its own budget file (`--budget-tag`, because the pipeline game was
still playing in the first process; `step0` sums every `checks/budget_local*.json` and refuses a key charged twice). For that charge the step-0 limit goes
**450,000 → 600,000**, exactly as M192's went 400,000 → 600,000 for the same failure. No pinned file was edited, no rule, bar, seed, threshold or panel changed,
nothing was preregistered, and no counted game was played or read.

## Budget

Step 0 ≤ 600,000 + CP0 ≤ 2,700,000 charged + CP1 ≤ 2,700,000 charged + one replay ≤ 150,090; **soft 7,000,000, hard 8,000,000**. Every shard plays **one** whole
game with a stop equal to that game's **own worst case** (150,090) and `label_procs` 1 — M194's sizing lesson, now the default: with stop = n × own worst a game
can never be refused by the fan-out budget's worst-case reserve, so there is no rest wave. 600,000 + 48 × 150,090 + 150,090 = **7,954,410 ≤ 8,000,000** (at the expected step-0 spend ≈ 465,000: 7,819,410). A phase
whose charged total would pass its cap is **INCOMPLETE** rather than cut (M192's games ran 99,028–110,735 decisions, so 24 games charge ≈ 2.52M).

## Layout

| path | what |
|---|---|
| `checks/checks.json` | step 0: pins, driver shas, libraries, seed scan, model gates, the switch, reachability, identity, the pipeline game, the guard's records, the comparator |
| `checks/identity/`, `checks/pipeline/` | the two step-0 games and their records; `checks/replay.json` the pipeline game's open-loop replay |
| `checks/crashed-attempt0/` | attempt 0's budget file and its two logs, unchanged (zero decisions; see above) |
| `checks/identity-failed-attempt1/` | the identity game's attempt 1, unchanged: five stage records and its log, refused at the Stage 6 switch (charged 150,090) |
| `cp0/`, `cp1/` | the counted games, as collected from the runners (`rest0/`, `rest1/` only if a game ever has to be replayed after an infra failure) |
| `cp0.json`, `result.json` | the CP0 gate and the final verdict, with the gating / reporting split and the mechanism |
| `recount/raw_recount.py` | the independent recount of the gating set (stdlib only) |
| `budget_*.json` | charged decisions per phase |

## Result

Pending: step 0 → preregistration → CP0 → CP1.
