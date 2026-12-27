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

### CP0 (24 of the 48 pairs, the first 8 starts of each lineage): **PASS** — every gating condition met

| gating condition (T-20261128-655, unchanged) | bar | measured | |
|---|---|---|---|
| L(24) = lives lost WGDB / M192's MIX on the same 24 starts | ≤ 0.97 | **135 / 174 = 45/58 = 0.7759** | PASS |
| genuine one-credit clears | 24 of 24 | **24 of 24** (comparator also 24, D 0; per lineage 8/8/8 both) | PASS |
| integrity clean on all 24 games | no violation | chain / account failures **none**, M161 balance clean, every cleared stage genuine, per-stage child `move ×5 + safe` on all 24 and equal to M192's own per-stage models, hand-over GATE **0 violations**, guard records clean | PASS |
| CP0 chooses nothing | one arm | one arm; these 24 games are **re-used in CP1, not replayed** | PASS |

**The guard did exactly what the arm says**, on all 144 counted stages: **55,462 alive Bomb requests, all 55,462 cancelled, 0 Bombs cast while alive**, nothing cancelled while not alive, and the pinned hold layer `ref` with nothing cancelled in its own record. Cancellations by stage 2,721 / 2,672 / 4,123 / 4,001 / 24,509 / 17,436 and by stock 1: 29,446, 2: 2,712, 3: 20,860, 4: 1,673, 5: 566, 6: 205 — with nothing spent while alive the stock climbs past 3, which the shipped stack never does.

**Lives lost by stage, WGDB v M192's MIX on these 24 starts** (`cp0.json: by_stage`, where `mix` is this task's WGDB arm and `comparator` is M192's committed MIX — the driver keeps M192's own key names): **0 v 1, 1 v 2, 15 v 29, 3 v 14, 45 v 52, 71 v 76** → **135 v 174**, the comparator column being the 24-start half of M192's committed 339. **The 39 lives are not won where the lives are:** Stage 3 gives 14 and Stage 4 gives 11 of them (−48 % and −79 % of their own counts) while Stages 5 and 6, which hold 116 of the comparator's 174 lives, give only 7 and 5 (−13 % and −7 %). Bombs cast fall from **647 to 349** — all 349 of them death-bombs, since no Bomb is ever cast while alive.

**Against M197's ex ante ceiling (report only; T-20261128-656 was committed and CI-green before the first CP0 output existed).** M197 counted, from M192's own committed games, the fatal hits at which a Bomb had been cast proactively earlier in the same life and stage — a hold-everything rule could at most have had one in hand there. Restricted to exactly these 24 games that ceiling is **119 of the comparator's 174 lives (68.4 %)**; the realised gain is **39**, a third of it. Per stage, ceiling → realised: S1 1 → 1, S2 **0 → 1**, S3 14 → 14, S4 **7 → 11**, S5 35 → 7, S6 62 → 5. **Two of those exceed the stage ceiling, and that is not a contradiction:** the bound is a whole-arm aggregate, not a per-hit or per-stage conservation law. Cancelling every alive Bomb changes the trajectory from the first divergence, so these are *different games*, not the comparator's games with Bombs withheld; lives can move to stages the bound assigned nothing to, and M197's own primary window closes at the stage start even when the life began earlier. What the comparison does say is the thing worth carrying: **the win is concentrated where the ceiling is smallest.** Stages 3 and 4 hold 24 % of the ceiling and deliver 64 % of the gain, while Stages 5 and 6 hold 82 % of the ceiling, 116 of the comparator's 174 lives, and deliver 12 lives between them. In the two stages that decide the metric, a Bomb in reserve is *not* what was missing.

**Report only, not a gating condition:** the strict hand-over rule (the one Cycle 163 ruled a defective check) flags **12 of 24** games, every one of them `stored_power` and nothing else — the same engine stage-change accounting as M192's and the switch-free comparator's own games. `replay.ok` is **false in `cp0.json` by design**: the driver skips the replay at CP0 (`collect` runs it only when `--phase != cp0`), and no CP0 gating condition mentions it; the lowest-seed clear is replayed and `--verify-replay`-checked at the final phase.

**Independent stdlib recount (`recount/cp0_raw_recount.json`, `python3 -I`, no project import) asserts exactly the gating set and agrees on every number:** L 135/174, clears 24/24, D 0, per-lineage 8/8/8, the guard totals above, hand-over 24 clean, and every stage's model sha equal to M192's own committed game — `driver.agrees` true on clears, lives and the gate. It also reports the paired bootstrap already at CP0 (95 % [0.6927, 0.8634], a CP1 bar, report-only here) and defers genuineness, M161's balance and the replay to the driver, as the preregistration says.

**Decisions:** CP0 charged **2,543,428** of its 2,700,000 cap (24 games, 101,014–110,451, mean 105,976; nothing cut, no failed episode, rc 0 on all 24 shards, `validate_rebuilt_sim` pass on every runner). M195 total so far **3,014,468** (step 0 471,040 + CP0) of soft 7,000,000 / hard 8,000,000.

### CP1 and the final verdict — all 48 pairs: **SUPPORTED**, every gating condition met

| gating condition (T-20261128-655, unchanged and not re-derived) | bar | measured | |
|---|---|---|---|
| L = lives lost WGDB / M192's MIX over all 48 paired starts | ≤ 0.93 | **281 / 339 = 0.828909** | PASS |
| paired bootstrap 95 % upper bound of L (10,000 resamples, `random.Random(176)`, ratio of sums) | < 1.00 | **[0.76471, 0.89394]**, upper **0.8939** | PASS |
| D = genuine one-credit clears, WGDB − comparator | ≥ 0 | **48 of 48 v 48 of 48 → D = 0** | PASS |
| every clear genuine | all | **96 of 96 games** (both arms), every cleared stage genuine | PASS |
| no lineage loses more than 1 clear | ≥ −1 each | per lineage **16/16/16 v 16/16/16**, D 0 / 0 / 0 | PASS |
| the lowest-seed WGDB clear replays digest-equal and passes `--verify-replay` | exact | **48500 / 173192**: open-loop replay equal at every stage, 105,974 decisions, M161 balance clean; the game's own `--verify-replay` returns 0 with **no desync over all six stages** (the control run *without* instant dialogue desyncs at frame 7500, as it must) | PASS |
| hand-over GATE in every counted game | 0 violations | **48 of 48 clean**, `violations` empty | PASS |
| guard records in every counted game | no violation | **112,312 alive Bomb requests, all 112,312 cancelled, 0 Bombs cast while alive**, nothing cancelled while not alive, pinned layer `ref` with nothing cancelled | PASS |
| integrity | no failure | `chain_or_account_failures` **empty**, M161 balance clean, per-stage child `move ×5 + safe` on all 48 and **equal to M192's own committed per-stage models**, sha by sha | PASS |

**The result event is T-20261128-661** (`measurement`, "M195 result", `metrics.verdict` SUPPORTED, parent T-20261128-658). FALSIFIED was excluded throughout (L 0.829 < 1.00, D 0 > −2); the arm also meets the stricter report bar 0.88.

**Lives lost by stage, WGDB v M192's MIX over all 48 starts** (`result.json: by_stage`; `mix` is this task's WGDB arm, `comparator` is M192's committed MIX — the driver keeps M192's own key names): **0 v 1, 1 v 4, 30 v 53, 8 v 19, 95 v 108, 147 v 154** → **281 v 339**, i.e. **58 lives won**. Bombs cast fall from **1,270 to 415** (per stage 24 / 13 / 73 / 33 / 139 / 133 against 117 / 29 / 192 / 103 / 338 / 491) and **every one of the 415 is a death-bomb**, since no Bomb is ever cast while alive. Per-lineage L is **0.805 / 0.798 / 0.892**; without the 48700 lineage L is 0.802 over 32 pairs.

**Where the 58 lives come from, and where they do not.** Stage 3 gives 23 and Stage 4 gives 11 — **34 of the 58 (59 %)**, −43 % and −58 % of their own counts — while **Stages 5 and 6, which hold 262 of the comparator's 339 lives, give only 13 and 7** (−12 % and −5 %) and still account for **242 of this arm's own 281 lost lives (86 %)**. Against M197's ex ante whole-panel ceiling of **232 of 339 (68.4 %)** the realised 58 is **a quarter of the bound**, and the CP0 reading holds at full size: the win is concentrated where the ceiling is smallest. **In the two stages that decide the metric, a Bomb in reserve is not what was missing** — which is exactly the gap M200 is being built to aim at.

**The mechanism, report only (`result.json: report_only.mechanism`), and it is not what the name suggests.** Holding every Bomb does not make the arm safer frame by frame — it takes **more** hits, 994 against 787 (0.1951 against 0.1577 per 1,000 alive frames; laser hits 417 against 319) — but it converts far more of them: **death-bombs per hit 0.7103 against 0.5629**, **706 hits saved by a death-bomb against 443**, **proactive Bombs 0 against 827**. Lives lost per 1,000 alive frames therefore falls, 0.0565 against 0.0689. The arm trades bullet-clearing for insurance, and on this panel the insurance is worth more than the clearing.

**Report only, not a gating condition:** the strict hand-over rule (the one Cycle 163 ruled a defective check) flags **23 of 48** games, every one of them `stored_power` and nothing else — the same engine stage-change accounting as M192's own games; `graze`, `point_item_value` and `score` never fall. Guard cancellations by stage **5,368 / 5,759 / 8,000 / 8,224 / 50,238 / 34,723** and by stock **1: 60,574, 2: 4,780, 3: 43,352, 4: 2,613, 5: 753, 6: 240** — with nothing spent while alive the stock climbs past 3, which the shipped stack never does, so **3,606 requests were cancelled while the stack already held 4, 5 or 6 Bombs**.

**Independent stdlib recount (`recount/final_raw_recount.json`, `python3 -I`, no project import) asserts exactly the driver's gating set and agrees on every number:** lives **281 v 339**, clears **48 v 48**, D 0, per-lineage 16/16/16 both, L 0.828909, the guard totals above, hand-over **48 clean**, and every stage's model sha equal to M192's own committed game — `driver.agrees`, `agrees_on_clears`, `agrees_on_lives` and `agrees_on_the_gate` all true, `gate_pass` true. Its own paired bootstrap, drawn independently, gives 95 % **[0.76571, 0.89521]** — the same decision at the third decimal. It defers per-episode genuineness, M161's balance and the replay to the driver, as the preregistration says. It also re-derives the comparator from M192's committed games and reproduces M192's own committed totals (339 lives, 48 clears).

**One defect was found and fixed in this task's own driver before the verdict was computed, and it changes no bar, panel, arm, seed or committed number.** `compute()` pairs the WGDB games against the comparator with `zip()` in `queue()` order and raises `RuntimeError('unpaired games')` on the first mismatch. With no subset named, `m192_reference()` built its want list as the plain seed-major × parent product, but **M192's own queue rotates the lineage order every four seed groups**, so the same 48 starts come out in a different order **from index 12 on**. CP0 passed only because it names its own 24-start subset explicitly. The fix adds `reference_order()` (` == queue()`) and uses it as that default; pairing is by `(lineage, first seed)` identity either way, and the comparator's own manifest and result-reproduction checks are untouched. Committed with a regression test that fails if the plain order is restored (39/39 pure tests).

**Decisions:** **5,691,742** of soft 7,000,000 / hard 8,000,000 — step 0 471,040 + CP0 2,543,428 + CP1 **2,571,300** + the final replay 105,974. Both phases fit their own caps (`phase_fits`: CP0 2,543,428 and CP1 2,571,300, each ≤ 2,700,000); CP1's 24 games charged 103,682–111,217 (mean 107,138), nothing cut, no failed episode, rc 0 on all 24 shards, `validate_rebuilt_sim` pass on every runner. Decisions played by the arms themselves: WGDB 5,114,728 against M192's committed 5,015,718.
