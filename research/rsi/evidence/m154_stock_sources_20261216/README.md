# M154 — Where could more Bomb / life stock come from: items and Power Surge (lane B, diagnosis)

Brief `claude/taisei-rsi-worker-brief-20261216-f.md`, lane B 3 (supervisor Cycle 110). No hypothesis test on agents, no capability claim; it
decides whether the next task is a Surge rule or a pickup task. Driver `research/rsi/m154_stock_sources.py`, tests
`test_m154_stock_sources.py` (5).

**Episodes.** Open-loop replays (final digest == the committed one, else dropped and listed) of the committed M150 CP2 **DB** episodes of S3L,
S4L, S5N, S6E: the five lowest CP2 seeds × 3 lineages = 60 (S3L 180216–180220, S4L 175200–175204, S5N 185100–185104, S6E 185200–185204).

## Gates (brief; fixed before any of the 60 episodes was replayed)

- **Item gate:** lost stock (fragments counted as fractions) ≥ **0.5** Bombs-or-lives per episode on at least **2 of the 4** rows.
- **Surge gate:** the best **single fixed timing** rescues ≥ **25 %** of **all** empty-stock life losses. Rescued = alive 30 frames after the
  original hit frame. Timings: surge active at the press → discharge 10 / 5 / 1 frames before the hit, or at the first decision after it
  (D10, D5, D1, A1); no surge and ≥ 200 stored power → start one 60 / 30 frames before and discharge 5 before (S60, S30). The recorded movement
  is kept (after its end: stay). The timings use knowledge of the hit, so the rates are upper estimates for a real rule.
- Budget ≤ 1.5M decisions, local.

## Source facts (pinned Taisei source, `my_test/sim_rebuild/UPSTREAM_PUBLIC.lock`)

| Question | Answer | Where |
|---|---|---|
| Fragments per Bomb / life | a Bomb needs 500 fragment points, a BOMB_FRAGMENT item gives 100 → **5 items = 1 Bomb**; **5** LIFE_FRAGMENT items = 1 life | `player.h:43-44`, `item.c:355-363` |
| Voltage | a VOLTAGE item also gives 1 Bomb-fragment point (1/500 Bomb) | `player.c` `player_add_voltage` |
| Score lives | an extra life at 5M points, then 10M, 20M, … | `player.c:1702-1705` |
| Where stock items come from | a BOMB_FRAGMENT per boss spell that was **not** failed (no hit, no Bomb); single drops: Stage 3 timeline (fragment), Stage 4 timeline (one BOMB, one LIFE), a Stage 5 spell (LIFE), Stage 6 timeline (LIFE) | `boss.c:1080-1084`, `stages/*` |
| Manual surge | needs a living player, no active Bomb, no active surge and ≥ **200** stored power; costs 200 | `player.c` `player_powersurge` |
| Automatic surge | the game presses Special itself when the stored power reaches 600 | `player.c` `AUTO_SURGE` |
| Second Special press | cancels the active surge = **discharges it at once** | `player.c:1137-1145`, `player_cancel_powersurge` |
| Discharge | clears bullets **and** lasers within the range for 10 frames and turns them into VOLTAGE items; also damages enemies there | `powersurge_discharge_clearhazards` |
| Range | 1.2 · √(0.2 b + 1024 ln(1 + b)) · smoothstep(b / 10,000) px; b = total charge + 0.4 · damage done during the surge | `player_powersurge_calc_bonus` |
| Hit during a surge | `player_death` cancels it, so it discharges **at the hit**; it does not save the life | `player_death` |

**Checked natively** (mode `probe`, pipeline seeds 187980–187983, a scripted player started with 199 or 500 power and 8 lives through the
simulator's own episode options; `probes/`): no press below 200 started a surge (highest refused: 199), every accepted one had ≥ 200 and cost
200 (195–199 net when power was picked up in the same frame); the second press ended the surge in 24 of 24 cases, player alive.

## Result (2026-12-16): **both gates FAIL** — item gate 1 of 4 rows (needs 2), surge gate 13.4 % (needs 25 %)

60 of 60 replays digest-equal, none dropped; 142 empty-stock life losses. Twelve forks (two rescued, one failed per row) re-played from reset in
a normal multi-threaded process end in exactly the fork's state (12/12, `fidelity.json`). A separate raw recount agrees.

### (a) Items: lost stock per episode (Bombs or lives; 15 episodes per row)

| Row | BOMB_FRAGMENT appeared / collected / lost | LIFE appeared / collected / lost | VOLTAGE appeared / lost | Lost stock per episode | ≥ 0.5 |
|---|---|---|---|---|---|
| S3L | 36 / 18 / 9 | – | 509 / 139 | 0.14 | no |
| S4L | 29 / 11 / 14 | 1 / 1 / 0 | 1,562 / 340 | 0.23 | no |
| **S5N** | 19 / 5 / 14 | **15 / 2 / 13** | 199 / 17 | **1.06** | **yes** |
| S6E | 46 / 26 / 19 | 2 / 1 / 1 | 1,239 / 74 | 0.33 | no |

The rest was still on screen when the episode ended. No BOMB and no LIFE_FRAGMENT item appeared.

- **One item carries the S5N row: a full extra LIFE that appears in every Stage 5 episode at the same frame (3,936) and the same place
  (x 160, y 170) and falls for about 370 frames. 13 of 15 were lost**, at a closest distance of 71–212 px. Three of the 13 passed within 100 px
  while the shield saw no hit within 30 frames. A life is worth more than its count: it also refills the stock to 3 Bombs.
- Boss fragments are small: five non-failed spells make one Bomb, and a Bomb or a hit fails the spell. Over all rows 60 were collected, 56 lost.
- Of all lost stock items 40 % passed within 100 px at a safe moment (without VOLTAGE: 27 of 70, 39 %).
- Lives also come from score: 11 life gains in 60 episodes, 4 of them from a LIFE item, so 7 from the 5M-point threshold (S4L 6, S6E 1).

### (b, c) Power Surge: rescue test (Special pressed in a fork, recorded movement kept)

| Timing | Applicable | Rescued | Share of all 142 losses |
|---|---|---|---|
| D10 (surge active, 10 frames before) | 20 | 12 | 8.5 % |
| D5 | 20 | 12 | 8.5 % |
| D1 | 20 | **14** | 9.9 % |
| A1 (first decision after the hit) | 0 | 0 | – |
| **S60** (start 60 before, discharge 5 before) | 124 | 19 | **13.4 %** (best single timing) |
| S30 | 122 | 13 | 9.2 % |

Per row the best share is S3L 6 %, S4L 16 %, S5N 19 %, S6E 12 %. Any timing at all rescues 32 of 142 (22.5 %), so even a rule that always picked the
right one would miss the gate.

- **Why starting one late does not work:** the discharge range grows with the charge. After 25–55 frames a surge is almost uncharged: the closest
  bullet that survives the discharge is a median 18–20 px away, and the median number of bullets cleared is 1. In 80 of the 105 failed S60 forks the
  hit comes at the very same frame.
- **An already running surge is a real defence when it exists:** pressing 1 frame before the hit saves 14 of 20 (median clear radius 95 px). But only
  14 % of the empty-stock losses (20 of 142) happen during a surge, and each is discharged by the hit itself, so A1 never applies.
- **Power is plentiful and unused:** at 122 of the 142 losses the player holds ≥ 200 power and no surge runs (median power 500 of 600).

**Post hoc ideas (not tested, for the supervisor):** (1) a scripted pickup of the Stage 5 life, the cheapest extra stock found here; whether it exists at
other difficulties was not checked. (2) Keep a surge running and charged instead of starting one in the emergency: spending power at 200 rather than
waiting for the automatic surge at 600 would roughly triple the time with a discharge available, and D1 works in 70 % of those cases.

**Limits.** Hindsight timings, so upper estimates. "Rescued" means alive 30 frames later, not a clear. The recorded movement was chosen for another
future. 60 episodes share 5 seeds per row; one agent. The LIFE count rests on 15 episodes of one row, but the item is deterministic.

**Decisions:** replays + forks 1,120,930 + fidelity 138,204 + probes 24,865 (committed) + ≈ 42,000 (trial probes before the plan) ≈ **1.33M** of 1.5M. Ledger:
plan T-20261128-500; the fidelity mode was added after the 60 replays (a check, no new measurement).
