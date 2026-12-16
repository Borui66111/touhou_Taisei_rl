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

