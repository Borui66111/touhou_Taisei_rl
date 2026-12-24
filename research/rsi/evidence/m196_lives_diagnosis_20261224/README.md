# M196 — where the whole-game lives go, and whether a Bomb was in hand when they went

Lane A, **report-only diagnosis**. Brief `claude/taisei-rsi-worker-brief-20261224-c.md` § 1 (supervisor Cycle 165).
**No game was played, no replay was run, no model was loaded, nothing was trained, no bar was applied and there is no verdict.**
Decisions spent: **0**.

## Inputs (committed, `sha256sum -c` verified before use)

| arm | what | source | manifest |
| --- | --- | --- | --- |
| `mix` | M192's 48 MIX Lunatic whole games on one credit (MOVE's stack child on Stages 1–5, SAFE-215's on Stage 6) — the verified best whole game, T-20261128-650 | `evidence/m192_mix_stage_policy_20261223/{cp1,rest}/mix` | 6,213 files OK |
| `safe` | M178's 48 SAFE-215 Lunatic whole games on the same starts — the contrast arm | `evidence/m178_safe_base_fresh_20261219/cp1/safe` | 21,525 files OK |
| `move` | M190's 48 MOVE-stack Lunatic whole games on the same starts — added so Stage 6's bands can be compared child against child (the brief's question 1 is about where a *finer* intervention could sit) | `evidence/m190_move_whole_game_20261223/{cp1,rest}/move` | 6,158 files OK |

Read per stage: `<seed>.bomb.json` (hits and Bomb casts), `.hold.json` (every alive Bomb request with its source and stock, and what
HOLD1 cancelled), `.db.json` (the M150 death-bomb layer's window and requests), `.life5.json` (LIFE items and their collection),
`.m97obs.json` (the first frame a boss was active), the episode report `<seed>.json` (alive frames, the fatal-transition classifier,
the shield's own counters) and each game's own per-stage `start` / `end` / `account` snapshots.

## How it was computed

`analyze/m196_diagnosis.py`, **stdlib only, run with `python3 -I`** (no project import), so every number is recomputed from the raw
records independently of the drivers that wrote them. Definitions, all taken from the committed record writers and restated in the
script's docstring:

* **hit** = an alive → not-alive transition (`bomb.json: life_losses`), with the Bomb stock before it (`stock_before` = `bombs_before`).
* **saved hit** = a Bomb requested while *not* alive is confirmed inside the native 12-frame death-bomb window and leaves the player
  alive (m150's rule, reimplemented).
* **lost life** = a hit that is neither saved nor free, counted per stage against that stage's own `end.deaths − start.deaths`.
* **free hit** = an unsaved hit the engine never charged. In these 144 games every one of them is the **last unsaved hit of a cleared
  Stage 3, at fraction 0.9827–0.9851 of the stage** (5 in MIX, 9 in SAFE, 5 in MOVE): a closing-tail transition that costs no life.
  Dropping exactly those reconciles the hit count with the engine's own death count (344 → 339, 384 → 375, 367 → 362). A hit outside
  the tail that the engine did not charge would have been recorded as an integrity problem; none occurred.
* **band** = the quartile of the stage's own length (0 = first quarter … 3 = last).
* **Bomb source**: while alive, the hold layer's record names it (`rule` = M98's shield rule, `learned` = the learned head, `both`);
  while not alive, by elimination over the three layers the stack has (the M150 layer and the M98 rule each log their own requests;
  what is left can only be the learned head, because the pinned hold guard fails closed on a pending Bomb with no known source).

**Three independent cross-checks pass** (`diagnosis.json: cross_check_m192_by_stage`): per-stage lives lost and per-stage Bombs
confirmed equal M192's committed `result.json` for both of its arms (MIX 1/4/53/19/108/154 = 339 lives, 1,270 Bombs; SAFE
12/13/55/26/110/159 = 375 lives, 1,342 Bombs), and the MOVE arm equals the same result's report-only copy of M190
(1/4/53/19/108/177 = 362). `integrity_problems` and `missing_inputs` are both empty.

## 1. Where the lives go

Lives lost per (stage, band), MIX:

| stage | Q1 | Q2 | Q3 | Q4 | total |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 0 | 1 | 1 |
| 2 | 1 | 1 | 2 | 0 | 4 |
| 3 | 2 | 13 | 17 | 21 | 53 |
| 4 | 5 | 2 | 4 | 8 | 19 |
| 5 | 23 | **42** | 17 | 26 | 108 |
| 6 | 22 | **45** | **39** | **48** | 154 |

**The smallest set of (stage, band) cells holding ≥ 50 % of MIX's 339 lives is four cells: S6 Q4 (48), S6 Q2 (45), S5 Q2 (42) and
S6 Q3 (39) = 174 lives = 51.3 %.** For SAFE it takes five cells (S6 Q4 53, S6 Q2 46, S5 Q2 43, S6 Q3 39, S5 Q4 32 = 213 = 56.8 %).
**320 of MIX's 339 lives (94.4 %) are lost after the first frame a boss was active** (SAFE 348 of 375). Hits per 1,000 alive frames
are highest in Stage 5 (0.281) and Stage 6 (0.237), then Stage 3 (0.183); Stages 1, 2 and 4 are an order of magnitude safer.

**What the records cannot say, stated plainly.** There is no per-frame boss-phase log in the committed records — `m97obs` keeps only
the *first* frame any boss (midboss included) was active, its maximum phase index and its captured-spell frames. So midboss and boss
cannot be told apart, a hit cannot be attributed to a named phase or spell card, and the boss split above is only pre-boss /
boss-seen. Per-hit killer class is also unavailable: the fatal-transition classifier (laser-near / bullet-near) is committed **per
stage**, not per hit, so the laser shares in § 4 are over *all* hits of a stage, not over lost lives alone. Both would need a new
instrumented run (an observer in the M97 / M156 pattern, ≈ 48 whole games ≈ 5.0M decisions, or free as a ride-along on a future
panel) — left to the supervisor, not played here.

## 2. Was a Bomb in hand? — the headline, and it is categorical

**Every single one of MIX's 339 lost lives was lost at Bomb stock 0.** `stock_histogram` = `{0: 339}`. In SAFE it is 373 of 375 (two
hits at stock 3, one of which the death-bomb layer did fire on and the life was lost anyway); in MOVE 362 of 362. Consequently:

* share of lost lives that had ≥ 1 Bomb in stock **and no request at all**: **0.0 %** (the brief's headline number), for every window
  asked for (30 / 60 / 120 frames) and for every arm bar the two SAFE hits above;
* a Bomb was *active* at 0 of the 339 hits;
* the death-bomb layer's window was observed at all 339 (a death timer always ran), it was *allowed* to fire at 0 of them, and a
  pending Bomb was present at 0 — because the stock was empty.

The mechanism behind it: **443 of MIX's 787 hits (56.3 %) were already converted into Bombs** by a request made while not alive
(SAFE 455 of 839, MOVE 461 of 828). Whenever a Bomb is in stock at a hit it is spent to save the life, essentially without
exception; a life is lost only once the stock is empty. The dedicated M150 death-bomb layer is **not** what does this: of MIX's 443
death-bombs, **277 came from the learned Bomb head, 115 from M98's shield rule and only 51 from the M150 layer** (it fires only when
no other layer has a Bomb pending, which is rarely the case).

Lives in hand at the hit are reconstructed from each stage's start snapshot, the real losses before the hit and the *timed* LIFE-item
extends; score-threshold extends are counted per stage but **not timed** in the records, so the value is exact only where a stage had
none (21.8 % of MIX's hits, `lives_histogram_exact_only`) and a lower bound elsewhere. Over all hits the lower-bound distribution is
mostly 2–5 lives (MIX: 0:2, 1:5, 2:55, 3:82, 4:83, 5:63, 6:32, 7:14, 8:3) — lives are lost with a comfortable life stock and an empty
Bomb stock, not in a final-life scramble.

## 3. What is left over

At the end of the 48 MIX games: **137 lives** (mean 2.85, histogram 0:3, 1:5, 2:17, 3:7, 4:5, 5:9, 6:2), **41 Bombs** (25 games end
with none), 376 Bomb fragments in the counter — M192 measured each conversion as −400 fragments for +1 Bomb, so that is under one
Bomb's worth across all 48 games — and 0 life fragments. SAFE ends with 101 lives, 48 Bombs, 527 fragments, and its two
game-overs end at 0 lives, 0 and 1 Bombs. **Unspent Bombs are not a lever: 41 Bombs across 48 games is 0.12 Bombs per life lost.**
LIFE items are not one either — **99 of the 100 that spawned were collected** (M156's layer works; the only miss is one Stage 6 item).

## 4. What the Bombs are spent on

Bombs confirmed per 1,000 alive frames, MIX: S1 0.194, S2 0.043, S3 0.266, S4 0.134, S5 0.408, S6 0.352 (SAFE: 0.218, 0.078, 0.241,
0.172, 0.422, 0.345; MOVE's Stages 1–5 are MIX's by construction, S6 0.400). By source, MIX's 1,270 confirmed casts are **827 while
alive** (learned 539, rule 267, both 21) and **443 while not alive** (learned 277, rule 115, M150 layer 51).

The Bomb economy, which is what makes § 2 decisive:

* **1,161 of the 1,311 Bombs the MIX arm had (88.6 %) came from the start of the game (3) and the refill to 3 after every death**;
  only 150 came from items and fragments. The stack's Bomb supply is mostly *paid for by dying*.
* Per life lost: **2.44 Bombs cast proactively while alive, 1.31 spent as death-bombs**, 2.32 hits taken.
* **73,698 of MIX's 75,679 alive Bomb requests (97.4 %) were made at stock 1 and cancelled by HOLD1** (442 at stock 2, 1,539 at
  stock 3). The stack therefore spends almost the whole game at exactly one Bomb in reserve: it burns the refill down to 1 within a
  short span after each death, then holds that last Bomb until the next hit consumes it.
* The shield acted and the player was hit within 60 frames anyway in **9,850 of Stage 6's 186,815 overrides (5.3 %)** and 4,158 of
  Stage 5's 86,421 (4.8 %), against 1.3 % in Stage 4.
* Laser-involved fatal transitions (laser-near, with or without a bullet-near proxy) are **60.5 % in Stage 5 (141 of 233) and 55.3 %
  in Stage 6 (183 of 331)**, against 3.6 % in Stage 4 — but, as § 1 says, that classification is per stage, not per lost life.

## 5. One lever this closes outright

Stage 6 lives lost per band, SAFE-215's child (as used by MIX) against MOVE's child on the same 48 starts: **Q1 22 v 24, Q2 45 v 50,
Q3 39 v 48, Q4 48 v 55**. SAFE wins **every** quartile, and MOVE additionally loses 2 games there. Stages 1–5 are identical in the
two arms by construction. So a *within-stage* switch between these two children inside Stage 6 has no boundary to exploit on this
panel — there is no band where MOVE is the better child. (M194 already closed Bomb-hold thresholds; § 2 now says why no hold policy
can help at all: at every lost life the stock was already empty.)

## Files

| file | what |
| --- | --- |
| `analyze/m196_diagnosis.py` | the stdlib analysis (`python3 -I analyze/m196_diagnosis.py --repo research/rsi --out diagnosis.json`) |
| `diagnosis.json` | every aggregate quoted above, per arm, plus the three cross-checks, the free-tail hits and the empty problem lists |
| `losses.json` | one row per lost life (1,076 rows): game, stage, row, step, band, fraction, boss-seen, Bomb stock, lives bound, the request windows, the death-bomb window |
| `stages.json` | one row per stage played (864 rows): hits, saved, free, lives lost, Bomb sources, alive frames, requests, cancellations, fatal and shield counters, LIFE items, start / end snapshots |
| `SHA256SUMS` | manifest of this folder |

Ledger: one `measurement` event, **"M196 diagnosis"**, `intervention` M196, no verdict and no bars.
