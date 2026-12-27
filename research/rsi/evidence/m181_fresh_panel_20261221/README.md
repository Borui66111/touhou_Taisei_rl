# M181 — which policy alone is best where there is room? (lane B, evaluation only)

Brief `claude/taisei-rsi-worker-brief-20261221-b.md`, lane B item 2 (supervisor Cycle 142).

**H181.** LATE-251 clears more, alone, than SAFE-215 on fresh seeds in rows that are neither solved nor hopeless.

**Disclosed.** This follows an INDETERMINATE result (M179 CP1, T-20261128-605: D +11 of 144, bar +14; its S4H row was at the ceiling and S6E at the floor). M179's
games are not pooled. It is the only retest: if the primary is not SUPPORTED, LATE-251 is retired.

## Design

* **Driver** `m181_fresh_panel.py`: a thin wrapper over the pinned `m174_cp2_eval.py` (effcfe76…); child = M169's evaluation child, as in M179's CP1 (policy argmax,
  wall mask, own Bomb head, no shield, no rule).
* **Rows** (16 fresh seeds × 3 lineages each, 240 pairs): S3L 182776–182791, S4L 182792–182807 (cap 20,000); S5E 182808–182823, S5N 182824–182839, S5H 182840–182855 (30,000).
* **Arms, all played here:** SAFE-215 (REF), LATE-251 (primary: 36 more phases with caps 20k / 30k / 40k on Stages 4 / 5 / 6), SAFE-251 (M174: the same 36 phases more, old caps).
  A unit = the three arms on one (row, lineage, seed); units never split over shards, the arm order rotates (first place 81 / 81 / 78).
* **Report row:** SAFE-251 on S6E 182664–182679 (40,000) against M179's committed SAFE-215 and LATE-251 games.
* Value = cap if cleared else alive frames; D = arm − SAFE-215 genuine clears; R = mean over the five rows of the mean-value ratio.

## Criteria (fixed before any counted game)

* **Primary, LATE-251 v SAFE-215: SUPPORTED** iff D ≥ +18 of 240 AND R ≥ 1.04 AND no lineage below SAFE-215 − 3 clears AND D > 0 over 48600 + 48700 (48500 carries
  held-key labels) AND every clear genuine AND the lowest-seed LATE clear of each row with a clear replays equal. **FALSIFIED** iff D ≤ +2 or R < 1.00. Else INDETERMINATE.
* **Secondary, SAFE-251 v SAFE-215** (second look at the same REF): the same with D ≥ +22 and without the held-key condition.
* "Every clear genuine" is asked of the two arms of the comparison.
* **Report:** LATE-251 v SAFE-251 (caps at equal phases); hits per 1,000 decisions before / from frame 10,000 by killer; hits with a Bomb allowed and saved; Bombs in stock at each
  hit; lives lost per 1,000 alive.
* **Base for M182:** LATE-251 if the primary is SUPPORTED, else SAFE-251 if the secondary is, else SAFE-215.
* **Budget:** soft 14M, hard 17M. 18 shards, stop = min(own worst case, equal share of what 17M leaves after step 0 and 260,150 for ten replays). A game cut by a stop is played
  later, unchanged (`m181-rest`), inside the hard stop; otherwise the task is INCOMPLETE.

## Step 0 (local, Intel Xeon @ 2.10GHz) — PASS, 47,832 decisions of 150,000 (`games/checks/checks.json`)

* Nine model files equal to their state, runner manifest and the sha written in the driver.
* M169's committed episode S3H 175374 of SAFE-215: equal on every field and every decision row.
* One SAFE-251 game (S5N 187600, not counted): 16,395 decisions, 5 hits, no clear; the 18 swept inputs recomputed independently on every call, 0 mismatches; replay equal.
* Seed scan: 182776–182855 and 187600–187609 are free (no file, no ledger event).
* The local simulator passes `validate_rebuilt_sim.py`; torch 2.9.1, pinned math environment.
* The raw recount `recount/raw_recount.py` (no project imports) is committed before any counted game.

## Result (2026-12-21) — **primary SUPPORTED** (review_required, not counted before an audit); secondary FALSIFIED

768 games on 18 shards (runs 50793579258, …610833, …641949, …670995, …703343, …736301): every runner rc 0, no game cut, every clear genuine (146 / 113 / 85 on the panel), no
missing game. Ten lowest-seed clears (five LATE-251, five SAFE-251) replay equal. `recompute` and the separate `recount/raw_recount.py` give the same numbers.

| | clears of 240 | D v SAFE-215 | R | lineages 48500 / 48600 / 48700 | paired (only arm / only REF) | verdict |
|---|---|---|---|---|---|---|
| **LATE-251 (primary)** | **146 v 113** | **+33** (bar +18) | **1.1078** (bar 1.04) | +10 / +9 / +14 | 62 / 29 | **SUPPORTED** |
| SAFE-251 (secondary) | 85 v 113 | −28 (bar +22) | 0.9391 | −4 / −7 / −17 | 33 / 61 | FALSIFIED |

* Held-key condition: D over 48600 + 48700 = +23 of 160 (R 1.1117). Met.
* **Base for M182: LATE-251.**

| row (of 48) | SAFE-215 | LATE-251 | SAFE-251 | value ratio LATE / SAFE-215 |
|---|---|---|---|---|
| S3L | 19 | 31 | 12 | 1.129 |
| S4L | 32 | 31 | 20 | 0.995 |
| S5E | 37 | 40 | 36 | 1.031 |
| S5N | 22 | 35 | 16 | 1.202 |
| S5H | 3 | 9 | 1 | 1.182 |

The claim is the pooled one. **S4L does not gain,** S5E hardly; S3L (18 v 6) and S5N (18 v 5) carry most of it.

### Report (no claim)

* **Caps at equal phases, LATE-251 v SAFE-251: D +61 of 240, R 1.1813,** paired 84 v 23, every lineage (+14 / +16 / +31) and every row. 36 more phases at the old caps made the
  policy worse; the same phases with longer caps made it better. (Rollout seeds differ between the two chains, one chain per lineage and arm.)
* **LATE-251 is not hit less than SAFE-215:** 0.2810 v 0.2767 hits per 1,000 alive (ratio 1.016, seeds resampled 0.958–1.075). It loses fewer lives: 0.156 v 0.174 per 1,000.
  With a Bomb allowed it saves 453 of 460 hits (SAFE-215 359 of 379), and it is hit with an empty stock in 55 % of its hits (SAFE-215 61 %). So the gain goes with Bombs, not with
  dodging. SAFE-251 is hit more often: 0.3231.
* Hits per 1,000 decisions before / from frame 10,000, panel: SAFE-215 0.201 / 0.422, LATE-251 0.207 / 0.413, SAFE-251 0.233 / 0.504. Lasers from 10,000 on: 237 / 253 / 242 hits.
* **S6E 182664–182679, alone: 0 clears for all three.** Before frame 10,000: SAFE-215 17 hits, LATE-251 90, SAFE-251 90 (lasers 10 / 60 / 67); after it 0.334 / 0.244 / 0.366 per
  1,000. So the early forgetting M179 saw comes with the 36 extra phases, not with the longer caps; the caps help only after 10,000.

**Decisions:** 11,907,553 (step 0 47,832 + games 11,699,190 + replays 160,531); soft 14M, hard 17M. Longest job 0.75 h.
