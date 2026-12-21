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
