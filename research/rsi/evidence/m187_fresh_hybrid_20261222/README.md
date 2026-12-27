# M187 — HYB-M on fresh seeds: is the two-network policy the new best policy alone? (lane A)

Brief `claude/taisei-rsi-worker-brief-20261222-c.md`, lane A 1 (supervisor Cycle 149). Driver `research/rsi/m187_fresh_hybrid.py` (thin wrapper over M185's
`m185_move_bomb_swap.py` dd385c2b…, never edited; through it M182's pinned CP1 driver and the pinned M174 / M169 evaluation child).

**H187.** HYB-M (movement from MOVE, Bomb / skill decision from LATE-251, both networks on every decision on their own inputs, exactly M185's child) clears more
than MOVE alone on fresh seeds.

## Design (preregistered)

- **Arms** (policy alone, deterministic, interleaved; all played here by M185's hybrid child, unchanged; per lineage 48500 / 48600 / 48700 the networks of M182):
  - **HYB-M** = (movement MOVE, Bomb / skill LATE-251) — primary arm;
  - **MOVE** = (MOVE, MOVE) — comparison arm (M185's step 0 showed this child = M182's MOVE child on every committed record);
  - **LATE** = (LATE-251, LATE-251) — report arm; replicates M182 on fresh seeds.
- **Rows / caps** (= M182 CP1): S4L 190620–190635 (20,000), S5N 190636–190651 (30,000), S5H 190652–190667 (30,000), S6E 190668–190683 (40,000);
  16 seeds × 3 lineages → 192 games per arm, 576 in all. The three arms of one (row, lineage, seed) form one unit, never split; arm order rotates.
  Pipelines 190684–190693 (one used: S4L 48600 / 190684).
- **Primary (HYB-M v MOVE).** D = genuine clears HYB-M − MOVE of 192; R = mean over the four rows of the ratio of mean values (value = cap if cleared else alive frames).
  - **SUPPORTED** iff D ≥ **+18** AND R ≥ **1.04** AND no lineage with HYB-M < MOVE − 3 clears AND every clear genuine AND the lowest-seed HYB-M clear of each
    row with an HYB-M clear replays digest-equal.
  - **FALSIFIED** iff D ≤ +2 or R < 1.00. Else **INDETERMINATE**.
- **Report:** MOVE v LATE-251 and HYB-M v LATE-251 (D, R, by row and lineage); S6E clears per arm (HYB-M report bar 10 of 48); hits, lives lost, Bombs before a
  hit, death-bombs, hits with no Bomb left, per 1,000 alive, by killer, arm, row and lineage (M185's `tally`); paired counts.
- **Budget:** soft 10.5M, hard 11.5M decisions in all (step 0 + shards + replays). Expected ≈ 10.3M (sum of the committed game lengths of M182's MOVE / LATE-251 and
  M185's HYB-M games on M182's CP1 seeds). 24 shards (job `m187-cp1-20261222`, folders `cp2-s0` … `cp2-s23`), each holding 2 units of each row (equal worst case
  720,360); every stop = the equal share of what the hard stop leaves after step 0 and the replay reserve (120,060). A cut game is played later, unchanged
  (`m187-rest`), inside the hard stop; else INCOMPLETE.

## Step 0

PASS (61,340 decisions; local Intel, pinned math env): identities = M185's HYB-M S4L 48700 / 182685, M182's MOVE and LATE-251 S5H 48600 / 182712, each equal on
every committed record; HYB-M pipeline S4L 48600 / 190684 cleared, swept 15,137 / 15,137, replay digest-equal; seeds 190620-190693 free (`checks/checks.json`).

## Result: H187 SUPPORTED (T-20261128-636)

Games: 24 shards `m187-cp1-20261222` (rc 0 or a stop; 26 S6E games refused by the equal-share stops) + rest job `m187-rest-20261222` (run 51107015342,
Intel Xeon 6975P-C, the 26 games, 637,457 decisions, no cut). 576 games, 10,290,206 decisions. `collect` (local Intel Xeon @ 2.30 GHz, pinned math env,
torch 2.9.1, library ca5eb781...) -> `result.json`; `recompute` equal; `recount/raw_recount.py` -> `raw_recount.txt`, equal.

| clears of 48 | HYB-M | MOVE | LATE-251 |
|---|---|---|---|
| S4L | 47 | 36 | 33 |
| S5N | 46 | 34 | 24 |
| S5H | 21 | 8 | 7 |
| S6E | 15 | 4 | 0 |
| all (of 192) | 129 | 82 | 64 |
| by lineage 48500 / 48600 / 48700 (of 64) | 41 / 47 / 41 | 25 / 23 / 34 | |

- **PRIMARY HYB-M v MOVE: SUPPORTED** — D +47 (bar +18), R 1.1933 (bar 1.04), lineages +16 / +24 / +7 (guard: none below MOVE - 3), 0 non-genuine clears,
  lowest-seed HYB-M clear of all four rows replays digest-equal. Seed-paired 55 v 8.
- Report: MOVE v LATE-251 D +18, R 1.0572 (lineages +6 / 0 / +12); HYB-M v LATE-251 D +65, R 1.2587. S6E HYB-M 15 of 48 (report bar 10: met).
- Per 1,000 alive (HYB-M / MOVE / LATE-251): hits 0.193 / 0.177 / 0.272; Bombs before a hit 0.276 / 0.460 / 0.312; hits + such Bombs 0.469 / 0.636 / 0.584;
  death-bombs 0.079 / 0.028 / 0.118; lives lost 0.115 / 0.149 / 0.154.
- Decisions: step 0 61,340 + games 10,290,206 + replays 79,767 = 10,431,313 (soft 10.5M, hard 11.5M).

## Files

- `checks/` — step 0 (`checks.json`, `budget.json`, pipeline game and its replay).
- `recount/raw_recount.py` — a separate stdlib-only recount from the raw records (committed before any counted game).
- After the games: `cp2/` (and `rest/`), `replays/`, `replays.json`, `result.json`.

## Limits

- MOVE's 18 extra inputs read simulator values that are not on screen (QA-20): "alone" = no shield, no rule; not screen only.
- HYB-M runs two whole networks per decision; it is not one network. M188 (lane B) tests a single network on this panel against these committed games.
- Three lineages share the 16 seeds of a row.
