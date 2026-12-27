# M185 — moves or Bombs? A 2 × 2 swap of MOVE and LATE-251 (lane B; diagnosis)

Brief `claude/taisei-rsi-worker-brief-20261222-b.md`, lane B item 3 (supervisor Cycle 146). Driver `research/rsi/m185_move_bomb_swap.py`, tests
`research/rsi/test_m185_move_bomb_swap.py`, separate raw recount `recount/raw_recount.py` (stdlib only; committed before the first counted game).

**H185.** MOVE's clear gain over its base LATE-251 in M182 CP1 (85 v 61 of 192, policy alone) comes mainly from its moves, not from its earlier Bombs.
This is a diagnosis: whatever it reads, it does not count as a gain.

## Design

| cell | movement decision | Bomb / skill decision | source |
|---|---|---|---|
| MOVE | MOVE | MOVE | M182's committed CP1 games (not replayed) |
| LATE | LATE-251 | LATE-251 | M182's committed CP1 games (not replayed) |
| HYB-M | MOVE | LATE-251 | played here |
| HYB-L | LATE-251 | MOVE | played here |

- Policy alone, deterministic, M182 CP1's child (argmax, native wall mask, skill head under the native skill mask, held-key handling, swept inputs, no shield, no rule),
  M182 CP1's rows, caps and seeds: S4L 182680–182695 (20,000), S5N 182696–182711, S5H 182712–182727 (30,000), S6E 182728–182743 (40,000); 16 seeds × 3 lineages
  per row, 192 games per arm. The seeds are M182's on purpose: the corners are M182's committed games on the same seeds.
- Both networks run on every decision, each on its own inputs (no head transplant: the shared layers differ). Every M185 child installs M182's MOVE input
  patches (M175's 18 appended moving-laser hit times + `add_in`); LATE-251 is read through the same loader as in M182 (a 612 checkpoint gets `add_in = 0`, so it
  reads the first 612 inputs only). The policy object is the movement network; its forward returns the movement logits and value of the movement network and
  the skill logits of the Bomb network. Each game writes `<seed>.m185.json` with both roles and both network shas (checked on load).
- 16 shards (`cp2-s0` … `cp2-s15`, job `m185-swap-20261222`), 12 (row, lineage, seed) pairs each, both hybrid arms of a pair in the same shard.

## Step 0 (≤ 150,000 decisions, local Intel)

The hybrid child with both roles given to the same network reproduces a committed M182 CP1 game of that network on every committed record (tti rows, report,
skill / stage / difficulty / fatal / m97obs / win files, every field of the episode record except its task and candidate names):
MOVE S6E 48700 / 182729 (made on an Intel runner, shard cp2-s4) and LATE-251 S5H 48600 / 182712 (Intel, cp2-s6); both games have death-bombs.
One HYB-M pipeline game (S5H 48600 / 187720, not counted) with the independent recomputation of the swept inputs and a digest-equal open-loop replay.
Seed scan of the pipeline block 187720–187729.

## Reading (preregistered; clears = genuine clears of 192)

D_M = HYB-M − LATE, D_B = HYB-L − LATE (LATE = 61, MOVE = 85 from M182's committed games).
rate = (hits + Bombs cast before any hit) per 1,000 alive frames over the arm's 192 games; hits = killer records; Bombs before any hit = confirmed Bombs minus
Bombs that saved a hit (death-bombs) — the definition of M182's `bomb_split.py` (LATE-251: 0.5917).

- **MOVES (H185 SUPPORTED)** iff D_M ≥ +12 AND rate(HYB-M) ≤ 0.90 × rate(LATE-251) AND every clear of both hybrid arms genuine AND the lowest-seed HYB-M clear of
  each row with an HYB-M clear replays digest-equal.
- **BOMBS (H185 FALSIFIED)** iff D_M ≤ +5 AND D_B ≥ +12.
- Otherwise **MIXED** (INDETERMINATE).
- Report: D_M, D_B, interaction = MOVE − HYB-M − HYB-L + LATE, by row and lineage; hits, lives lost, Bombs before a hit, death-bombs, hits with no Bomb left, per 1,000
  alive, by killer and arm; S6E clears per arm; paired counts against LATE-251.

Budget: soft 7.5M, hard 8.5M decisions in all (step 0 + shards + replays).

## Status

Preregistration T-20261128-621 (step 0 PASS, 61,615 decisions). 16 shards played on GitHub-hosted runners (job `m185-swap-20261222`, runs 50913136430,
50913169494, 50913201989, 50913233053, 50913268716, 50913299075), all rc 0, no game cut, no `rest` job. Collected, replayed and recomputed locally on
2026-12-22 (lane B, Intel Xeon, torch 2.9.1, math env pinned).

## Result — reading MOVES (H185 SUPPORTED; a diagnosis, not a gain)

| cell | movement | Bomb / skill | clears of 192 | S4L | S5N | S5H | S6E | rate (hits + Bombs before a hit, per 1,000 alive) |
|---|---|---|---|---|---|---|---|---|
| LATE (committed) | LATE-251 | LATE-251 | 61 | 26 | 30 | 5 | 0 | 0.5917 |
| MOVE (committed) | MOVE | MOVE | 85 | 42 | 33 | 4 | 6 | 0.5993 |
| **HYB-M** | MOVE | LATE-251 | **131** | 48 | 47 | 20 | **16** | **0.4591** |
| HYB-L | LATE-251 | MOVE | 26 | 6 | 19 | 1 | 0 | 0.7610 |

- **D_M = +70** (bar ≥ +12 ✓); rate(HYB-M) / rate(LATE-251) = **0.776** (bar ≤ 0.90 ✓); every clear of both hybrid arms genuine (157 of 157, `not_genuine` = []) ✓;
  the lowest-seed HYB-M clear of each row replays digest-equal, 4 of 4 (S4L 48500 / 182680, S5N 48500 / 182696, S5H 48600 / 182712, S6E 48600 / 182728) ✓.
- **D_B = −35**; interaction MOVE − HYB-M − HYB-L + LATE = **−11**. BOMBS conditions not met (D_M > +5, D_B < +12).
- By lineage (HYB-M / HYB-L / MOVE / LATE): 48500 41 / 8 / 28 / 18, 48600 49 / 8 / 24 / 23, 48700 41 / 10 / 33 / 20. D_M +23 / +26 / +21.
- Paired against LATE-251 (clears only by one of the two): HYB-M 74 v 4, HYB-L 12 v 47, MOVE 43 v 19.
- Per 1,000 alive (HYB-M / LATE / MOVE / HYB-L): hits 0.192 / 0.283 / 0.171 / 0.235; lives lost 0.112 / 0.159 / 0.141 / 0.192; Bombs before a hit 0.267 / 0.309 / 0.429 / 0.526;
  death-bombs 0.080 / 0.124 / 0.029 / 0.043; hits with no Bomb left 0.109 / 0.158 / 0.141 / 0.192. Lasers 0.075 / 0.115 / 0.069 / 0.089. Full tables by killer in
  `result.json` (`table`, `table_by_row`).
- **Reading:** MOVE's moves are better than LATE-251's, and MOVE's Bomb head is worse: it spends Bombs early (Bombs before a hit +43 % v LATE) and then has none
  left to save a hit (death-bombs −76 %). MOVE's own clear gain over LATE (+24) is what is left of a much larger movement gain after its Bomb head took part of
  it back. With LATE-251's Bomb decision, MOVE's moves clear 131 of 192, 16 of 48 on Stage 6 Easy.
- Recompute equal (`recompute_equal: true`); the separate raw recount (`recount/raw_recount.py`, stdlib only) gives the same clears, D_M, D_B, interaction and rates.

**Limits.** A diagnosis: it does not count as a gain. The seeds are M182 CP1's (no longer fresh; the corners are committed games, the hybrids were played on the
same seeds and code). HYB-M is a new policy object (two networks per decision); it has not been played on fresh seeds or in the stack. MOVE's 18 new inputs read
simulator values not on screen (QA-20). Three lineages share the 16 seeds of a row. The driver is unaudited.

**Decisions:** step 0 61,615 + 16 shards 6,639,775 + replays 77,794 = **6,779,184** (soft 7.5M, hard 8.5M).
