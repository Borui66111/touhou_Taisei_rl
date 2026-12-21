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

Preregistration and step 0: see the ledger event "M185 preregistration". No counted game has been played at the time this README was written.
