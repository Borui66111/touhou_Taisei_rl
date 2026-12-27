# M151 — First clears on rows nobody has cleared (lane B, eval only, single run)

Brief `claude/taisei-rsi-worker-brief-20261216-d.md`, lane B 3 (supervisor Cycle 107); opened only by the M150 CP1 pass. Driver
`research/rsi/m151_first_clears.py` (thin wrapper over the pinned `m150_death_bomb.py` 3cf50043), tests `test_m151_first_clears.py` (5).

**H151:** SHORT-143 in the DB stack (M150's death-bomb rule in the M121 ARM stack) clears Stage 5 Hard, Stage 6 Normal, Stage 5 Lunatic and Stage 6 Hard
at least sometimes.

## Design

DB arm only, 30k cap, 16 new seeds × 3 lineages = 48 episodes per row: S5H 186000–186015, S6N 186100–186115, S5L 186200–186215, S6H 186300–186315.
Pipelines 186990–186993. No dev seed, no sealed seed. 12 shards of 16 episodes.

## Criteria (brief, verbatim in substance; per row, no pooling; fixed before any counted episode)

- **SUPPORTED** iff ≥ **3/48** genuine clears AND the lowest-seed clear replays digest-equal. **FALSIFIED** iff 0/48. Else INDETERMINATE.
- The claim is a capability of the whole stack, not of the DB rule: there is no REF arm.

**Report:** mean value, boss phase reached, real life losses with a Bomb in stock, the last three hits of every episode.

**Budget:** ≤ 4.5M decisions, hard 5.8M. A shard's stop = min(its own worst case, its equal share of what is left). An episode cut by a stop makes the task
INCOMPLETE. Crash rule T-20261128-470. A job that dies before playing any episode is relaunched unchanged. Jobs ≤ 330 min.

## Step 0 checks — PASS (157,132 decisions ≤ 250,000; local 2 cores, pinned math env; library 24390655…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- The gate is open: M150 CP1 passed (T-20261128-492). Pins and the model gates OK. Seed blocks 186000–186399 and 186990–186999 free.
- One DB pipeline per row (48600; plumbing only, not counted): stage and difficulty right at every state, death-bombs accepted 0 / 2 / 2 / 1 (S5H / S6N / S5L / S6H), none refused,
  none of the four episodes cleared. Open-loop replays digest-equal 4/4.

**Limits (disclosed in advance).** Three lineages share 16 seeds per row; a row at exactly 3/48 is weak evidence of a rate; there is no REF arm, so nothing here says what
the DB rule adds on these rows.

## Preregistration

**T-20261128-494**, pushed before any counted episode. Specs m151-cp1-20261216-a … -d (3 shards each), one job_id.

## Result (2026-12-16): first clears on S5H and S6N → SUPPORTED; S5L and S6H INDETERMINATE (final; review_required)

Runs 49739567186 / 49739585748 / 49739604863 / 49739623558; 192/192 rc 0, no crash, no cut; 43–70 min per shard.

| Row (48 episodes each) | Genuine clears | Per lineage 48500 / 48600 / 48700 | Verdict (bar 3) | Mean value (cap 30k) | Real life losses / episode (with a Bomb in stock) |
|---|---|---|---|---|---|
| S5H | **3** | 0 / 2 / 1 | **SUPPORTED** (exactly at the bar) | 14,428.5 | 2.96 (0) |
| S6N | **5** | 0 / 4 / 1 | **SUPPORTED** | 25,215.0 | 2.90 (0) |
| S5L | 2 | 1 / 1 / 0 | INDETERMINATE | 12,130.6 | 3.08 (0) |
| S6H | 1 | 0 / 0 / 1 | INDETERMINATE | 19,179.2 | 3.04 (0) |

- All 11 clears are genuine; the lowest-seed clear of every row replays digest-equal (4/4). `recompute` and a separate raw recount agree.
- 260 of 260 requested death-bombs were accepted; no real life loss came with a Bomb in stock; no hit within 150 frames after a saved one.
- **Where episodes end (last hit):** S5H boss phases 3 / 5 / 6 (14 / 12 / 10 of 48); S6N boss phases 16 and 11 (20 and 14); S5L phase 3 (14), with 8 episodes ending before
  the boss; S6H phases 9 and 8 (17 and 14).
- **Systematic early hits:** lineage 48600 is hit at frame 283 in 13 of its 16 S5H episodes, lineage 48700 at frame 261 in all 16 of its S5L episodes; nobody else is hit before
  frame 400. Each costs Bombs right at the start, every time, in the same place.
- **The 30,000-frame cap binds on Stage 6 Normal:** the five clears come at frames 29,405–29,959, and five more episodes (48700: four, 48500: one) are still alive at the cap
  without a clear. The one S6H clear comes at frame 29,822. With this cap the Stage 6 rates are lower bounds.
- **Decisions:** step 0 157,132 + episodes 3,375,895 + replays 92,700 = **3,625,727** of 4.5M.

**Reading.** The whole stack can clear two more rows, rarely. S5H sits exactly at its bar, so its rate is poorly known (3/48, 95 % interval about 2–17 %). Nothing here says
what the DB rule adds on these rows, and the three lineages share 16 seeds.
