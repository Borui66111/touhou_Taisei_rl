# M152 — With the death-bomb rule on, stop spending Bombs early (lane A, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261216-e.md`, lane A 1 (supervisor Cycle 109). LONG, run 1 of ≤ 3. Driver
`research/rsi/m152_hold_bombs.py` (thin wrapper over the pinned `m150_death_bomb.py` 3cf50043), tests `test_m152_hold_bombs.py` (21).

**Why.** With the death-bomb rule (DB, M150) on, every real life loss left in M150 CP1 (303 of 303) comes with an empty stock, so the Bomb budget is
now the limit. A death-bomb saved the life every time. A proactive Bomb (M98 rule or learned head, player alive) takes one Bomb and only helps if a
hit was really coming. M150 CP1's DB arm spent 747 Bombs proactively next to 259 on the DB rule.

**H152:** in the DB stack, holding back proactive Bombs raises genuine clears on the weak rows.

## Design

**Arms** (SHORT-143, three lineages, M121 ARM stack, DB rule on in all of them; fixed before any episode, no tuning, no third variant):

| Arm | A Bomb requested by the M98 rule or the learned head **while the player is alive** is cancelled … |
|---|---|
| **REF** | never (M150's DB arm, unchanged) |
| **HOLD1** | when the stock is exactly 1 |
| **DBONLY** | always |

Requests while the player is not alive are never cancelled, in any arm. Movement and shield overrides are unchanged. The rule reads the agent's own
observation only. The layer sits outside M150's guard; every request while alive is logged (step, source, stock, predicted hit times), and the
cancelled ones are listed by step. The loader checks that the cancelled steps are exactly the rule, that none of them was played, and that every other
request was. The pinned reports get a view without the cancelled requests.

| Row | Cap | CP1 seeds (HOLD1 + DBONLY) | CP1 REF (committed M150 DB episodes) | CP2 seeds (**new**; chosen arm + REF) |
|---|---|---|---|---|
| S3L | 20k | 180200–180215 | M150 CP1 | 178400–178415 |
| S2L | 20k | 175000–175015 | M150 CP2 | 178420–178435 |
| S4L | 20k | 175200–175215 | M150 CP2 | 178440–178455 |
| S5N | 30k | 185100–185115 | M150 CP2 | 178460–178475 |
| S6E | 30k | — | — | 178480–178495 |

CP1 = 192 pairs per arm, 384 episodes (12 shards of 32). CP2 = 240 pairs, 480 episodes (15 shards of 32). Pipelines 175930 / 175931. **M150 CP2's
episodes are read only after M150's result event is in the ledger** (`m150_final`, enforced in the loader and in `collect`). No dev seed, no sealed
seed.

## Criteria (brief, verbatim in substance; fixed before any counted episode)

Value = cap if cleared else alive frames. D = arm − REF genuine clears. R = mean over the rows of the mean-value ratio.

**CP1 = choice of the arm.** Chosen arm = the higher D (tie → higher R → HOLD1). **PASS → self-continue:** chosen arm D ≥ **+12** of 192 AND R ≥ **1.01** AND
every clear genuine. **FALSIFIED (final):** both arms D ≤ 0. Anything else, or an integrity failure → stop this task.

**Integrity.** An episode without a cancelled request equals its REF episode exactly; one with a cancelled request equals it up to the first one.
More than 5 % mismatches = integrity failure. M150's check on accepted death-bombs (confirmed natively, alive afterwards, stock as expected) is kept.

**CP2 = final (new seeds, chosen arm and REF).** **SUPPORTED** iff D ≥ **+16** of 240 AND R ≥ **1.02** AND every clear genuine AND the lowest-seed clear of the
chosen arm on each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
**Row claims (separate, CP2 only):** D ≥ +10 % of the row's pairs AND ratio ≥ 1.03.
**Consequence, fixed now:** SUPPORTED → the chosen arm is the Bomb policy of the standard stack. Otherwise M150's DB arm stays.

**Power** (supervisor's stock model, crude): predicted S3L clears REF → HOLD1 → DBONLY 0.57 → 0.74 → 0.85 if a proactive Bomb prevents a hit 30 % of the
time, 0.34 → 0.48 → 0.55 at 52 %. The model understates REF (observed 0.71) and ignores that Bombs also damage the boss and clear the screen, so expect
less.

**Mechanism check (report):** proactive Bombs, cancelled requests and death-bombs per episode; hits and real life losses per episode; hits within 60
and 400 frames after a cancelled request (counted per burst: requests at most 60 frames apart are one burst); stock at each hit; frames per finished
boss attack; per-lineage clears.

**Limits (disclosed in advance).** H152 was formed on M150 CP1, which includes the S3L seeds. REF outcomes on the CP1 seeds are known by the time of
the verdict. The choice between two arms inflates CP1's D; CP2 is the test. One model family; three lineages share seeds.

**Budget:** ≤ 17M decisions, hard 20M. A shard's stop = min(its own worst case, its equal share of what is left). An episode cut by a stop makes the
checkpoint INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped). A job that dies before playing
any episode is relaunched unchanged. Jobs ≤ 330 min.
**Fallback:** FALSIFIED → early Bombs pay for themselves; the next lever is fewer hits (training), not Bomb rules.

## Step 0 checks — PASS on the second, like-for-like identity attempt (130,018 decisions ≤ 250,000; local 2 cores, Intel Xeon with AVX-512, pinned math env; library cd6fb37f…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and model gates OK. REF recount, M150 CP1 DB on S3L: **34 / 48** genuine (14 / 13 / 7), as briefed. Seed blocks free (one ledger number inside the
  block, 178411 in T-20261128-77, is checked to be a decision count). The paired seeds are held only by files of the tasks excused by name.
- **Two pipelines (48600; plumbing only, not counted):** HOLD1 on S3L 175930 cancelled 46 requests in 2 bursts, all at stock 1; DBONLY on S5N 175931
  cancelled 22 in 4 bursts. No cancelled request was played, every death-bomb was accepted, open-loop replays digest-equal 2/2.
- **Identity, attempt 1 FAILED: a host difference, not the layer.** With the layer disabled, S3L 48600 / 180205 equals the committed M150 episode (made on
  an AMD EPYC 7763) for 8,954 decisions; then the **movement** shield picks action 14 instead of 17. Diagnosis (`checks/identity_attempt1/`):
  - M150's own pinned child, played on this host, **equals M152's child on every field** and differs from its own committed episode at the same decision.
    So the layer changes nothing.
  - numpy without its AVX-512 kernels gives the same episode as with them, so this is not the cause of T-20261128-482.
  - At decision 8,954 the two moves are both predicted hit-free, and their logits are 0.76791960 and 0.76791924: a gap of 3.6e-7, about six float32
    steps. Rounding differences between hosts decide such a tie.
- **Identity, attempt 2 PASS.** Like for like, as in M146 (accepted by the supervisor): the lowest-seed committed 48600 episode made on an Intel runner with a
  death-bomb and proactive Bombs at stock 3, 2 and 1 = S3L 48600 / 180201 (Intel Xeon 6975P-C). All 21 compared fields are equal, including the death-bomb
  record; the disabled layer logged five proactive requests.
- **Consequence.** Deterministic evaluation is not bit-reproducible on every pair of hosts; this is the first case seen (M150 CP1: 0 mismatches of 192 pairs
  over mixed runners). In M152 such a flip would show up as a pairing mismatch. The preregistered limit of 5 % is unchanged, and mismatches are listed.

## Preregistration

**T-20261128-496**, pushed before any counted episode and before any M150 CP2 outcome was read. Specs m152-cp1-20261216-a … -d (3 shards each), one job_id,
stop 720,480 per shard (the own worst case).

## CP1 — PASS for HOLD1, self-continue to CP2

Runs 49758088681 / 49758096704 / 49758104998 / 49758114011 (12 shards, 384/384 episodes rc 0; 5,945,577 decisions). REF = the committed M150 DB episodes. Collected
after M150's result event (T-20261128-498).

| Row (48 pairs) | REF | HOLD1 (ratio) | DBONLY (ratio) | HOLD1-only / REF-only | DBONLY-only / REF-only |
|---|---|---|---|---|---|
| S3L | 34 | **41** (1.072) | 35 (1.024) | 8 / 1 | 10 / 9 |
| S2L | 47 | 47 (1.000) | 48 (1.008) | 0 / 0 | 1 / 0 |
| S4L | 37 | 42 (1.035) | 46 (1.054) | 9 / 4 | 11 / 2 |
| S5N | 28 | 35 (1.086) | 27 (0.980) | 13 / 6 | 12 / 13 |
| **All (192)** | 146 | **165: D +19** (bar +12), **R 1.0479** (bar 1.01) | 156: D +10, R 1.0166 | 30 / 11 | 34 / 24 |

- **Chosen arm HOLD1** (higher D). All clears genuine; integrity 0 mismatches of 384 pairs; every accepted death-bomb confirmed. `recompute` and a separate raw
  recount reproduce the table. Seed bootstrap of D (report only): HOLD1 +7 to +32, DBONLY −3 to +24.
- **Mechanism.** HOLD1 takes *more* hits per episode than REF (S3L 5.2 v 3.7, S4L 5.0 v 4.0, S5N 5.5 v 4.6) but turns more of them into death-bombs (S3L 3.2 v 1.5),
  so real life losses fall slightly (S3L 2.04 v 2.23, S4L 1.94 v 2.19, S5N 2.19 v 2.50). Proactive Bombs per episode: 3.5 v 5.7 on S3L.
- **DBONLY splits by row:** best on S4L (46), no gain on S3L, and S5N falls by one. Holding back every early Bomb adds two to four times as many hits as HOLD1 does.
- **Limits.** S2L had no headroom (47 of 48 in REF). Choosing between two arms inflates D; CP2 on new seeds is the test.

## CP2 (new seeds) and result — SUPPORTED

Runs 49798716658 / 49798729628 / 49798746977 / 49798761556 / 49798779286 (15 shards, 85–177 min; 480/480 episodes rc 0; 8,468,546 decisions; replays 96,391). Both arms
played here.

| Row (48 pairs) | REF → HOLD1 | Value ratio | HOLD1 per lineage 48500 / 48600 / 48700 (REF) | HOLD1-only / REF-only | Row claim |
|---|---|---|---|---|---|
| S3L | 33 → **43** | 1.089 | 14 / 14 / 15 (10 / 14 / 9) | 12 / 2 | **holds** |
| S2L | 46 → 47 | 1.010 | 15 / 16 / 16 (14 / 16 / 16) | 1 / 0 | not shown (no headroom) |
| S4L | 33 → **44** | 1.080 | 15 / 15 / 14 (10 / 10 / 13) | 13 / 2 | **holds** |
| S5N | 29 → 29 | 1.002 | 5 / 10 / 14 (7 / 11 / 11) | 9 / 9 | not shown |
| S6E | 5 → **17** | 1.066 | 3 / 9 / 5 (1 / 3 / 1) | 14 / 2 | **holds** |
| **All (240)** | 146 → **180: D +34** (bar +16) | **R 1.0494** (bar 1.02) | 52 / 64 / 64 (42 / 54 / 50) | 49 / 15 | |

- All 326 clears genuine; 0 pairing mismatches of 240; 648 of 648 (HOLD1) and 395 of 395 (REF) requested death-bombs accepted; lowest-seed HOLD1 clears replay digest-equal 5/5;
  `recompute` and a separate raw recount reproduce the table. Seed bootstrap of D (report only): +20 to +48.
- **Consequence (preregistered): HOLD1 is the Bomb policy of the standard stack.** Keep the last Bomb for a death-bomb: no proactive Bomb at stock 1.
- **Mechanism.** HOLD1 is hit more often (4.95 v 3.91 hits per episode) but saves far more hits (2.98 v 1.69 death-bombs), so real life losses fall from 2.23 to 1.98 per
  episode. Finished boss attacks take about as long in both arms, so the missing Bomb damage does not drag the fights out.
- **S5N does not repeat CP1** (35 v 28 there, 29 v 29 here). 48700 gains 3, 48500 and 48600 together lose 3. No claim on Stage 5 Normal.
- Every real life loss in both arms comes with an empty stock. The next gain has to come from fewer hits or more stock.
- I looked at the raw recount once with 14 of 15 shards in (D +32 of 208). Nothing depended on it; the verdict uses the complete set.

**Total:** 14,640,532 of 17M decisions (checks 130,018 + CP1 5,945,577 + CP2 8,468,546 + replays 96,391), 2 of ≤ 3 runs.
