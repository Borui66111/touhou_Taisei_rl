# M162 — Is one Bomb for one life a good trade? AIM over the whole of Stage 6 (lane B, single run, eval only)

Brief `claude/taisei-rsi-worker-brief-20261217-b.md`, lane B 4 (supervisor Cycle 115). Driver `research/rsi/m162_aim_stage6.py` (thin wrapper over the pinned `m159_stage6_life.py` ce69d6a4; rule
`aim_layer.py` 0d5c9e8e, unchanged), tests `test_m162_aim_stage6.py` (6).

**Disclosed first: this task was designed after M159's gate was seen.** There the rule AIM (stand under the first big fairy of Stage 6 until it dies, then take the life it drops) failed on hits: +0.81 per
episode before frame 1,500, bar +0.25. But all 45 hits were saved by a death-bomb, nobody lost a life, and 30 of 36 episodes gained one, which also refills the Bomb stock. The gate was a stand-in for the outcome.
Here the outcome itself is tested. M159 stays as it is: gate failed, no test.

**H162.** AIM on the standard stack raises genuine Stage 6 clears over a whole stage.

| | |
|---|---|
| **REF** | M159's map: the standard stack alone (DB + HOLD1 + LIFE5, SHORT-143, three lineages, old shield), cap 40,000 |
| **ARM** | the same stack + AIM, the same seeds, played here |
| Rows | S6E 188000–188015, S6N 188100–188115, S6H 188200–188215; 144 pairs; 6 shards of 24 in the map's order |

**No map outcome had been read when this was preregistered.** The map's six shards were still playing; no map output existed on the branch or in this checkout (`checks/checks.json`:
`map_outputs_in_this_checkout` false). The driver refuses to read the map before the preregistration is in the ledger.

## Criteria (brief, verbatim in substance; M159's own test criteria)

Value = 40,000 if cleared else alive frames. D = ARM − REF genuine clears. R = mean over the rows of the mean-value ratio.
- **SUPPORTED** iff D ≥ **+14** of 144 AND R ≥ **1.03** AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal.
- **FALSIFIED** iff D ≤ **+2** or R < **1.00**. Else INDETERMINATE.
- **Integrity:** a pair is equal up to the first action the rule changes; more than 5 % mismatches = failure (then not SUPPORTED). REF's layer logs where the rule would have acted first; differences are counted too.

**Report:** life collected; Bombs spent before frame 1,500; lives and Bomb stock when the first boss appears; clears by frame 30,000; per-lineage clears. No row claims.
Reading fixed here: the records do not hold lives and stock at every frame, so they are read from open-loop replays of both arms up to the first snapshot with an active boss (about frame 3,800), for the first four
seeds per row and lineage (72 replays).

**Limits (disclosed in advance).** A rule for Stage 6 only, found by reading the game's source and M154's replays. Old shield; M155 may replace it. M159's 40k cap was chosen after episodes were seen ending at 30k (both
arms use it). Three lineages share 16 seeds per row.

**Budget:** ≤ 5M decisions, hard 6M; a shard's stop = min(its own worst case, its equal share of what is left). Jobs ≤ 330 min. An episode cut by a stop makes the test INCOMPLETE. A crashed episode follows
T-20261128-470 (one unchanged re-run; a second crash = not cleared; never dropped).

## Step 0 — PASS (61,640 decisions)

- AIM through this child = M159's gate episode S6N 48700 / 188312 on all 24 fields and records (a hit at 596, the fairy killed, the life collected).
- Pipeline of the ARM at 40k, S6E 48600 / 187513: genuine clear at 30,070 with three lives lost, the life dropped at 750 and collected; replay digest-equal. One episode, not counted.
- The test seeds are held only by M159's files (excused by name). Library 47371158…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18.

## Preregistration

Ledger event **M162 preregistration** (ID in `research/rsi/trajectory/events.jsonl`), pushed before any counted episode and before any map outcome was read.
