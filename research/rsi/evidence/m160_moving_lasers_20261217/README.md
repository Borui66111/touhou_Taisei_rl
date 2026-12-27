# M160 — Let the shield see moving lasers (lane A, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261217-b.md`, lane A 1 (supervisor Cycle 115). LONG, run 1 of ≤ 2. Files: fork `research/rsi/tti_fork_moving_laser.py`,
driver `m160_moving_lasers.py` (thin wrapper over the pinned `m155_swept_contact.py` 520d71aa), step-0 measurement `m160_laser_check.py`, tests
`test_m160_moving_lasers.py` (23).

**Why.** Under SWEPT+BODY lasers cause 218 of 300 hits on S5N + S6E, and most of them are predicted by no fork even one frame before. The combined fork holds
a laser where it is now; the lasers that kill move. M129 and M134 built a moving-laser hazard but were stopped in step 0 by an alarm-rate line; no episode was
ever played. There is no alarm gate here.

**H160:** adding the moving-laser hazard to SWEPT+BODY lowers laser hits and raises genuine clears on Stages 5 and 6.

## Step 0 — mechanism gate PASS on attempt 2 (motion model corrected once, as the brief allows)

24 committed M155 CP1 `body` episodes (S5N 185100–185103, S6E 185200–185203, three lineages) re-simulated open loop: 24/24 digest-equal, every killer as logged,
the logged shield frames reproduced at every checked decision (533,375 decisions). **59 laser hits** (S5N 30, S6E 29). "Held": the executed action held,
first predicted hit ≤ d + 2. "Path": a hit predicted on the positions the player really took.

| Decisions before the hit | `body` (REF) | LM-V (M129's) | LM-C (game's radius) | **corrected, visual** | **corrected, game's radius** |
|---|---|---|---|---|---|
| 1, held (**gate ≥ 60 %**) | 8 | 37 | 40 (68 %) | 47 | **48 (81 %)** |
| 1, path | 6 | 35 | 35 | 42 | 45 |
| 5, held | 2 | 26 | 23 | 32 | 30 |
| 5, path (**gate ≥ 50 %**) | 9 | 23 | 24 (41 %, **miss**) | 37 | **36 (61 %)** |
| 15, path | 15 | 29 | 28 | 28 | 31 |
| New alarms per 1,000 alive decisions, S5N / S6E (report only) | — | 17.7 / 19.0 | 16.9 / 17.8 | 4.3 / 6.9 | **3.5 / 6.7** |

- **Attempt 1 (LM-V, LM-C as briefed) missed** the path gate: 23 and 24 of 59 (`checks/members_attempt1.json`). What the missed hits were, from the pinned
  source and the same replays: (1) **a growing head**: the killing piece lies where the laser had not been yet (most Stage 6 cases, and the spiral lasers of
  Stage 5); (2) **points matched by index are different points of the curve** in two frames, because the game resamples the laser every frame; (3) **lasers that
  had just become active** have no history in M129's module.
- **The correction** (`src/lasers/laser.c`): a laser is a window of a curve in "laser time", and the window's head moves on by `speed` per frame. So: match by
  laser time, continue the curve beyond the head with the turn rate and speed change of its last two pieces, and keep a history of every laser, active or not.
  Width follows the game's own formula. No margin, no tuned number.
- I checked the corrected geometry on random frames, not on hits, while writing it: one frame ahead the real laser lies within 2 px of the prediction at
  99.9 % (S5N) and 99.6 % (S6E) of its points. I read the gate once, after the model was finished.
- **Fewer false alarms than M129's model, not more**: 3.5 and 6.7 new alarms per 1,000 decisions instead of 17–19.
- **Chosen by the brief's rule** (path at 5: 37 v 36, within 2 hits → the game's radius): `ltc`.
- Still weak: standing waves (S6E phase 11) and beams that swing under script control are extrapolated linearly; 11 of 59 hits stay unseen one decision before.

### Other step-0 checks — PASS (725,895 decisions, everything counted; library bded3858…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and model gates OK. REF recount of CP1: S5N 36, S6E 16 of 48 as briefed; guard S3L 23 and S4L 24 of 24. Pipeline seeds free; the paired seeds are held only by files of
  the tasks excused by name. No M155 CP2 file existed in this checkout; none was read.
- **Member off = the committed `body` episode** S5N 48600 / 185111 on all 22 compared fields.
- Pipelines (48600; not counted): S5N 175982 (16,334 decisions, 181 changed outputs, cleared) and S6E 175983 (29,893 decisions, 1,496 changed outputs, cleared); open-loop
  replays digest-equal 2/2. The new hazard costs about 2–3 ms per decision.
- 85,791 of the decisions (upper bound) are four replays that a path bug of mine stopped before they wrote their results; they were repeated unchanged.

## Arms, rows, criteria (brief, verbatim in substance; fixed before any counted episode)

SHORT-143, three lineages, M121 ARM stack, death-bomb rule on; HOLD1 and LIFE5 off. The policy's input vector keeps its old time-to-impact values.

- **REF** = M155's `body` arm (SWEPT+BODY), as played there. **ARM** = REF + moving lasers (`ltc`): the shield's frames = min of both.

| | Rows and seeds (ARM only) | REF |
|---|---|---|
| **CP1** | S5N 185100–185115, S6E 185200–185215 (96 pairs); guard S3L 180200–180207, S4L 175200–175207 (48 pairs) | M155 CP1 `body` (36 and 16 of 48) |
| **CP2** | S5N 178540–178555, S6E 178560–178575, S5H 178600–178615 (144 pairs) | M155 CP2 `body`, **unread at this preregistration** |

Caps 30k on Stages 5 / 6, 20k on Stages 3 / 4. Value = cap if cleared else alive frames. D = ARM − REF genuine clears. R = mean over the rows of the mean-value ratio.

- **CP1 PASS → self-continue:** D ≥ **+8** of 96 AND R ≥ **1.03** (S5N + S6E) AND guard D ≥ −3 of 48 AND every clear genuine. **FALSIFIED (final):** D ≤ 0 or
  R < 1.00. Else stop and wake the supervisor.
- **CP2 = final. SUPPORTED** iff D ≥ **+12** of 144 AND R ≥ **1.03** AND every clear genuine AND the lowest-seed ARM clear per row replays digest-equal.
  **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
- **Consequence, fixed now:** SUPPORTED → part of the standard shield. The claim is "with v without moving lasers on SWEPT+BODY"; it does not depend on M155's final
  verdict.
- **Integrity:** a pair is equal up to the first decision at which the ARM's move or Bomb differs from the `body` arm's in the same state; more than 5 %
  mismatches = failure. M150's check on accepted death-bombs is kept.
- **Mechanism (report):** hits and real life losses by killer, proactive Bombs, stock at each loss.

**Limits (disclosed in advance).** CP1's REF outcomes are known. The direction was retired twice on alarm rates. The step-0 hits come from CP1 seeds that are played
again in CP1 (24 of the 96 pairs), and the motion model was corrected after looking at them. Lineages share seeds. HOLD1 and LIFE5 are off.

**Budget:** ≤ 8M decisions, hard 9.6M; a shard's stop = min(its own worst case, its equal share of what is left). Jobs ≤ 330 min. An episode cut by a stop makes the
checkpoint INCOMPLETE. Crashes: T-20261128-470.

## Preregistration

**T-20261128-521**, pushed before any counted episode and before any M155 CP2 outcome was read. Specs m160-cp1-20261217-a / -b (3 shards of 24 episodes each), stop per shard
640,360 = its own worst case.

## CP1 — FALSIFIED (final, no CP2)

Runs 49901182299 (shards 0–2) and 49901209955 (shards 3–5), 3,011,214 decisions. **Re-run, disclosed:** the second run's plan job was cancelled at its 10-minute limit during checkout, before any episode; it was run again unchanged (attempt 2).
144 of 144 episodes, no crash, none cut by a stop; all manifests pass; 0 mismatches in 144 pairs; death-bomb check OK; 0 clears that are not genuine. `recompute` reproduces `cp1.json`; a separate recount from the raw runner files, without the
project's modules, gives the same numbers (`recount/`).

| | REF (SWEPT+BODY) | ARM (+ moving lasers) | D | ratio of mean value |
|---|---|---|---|---|
| **S5N** | 36 of 48 | 35 of 48 | −1 | 0.9941 |
| **S6E** | 16 of 48 | 10 of 48 | −6 | 1.0353 |
| **Primary** | **52 of 96** | **45 of 96** | **−7** (bar +8; D ≤ 0 = FALSIFIED) | **R 1.0147** (bar 1.03) |
| Guard S3L + S4L | 47 of 48 | 48 of 48 | +1 (bar −3) | |

Paired (ARM only v REF only): S5N 8 v 9, S6E 6 v 12. Bootstrap over seed groups for D: −19 to +4 (report only). Clears of 48600 / 48700 / 48500: S5N 11 / 15 / 9 v 12 / 15 / 9; S6E 7 / 3 / 0 v 12 / 3 / 1.

**How the games end, all 96 primary pairs (report only; asked for by the supervisor after 64 pairs had been seen):**

| | Cleared | Lost all lives | **Alive when cut at 30k** | Lives lost | Hits | Laser | End point | Swept only | Body |
|---|---|---|---|---|---|---|---|---|---|
| S5N REF | 36 | 12 | **0** | 110 | 159 | 114 | 35 | 10 | 0 |
| S5N ARM | 35 | 13 | **0** | 108 | 126 | **57** | **64** | 5 | 0 |
| S6E REF | 16 | 21 | 11 | 119 | 141 | 104 | 30 | 7 | 0 |
| S6E ARM | 10 | **8** | **30** | **87** | 92 | **44** | 36 | 11 | 1 |

- **The hazard does what it was built for:** laser hits fall by half on both rows (114 → 57, 104 → 44).
- **On S5N, the clean row (no game is cut), this buys nothing:** end-point hits rise from 35 to 64, and as many lives are lost (108 v 110). The shield seems to leave the laser and to be hit by something else; that reading is mine and was not tested.
- **On S6E the 30k cap hides the outcome:** the ARM loses 8 games instead of 21, but 30 of its 48 games are still running when they are cut (REF 11), and Stage 6 clears come at ≈ 29,400 frames. Whether these games would have been cleared is unknown.
  This does not change the verdict, which is read by the preregistration. M166 (lane B) asks the question again with its own preregistration, new seeds and a 40k cap; its Stage 5 row says whether S5N's picture holds.
- **Consequence, as fixed:** moving lasers do not join the standard shield on this evidence.
