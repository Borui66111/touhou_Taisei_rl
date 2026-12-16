# M156 — Take the free life on Stage 5 (lane A, single run, eval only)

Brief `claude/taisei-rsi-worker-brief-20261216-g.md`, lane A 3 (supervisor Cycle 111). Files: rule `research/rsi/life5_layer.py` (pure), driver `m156_life5.py`
(thin wrapper over the pinned `m150_death_bomb.py` 3cf50043), tests `test_m156_life5.py` (14).

**Why.** M154 found a full extra LIFE in every Stage 5 Normal episode at frame 3,936, x 160, y 170. It falls for ≈ 370 frames, and 13 of 15 were lost. A life also
refills the stock to 3 Bombs, i.e. up to three more saved hits. It falls to the bottom, so collecting it needs only a sideways move. The retired pickup layers
(M130, M133) steered for every item or climbed into the upper screen.

## Rule LIFE5 (on top of the DB stack, no training, fixed before any episode)

While a LIFE item (that type only, read from the agent's own observation `obs['items']`) is on screen and the player is alive: among the unmasked actions for which
the active shield predicts no hit within 30 frames, take the one that ends nearest to the point (item x, max(item y, 430)), and never move above y = 430 for it. If
no such action exists, or the shield predicts a hit within 30 frames for the policy's own action (it is about to act), the stack acts as usual. No frame, place or
stage is hard-coded (AST test).

Readings fixed here, because the brief leaves them open:
- "Ends nearest" = the position after the action's own frame (one decision = one frame), clamped to the playable bounds. The choice is made again every frame, so
  the player converges on the item's column instead of overshooting it.
- "Never above y = 430": the next position may not be above 430. A player who is already higher may stay level or go down, never up.
- Ties follow the policy's logit order, then the lower index, as in the shield.
- With several LIFE items on screen: the nearest.

| Row | Cap | Seeds (ARM) | REF = committed DB episodes |
|---|---|---|---|
| S5E | 30k | 185000–185015 | M150 CP2: 42 / 48 |
| S5N | 30k | 185100–185115 | M150 CP2: 28 / 48 |
| S5H | 30k | 186000–186015 | M151: 3 / 48 |
| S5L | 30k | 186200–186215 | M151: 2 / 48 |

192 pairs, ARM only (6 shards of 32). REF = 75 of 192. No dev seed, no sealed seed.

**Step 0.** Pins, models, seed scan, REF recount; does the item appear on S5E, S5H and S5L too (first 4,400 frames of one committed episode each); rule off = one
committed episode exact; **mechanism gate** on 48 pairs of short episodes (S5E 175300–175303, S5N 175310–175313, S5H 175320–175323, S5L 175330–175333, three
lineages, cap 4,400, rule on and off): the life is collected in ≥ **60 %** of the ARM episodes in which the item appears with the player alive, AND hits before
frame 4,400 at most **+0.25** per episode over rule off. Fail → stop and report.

## Criteria (brief, verbatim in substance; fixed before any counted episode)

Value = cap if cleared else alive frames. D = ARM − REF genuine clears. R = mean over the rows of the mean-value ratio.
**SUPPORTED** iff D ≥ **+14** AND R ≥ **1.04** AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal. **FALSIFIED** iff
D ≤ +2 or R < 1.00. Else INDETERMINATE. An episode equals its REF episode up to the first changed action; more than 5 % mismatches = integrity failure.
Report: D without S5N 185100–185104 (the seeds on which the item was found), the share collected, hits while seeking.

**Budget:** ≤ 4M decisions, hard 5M. **Disclosed:** the brief gives step 0 ≤ 0.4M, but its own gate (48 pairs × 2 × 4,400 frames) already needs 0.42M. I set the step-0
line to 0.5M; the task's budget and hard stop are unchanged.

**Limits (disclosed in advance).** The item was found on S5N 185100–185104. REF outcomes are known. The rows S5H and S5L have almost no REF clears, so D there can
hardly fall. Lineages share seeds. M155 may change the shield in parallel, so a combination needs its own check.

