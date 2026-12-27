# M164 — A shield that can plan one turn (lane B, LONG, eval only)

Brief `claude/taisei-rsi-worker-brief-20261217-d.md`, lane B 1 (supervisor Cycle 117). LONG, run 1 of ≤ 3. Files: rule `research/rsi/plan_shield.py`, driver
`m164_plan_shield.py` (thin wrapper over the pinned `m155_swept_contact.py` 520d71aa), step-0 measurement `m164_plan_check.py`, tests `test_m164_plan_shield.py`.

**Why.** The shield only asks "what if I hold ONE action for 30 frames?". In M155's `body` arm its "no way out" alarm with an empty stock was followed by a hit
within 30 decisions in only 174 of 849 cases (supervisor's count on the CP1 files). A way out that needs a turn is invisible to it.

**H164.** If the shield's fallback searches plans with one turn (action a1 for k frames, then a2) instead of held actions only, it finds real ways out, spends
fewer Bombs, loses fewer lives and clears more on Stages 5 and 6.

## Rule PLAN (fixed in the brief, nothing tuned)

It acts only where the pinned shield's reason is `fallback` (the policy's action is hit within 30 frames and no valid held action is free for 30).

- **Candidates:** every valid held action + every plan (a1 valid under the wall mask, k ∈ {1, 2, 3, 4, 6, 8, 10, 12, 16, 20}, a2 any of the 18) + the rest of the
  plan followed at the previous decision.
- **Hazards:** exactly those of M155's `body` arm on those paths (both projectile models, swept contact, active lasers, telegraphs, bodies), horizon 60.
- **Choice:** the first action of the candidate with the latest first hit (none = latest). Ties: the followed plan, a held action, the higher policy logit of a1, the
  smaller k, the lower indices.
- **M98 Bomb rule:** unchanged, but it reads the chosen candidate's first hit: free for 30 frames → no fallback, no rule Bomb; hit within 10 → Bomb as before.
- Learned Bomb head, death-bomb rule, policy input: unchanged. HOLD1 and LIFE5 off, as in REF.

Three readings of mine, fixed before any episode: (1) "none" and "hit at frame 60" are the same, as in the shield's own decoding. (2) The followed plan stays "followed" after its turn
(a2 held) until a held action is chosen, the shield's reason is not `fallback`, or its next action is masked. (3) The rule does not look at whether the player is alive,
exactly like the pinned shield.

## Step 0

**(a) Equality — PASS.** With held actions only, the new path code returns the pinned `body` frames of all 18 actions at every decision of two episodes (S5N 48600 / 185100:
16,521; S6E 48600 / 185200: 30,000) and at all other evaluated decisions (46,960 in total, 0 differences). In the unit tests the fast search equals the full evaluation of every path with
M155's own masks on random scenes (bullets, active lasers, telegraphs, bodies, a player entering from outside).

**(b) Measurement.** The 24 committed `body` episodes M160 used (S5N 185100–185103, S6E 185200–185203, three lineages), re-simulated open loop, rule not acting: 24/24 digest-equal,
every killer as logged, logged shield frames reproduced at every checked decision (533,375 decisions).

| A plan free for 30 frames exists | all | S5N | S6E | stock 0 | stock > 0 |
|---|---|---|---|---|---|
| **at alarm onsets** (fallback, first hit ≤ 10, no alarm in the 30 decisions before) | **197 of 408 (48 %)** | 116 of 188 | 81 of 220 | 104 of 200 | 93 of 208 |
| at alarms in the last 15 decisions up to a hit | 34 of 94 (36 %) | 5 of 38 | 29 of 56 | 34 of 94 | — |

By the killer of the next hit (pre-hit alarms): laser 18 of 48, projectile 16 of 46. **383 of the 408 onsets were not followed by a hit within 30 decisions at all.**

**(c) Mechanism gate — PASS:** 48 % ≥ 30 %.

**(d) Cost — PASS:** 7 s of 330 s (S5N) and 20 s of 889 s (S6E) per pipeline episode, 2.2 % and 2.3 % of the rest (bar 25 %); a search takes about 9 ms, at most 32 ms.

**(e) Pipelines (48600; plumbing, not evidence).** S5N 187520: 483 searches, 192 changed outputs, 24 rule Bombs not spent, none added, cleared (1 real loss). S6E 187521: 681 searches, 484
changed outputs, 117 rule Bombs not requested, none added, cleared (2 real losses). Open-loop replays digest-equal 2/2. **Layer off = the committed `body` episode** S5N 48600 / 185111 on all 22 compared
fields. Pins, model gates, REF recount (S5N 36, S6E 16 of 48; guard S3L 23, S4L 24 of 24), seed scan (187520–187529 free) OK. M153's stack test and M161's identity episodes also hold some of the paired
seeds; both are added to the tasks excused by name. Everything counted: **782,929 decisions** (bar 800,000), library 57553154…, validate_rebuilt_sim PASS, torch 2.9.1+cu128 CPU, Python 3.13.18.

**Two things I saw in the pipelines, before the preregistration. The rule stays exactly as briefed.**

1. **Plans are hardly ever followed to their turn** (0 of 227 starts on S5N, 3 of 564 on S6E). One frame later either a held action is free again and the pinned shield takes over, or the predicted hazards
   have changed and a new search starts. The rule works as one-turn look-ahead that is renewed every frame, not as a manoeuvre that is carried out.
2. **About one played plan in six cannot be carried out as planned** (S5N 44 of 251, S6E 115 of 640): its second action is one the wall mask forbids when the turn comes ("a2 any of the 18"), e.g. "wait one frame, then
   down-right" at the lower edge. The plan is then dropped and a new one is searched. It does not carry the gate: at the searches with a free plan, a free plan that the mask allows exists in 237 of 240 (S5N) and 591 of 600 (S6E)
   cases, and at the onsets of two `body` episodes in 22 of 23 (`m164_mask_check.py`, `checks/mask/`). But it can cost frames. If the result is weak, this is a known defect of the rule, not evidence against planning a turn.

## Arms, rows, criteria (brief, verbatim in substance; fixed before any counted episode)

SHORT-143, three lineages, M121 ARM stack, death-bomb rule on.

- **REF** = M155's `body` arm (SWEPT+BODY), as played there. **ARM** = REF + rule PLAN.

| | Rows and seeds (ARM only) | REF |
|---|---|---|
| **CP1** | S5N 185100–185115, S6E 185200–185215 (96 pairs); guard S3L 180200–180207, S4L 175200–175207 (48 pairs) | M155 CP1 `body` (36 and 16 of 48) |
| **CP2** | S5N 178540–178555, S6E 178560–178575, S5H 178600–178615 (144 pairs) | M155 CP2 `body` |

Caps 30k on Stages 5 / 6, 20k on Stages 3 / 4. Value = cap if cleared else alive frames. D = ARM − REF genuine clears. R = mean over the rows of the mean-value ratio.

- **CP1 PASS → self-continue:** D ≥ **+8** of 96 AND R ≥ **1.03** (S5N + S6E) AND guard D ≥ −3 of 48 AND every clear genuine. **FALSIFIED (final):** D ≤ 0 or
  R < 1.00. Else stop and wake the supervisor.
- **CP2 = final. SUPPORTED** iff D ≥ **+12** of 144 AND R ≥ **1.03** AND every clear genuine AND the lowest-seed ARM clear per row replays digest-equal.
  **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
- **Consequence, fixed now:** SUPPORTED → part of the standard shield. The claim is "with v without one-turn plans on SWEPT+BODY", independent of M155's verdict. If M160
  is SUPPORTED too, the two are tested together on new seeds before anything uses both.
- **Integrity:** a pair is equal up to the first decision at which the ARM's move or rule Bomb differs from the `body` arm's in the same state; more than 5 % mismatches = failure.
  M150's check on accepted death-bombs is kept.
- **Mechanism (report):** alarms, plans played, plans followed to the turn without a hit, rule Bombs and learned Bombs while alive, hits by killer, real life losses, stock at each loss.

**Fallback (brief):** if CP1 fails, the alarms are wrong because of the predicted hazards, not because of the missing turn; next is a check of which predicted hazards never arrive. No
second variant in this task.

**Limits (disclosed in advance).** The rule was designed after reading the M155 CP1 `body` files, i.e. the CP1 seeds; CP2 is clean. CP1's REF outcomes are known. The shield still misses
most moving lasers (M160). A plan is only as good as the predicted hazards. Lineages share seeds. Most alarms are not followed by a hit anyway, so a way out that exists need not be one that was needed.
**M155 CP2:** no outcome of it had been read by me or a script of mine when this was pushed, and lane A had published none. Seven of its 15 shards had already been committed by the runners as raw files; the seed scan skips that folder.


**Budget:** ≤ 8M decisions, hard 9.6M; a shard's stop = min(its own worst case, its equal share of what is left). Jobs ≤ 330 min. An episode cut by a stop makes the
checkpoint INCOMPLETE. Crashes: T-20261128-470.

## Preregistration

**T-20261128-528**, pushed before any counted episode and before any M155 CP2 outcome was read. Specs m164-cp1-20261217-a / -b (3 shards of 24 episodes each), stop per shard 640,360 = its own worst case.

## CP1 (run 2) — FALSIFIED (final): D 0 of 96, R 1.0121 → no CP2

Runs 49928762303 / 49928795884, 6 shards rc 0, 144 episodes, 2,955,444 decisions, 0 cut by a stop. `cp1.json`; `recompute` equal; a separate recount straight from the runner files agrees; every clear genuine;
144 of 144 pairs equal up to the first changed output (0 mismatches); death-bomb check passes.

| Row | Pairs | REF → ARM, genuine clears | Value ratio | Alive when cut, REF → ARM | Hits per episode | Real life losses per episode |
|---|---|---|---|---|---|---|
| S5N | 48 | 36 → 37 | 1.0141 | 0 → 0 | 3.31 → 3.25 | 2.29 → 2.13 |
| S6E (30k cap) | 48 | 16 → 15 | 1.0101 | **11 → 16** | 2.94 → 2.88 | 2.48 → 2.27 |
| **Primary** | **96** | **52 → 52: D 0** (bar +8, FALSIFIED at ≤ 0) | **R 1.0121** (bar 1.03) | | | |
| Guard S3L + S4L | 48 | 47 → 48 (+1; bar −3) | 1.017 / 1.000 | 0 → 0 | | |

Seed-paired on the primary rows: 17 v 17. Seed bootstrap of D −11 to +12 (report only).

- **What the rule did:** the shield's fallback decisions fall from 26,315 to 5,152 on S6E and from 16,216 to 8,414 on S5N, and on S6E laser hits fall 104 → 78, but end-point hits rise 30 → 52. Hits and lost lives barely move.
  My reading: the missing way out was mostly one that was not needed; the alarms go away, the hits do not.
- **Plans are almost never carried out:** 20,294 plans were started on S6E and 70 were followed to their turn (S5N 7,204 and 131); they are re-planned nearly every frame.
- **Known defect, played as briefed (disclosed before the preregistration):** about one played plan in six ends in an action that the wall mask forbids at the turn. I did not measure whether a fixed rule would do better.
- **The 30k cap cuts S6E games alive in both arms (11 and 16 of 48),** so this row cannot show a gain that would come after frame 30,000. That is a description; the verdict follows the preregistration.
