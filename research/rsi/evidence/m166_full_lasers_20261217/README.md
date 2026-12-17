# M166 — Moving lasers on the complete stack, with a cap that does not cut (lane B, single run, eval only)

Brief `claude/taisei-rsi-worker-brief-20261217-f.md`, lane B 1 (supervisor Cycle 121). Driver `research/rsi/m166_full_lasers.py`, tests `test_m166_full_lasers.py` (12). A thin wrapper: every layer is the installer of its
pinned driver (`full_stack.py` f8cc323c, `m160_moving_lasers.py` dd7b86fa, `m159_stage6_life.py` ce69d6a4 with `aim_layer.py` 0d5c9e8e, `cap40.py`). No rule is new, none is copied, nothing is tuned.

**Disclosed first: this task was designed after 4 of the 6 shards of M160 CP1 had been read** (by the supervisor). There, on S6E, the laser arm cleared less by frame 30,000 (7 v 11 of 32) but lost fewer games (7 v 14) and more of its
games were alive when the 30k cap cut them (18 v 7). Clears on Stage 6 come at about frame 29,500. M160 and M164 keep their preregistered readings. Here the question is asked again on new seeds, with the cap at 40,000.

**H166.** On the complete stack the moving-laser hazard raises genuine clears on the rows that are still open.

| | |
|---|---|
| **REF = FULL** | DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM; SHORT-143, three lineages (48500 / 48600 / 48700) |
| **ARM = FULL + LASER** | the same with contact `ltc` (M160's member: SWEPT+BODY plus the contacts of moving lasers) |
| Order of the layers | contact → LIFE5 → AIM, as in M162: the safety tests of both rules read the frames the shield plays with |

| Row | Cap | Seeds | Arms | Use |
|---|---|---|---|---|
| S6N | 40,000 | 182000–182023 | both | primary, 72 pairs |
| S6H | 40,000 | 182100–182123 | both | primary, 72 pairs |
| S5L | 30,000 | 182200–182223 | both | primary, 72 pairs |
| S6E | 40,000 | 182300–182307 | both | guard, 24 pairs |
| S6L | 40,000 | 182400–182415 | REF | capability, 48 episodes; never played before |

## Criteria (brief, verbatim in substance; fixed before any counted episode)

Value = cap if cleared else alive frames. D = ARM − REF genuine clears on the 216 primary pairs. R = mean over the three primary rows of the mean-value ratio.

- **SUPPORTED** iff D ≥ **+18** AND R ≥ **1.03** AND guard D ≥ **−3** of 24 AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal.
- **FALSIFIED** iff D ≤ **+2** or R < **1.00**. Else INDETERMINATE.
- **Separate claims, REF alone:** S6H ≥ **8 of 72** genuine clears; S6L ≥ **5 of 48** (first capability). Otherwise NOT SHOWN. House rule added here: the row's lowest-seed clear must replay digest-equal.
- **Integrity:** pairs equal up to the first changed output; more than 5 % mismatches = failure (then not SUPPORTED). M150's check on accepted death-bombs is kept.
- A row with more than 5 % of its episodes alive when cut → said next to its numbers.
- **Consequence, fixed now:** SUPPORTED → LASER joins the standard shield. Otherwise it stays off for good and SWEPT+BODY is final. Either way the stack is then fixed for SEALED-5.

**First changed output, exactly.** LIFE5 and AIM read the shield's frames too, so a pair can part although the shield's own output is the same. The ARM therefore carries one layer that measures only (`install_compare`): at every
decision it computes the move and rule Bomb that the same stack would have given with REF's frames in the same state. Its first difference is where the pair may part; REF must have played exactly that move there.

**Mechanism (report):** hits and real life losses by killer, Bombs, stock at each loss, alive when cut, frame of the clear, per-lineage clears.

**Limits (disclosed in advance).** M162 (AIM) and M155 (SWEPT+BODY) are not audited yet; both arms hold them, so the comparison stands. AIM is a Stage 6 rule found by reading the game's source. The lineages share seeds. FULL against the
stack without AIM is not tested here. LIFE5 + SWEPT+BODY + HOLD1 + AIM together are played for the first time. A 1-frame reaction is not human-like.

**Budget:** ≤ 13M decisions, hard 15M. From M155, M158 and M162 I expect about 12.5–13.5M, so the soft limit may be passed by a little; the hard stop holds. `main` = the primary rows, 16 shards of 27 episodes (18 of Stage 6, then 9 of S5L; the two
episodes of a pair go to neighbouring shards); `side` = guard + S6L, 3 shards of 32 (16 of S6E, then 16 of S6L). Jobs ≤ 330 min, ≤ 3 per spec, main first. A shard's stop is below its own worst case. **An episode cut by a shard's stop is
played later, unchanged, from what the other shards left (mode `rest`), inside the hard stop;** if that is not possible the test is INCOMPLETE. A crashed episode follows T-20261128-470 (one unchanged re-run; a second crash = not cleared;
never dropped). A runner job that fails before any episode may be relaunched unchanged, disclosed.

## Step 0 — PASS (165,288 decisions; local 2-core Intel session, pinned math env; library 2baff9b7…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- **Identities, exact on every field and record the committed episode has:** contact old + AIM = M162's S6H 48700 / 188212 (24 fields; AIM changed 103 moves there, LIFE5 208); `ltc` with HOLD1, LIFE5 and AIM off = M160 CP1's S5N 48600 /
  185113 (23 fields; 100 changed outputs, and the new comparison layer gives exactly the same 100); AIM off = M155's `body` S5N 48600 / 185111 (22 fields).
- **One pipeline per arm, S6N 48600, both on seed 187540** (not counted): FULL lost at frame 27,098, FULL + LASER cleared at 31,239, genuine; both replays digest-equal. As a pair: equal up to decision 1,417, the first changed output,
  where REF played exactly the move the comparison names. 1,457 changed outputs in all.
- **Locale:** every child and replay of both arms ran under `LANG=C.UTF-8` without Python's UTF-8 mode (`locale_env` in `checks.json`), i.e. as on a runner before the workflow fix. No child reads a text file after the simulator has started.
- **Speed:** the ARM takes 1.27 times as long per decision as REF (31.4 v 24.7 s per 1,000). With 18 Stage 6 episodes per shard I expect 2.5–4 h per job.
- **Seeds:** all six blocks free. Models = the pinned SHORT-143 files.
- One crash of my own report code after the last replay (a pinned row report needs all three lineages) was fixed; no episode was replayed or changed by it. The final computation was exercised on relabelled copies of the two pipeline episodes.

## Preregistration

Ledger event **M166 preregistration** (ID in `research/rsi/trajectory/events.jsonl`), pushed before any counted episode. **Known at that time:** lane A had published M160's CP1 result while step 0 ran (FALSIFIED, 45 v 52 of 96 at the 30k cap,
D −7). I read its headline only. Nothing here was changed because of it: rows, seeds, arms and criteria are the brief's, written before.

## Result — H166 SUPPORTED (final; review_required): 174 v 150 of 216, D +24, R 1.0577; LASER joins the standard shield

528 episodes, 13,333,498 decisions, all from the runners. `cp1.json` (recompute equal); a separate recount straight from the runner files agrees (`recount/raw_recount.py`, `.txt`). Every clear genuine; 240 of 240 pairs equal up to the
first changed output; nobody alive when cut; all six replays digest-equal.

| Row | FULL → FULL + LASER, genuine clears | Value ratio | Paired, only LASER v only FULL | By lineage 48500 / 48600 / 48700, LASER (FULL) | Real lives lost |
|---|---|---|---|---|---|
| S6N | 60 → **68** of 72 | 1.031 | 11 v 3 | 22 / 23 / 23 (16 / 22 / 22) | 166 → 123 |
| S6H | 19 → **35** of 72 | 1.142 | 26 v 10 | 7 / 14 / 14 (3 / 11 / 5) | 217 → 201 |
| S5L | 71 → 71 of 72 | 1.000 | 1 v 1 | 23 / 24 / 24 (23 / 24 / 24) | 173 → 151 |
| **Primary (216)** | **150 → 174: D +24** (bar +18) | **R 1.0577** (bar 1.03) | **38 v 14** | | 556 → 475 |
| S6E, guard | 20 → 24 of 24: **+4** (bar −3) | 1.047 | 4 v 0 | 8 / 8 / 8 (6 / 7 / 7) | 49 → 31 |

Report only: resampling the seeds gives D between +11 and +37 (95 %).

**Separate claims, FULL alone, no laser layer:** S6H **19 of 72** genuine clears (bar 8) → SUPPORTED. S6L **5 of 48** (bar 5; 1 / 3 / 1 by lineage) → SUPPORTED, **exactly at its bar**: the first clears of Stage 6 Lunatic, Wilson interval 5–22 %.

**Mechanism.** Real lives lost, by killer (laser / projectile end point / swept only):

| Row | FULL | FULL + LASER |
|---|---|---|
| S6N | 121 / 37 / 8 | 66 / 51 / 6 |
| S6H | 140 / 70 / 7 | 117 / 70 / 14 |
| S5L | 116 / 50 / 7 | 65 / 80 / 6 |

- Lasers kill less on every row. On S6N and S5L part of that comes back as end-point hits: on S5L 51 laser deaths fewer come to only 22 lives saved, because end-point deaths rise from 50 to 80. This is M160's finding on S5N again.
- **S5L cannot show a gain in clears:** FULL already clears 71 of 72. The claim rests on Stage 6, mostly on S6H.
- The shield finds "no way out" far more often with the laser hazard on Stage 6 (fallbacks per 1,000 decisions 18 → 58 on S6N, 26 → 56 on S6H).

**Against M160 (FALSIFIED at the 30k cap).** Both readings stand as preregistered. The difference is the cap: here clears on Stage 6 come at a median of about 30,600 frames, so a 30k cap removes most of them. Also different: AIM, HOLD1, LIFE5 and new seeds.

**Runs and budget, disclosed.** Main 49979899658, 49979914780, 49979929877, 49979945647, 49979960538, 49979974277; side 50003716322; rest 50096462176. The side run was first pushed as 49979990123 and cancelled by lane B before its plan job started
(nothing played), then pushed again unchanged. Four episodes were cut by shard stops (S5L FULL 48600 / 182221, S5L LASER 48700 / 182223, S6L FULL 48600 / 182414 and 182415); the preregistered `rest` run played them unchanged. Three
fan-out runs are red only for those stops. **The soft budget of 13M was passed by 0.67M:** 13,666,604 decisions in all (step 0 165,288, episodes 13,333,498, replays 167,818); the hard stop of 15M held. Before my own recount I had seen the supervisor's
(172 v 148 of 214 without the open episodes); the two agree.

**Limits.** Designed after M160's first shards had been read; new seeds. Three lineages of one policy family share the seeds. AIM is a Stage 6 rule found by reading the game's source. Reaction time of one frame. Replays and recounts of this
session used library 58ab08b7….

**Limits, added 2026-12-18 (QA-20, wording only; no rerun, no number changed).** The stack is not observation-only. AIM picks its target by an ordinary enemy's `max_hp` (≥ 20,000) and `damageable`; the moving-laser layer reads a laser's `death_time`, `timespan`, `time_shift` and `speed`, so it knows when a laser will stop growing; the telegraph fork (M121) reads `death_time` in both arms. These simulator values are neither on screen nor in the policy's input. No later snapshot is read.
