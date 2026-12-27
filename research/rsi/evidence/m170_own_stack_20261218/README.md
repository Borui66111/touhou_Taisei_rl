# M170 — The best policy alone as the base of the final stack (lane B, single run, eval only)

Brief `claude/taisei-rsi-worker-brief-20261218-b.md`, lane B 2 (supervisor Cycle 123). Driver `research/rsi/m170_own_stack.py`, tests `test_m170_own_stack.py`. A thin wrapper over M166's pinned driver: same layers, same installer,
no new rule.

**H170.** With OWN-215 instead of SHORT-143 under the final stack, Stage 6 Hard and Lunatic are cleared more often.

**Why again.** DBT-179, an earlier retrained policy, changed nothing under the stack (100 v 99 of 144, M153), but on S3L / S4L / S5N, not on Stage 6. OWN-215 is the first policy trained on its own moves. The supervisor put the chance at
about one in four.

| | |
|---|---|
| **REF** | SHORT-143 in FULL + LASER (DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM + moving lasers), as in M166 |
| **ARM** | OWN-215 in the same stack, with the swept inputs it was trained with and its own Bomb head |

These are two agents, not one factor: policy, inputs and Bomb head change together.

| Row | Cap | Seeds | Played here | Pairs |
|---|---|---|---|---|
| S6H | 40,000 | 182100–182123 (M166's, on purpose) | ARM; REF = M166's committed LASER games, 35 of 72, **known** | 72 |
| S6L | 40,000 | 182400–182415 (M166's, on purpose) | both; M166 played only FULL there (5 of 48, known) | 48 |

## Criteria (brief; fixed before any counted game)

Value = cap if cleared, else alive frames. D = ARM − REF genuine clears of 120. R = mean over the two rows of the mean-value ratio.

- **SUPPORTED** iff D ≥ **+12** and R ≥ **1.04** and every clear genuine and the lowest-seed ARM clear of each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ **0** or R < **1.00**. Else INDETERMINATE.
- SUPPORTED makes OWN-215 a **candidate** only; it joins after a fresh-seed test with S5L, S6N and S5H as guards.
- **Separate claim, REF alone:** SHORT-143 + FULL + LASER clears S6L in ≥ **8 of 48** (every clear genuine; the row's lowest-seed clear replays digest-equal).
- **Report:** lives lost, hits by killer and shield state, shield overrides per 1,000 decisions, alive when cut, clears per lineage, seed-resampled interval of D.

**Budget:** ≤ 5M decisions, hard 6M. 9 shards, S6L first, jobs ≤ 330 min, ≤ 3 per spec. An episode cut by a shard's stop is played later, unchanged (mode `rest`), inside the hard stop; otherwise INCOMPLETE. A crashed episode follows
T-20261128-470 (one unchanged re-run; a second crash = not cleared; never dropped).

**Limits, known in advance.** The seeds are not fresh and the S6H reference is known, so a gain here needs the follow-up test. Three lineages share the seeds. The stack is not observation-only: AIM reads an enemy's `max_hp` and
`damageable`, the laser layers read `death_time`, `timespan`, `time_shift` and `speed` from the simulator (QA-20). Reaction time of one frame.

## Step 0 — PASS on the third start (100,268 decisions; `checks/checks.json`; library 98919e38…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; local 2-core Intel session, pinned math env, LANG=C.UTF-8)

- **The driver is M166's stack:** SHORT-143 through it = M166's committed LASER episode S6H 48500 / 182123 (22,881 decisions, Intel-made) on all 26 compared fields and records. Every layer acts there (LIFE5 22 moves, AIM 174, lasers 923).
- **OWN-215 reads its own inputs in the stack:** pipeline S6H 48600 / 187552 (not counted), played in the stack and by the policy alone: every input vector and movement logit is equal bit for bit up to and including decision 198, the first
  at which the stack played another move; the inputs part one decision later. The swept inputs equal M157's independent recomputation on all 30,982 observations.
- That pipeline game was cleared (frame 30,981, 3 lives lost), genuine, and its replay is digest-equal. One game of the strongest Stage 6 lineage is not a rate.
- **Two failed starts, both faults of my wrapper, no counted game:** (1) the swept-input record wrapped the game class before the recipe's own patch, which refuses that (0 decisions). (2) M121's guard stopped the game at decision 340: every
  10th observation it recomputes the policy's 18 first-hit frames with the **old** contact test and compares them with the input, and OWN-215's input holds the swept ones. For this arm the recomputation now is M157's independent one for the
  swept test (`swept_sync_check`), so the guard still checks every 10th input. The shield's own frames are not touched. SHORT-143 keeps M121's check unchanged. Some hundred decisions of that stopped game are not in the count above.
- In the ARM, the `v1_*` counters of M121's record therefore describe the swept inputs.

## Preregistration

Ledger event **M170 preregistration**, pushed before any counted game. Nothing in the criteria above changed since they were committed @ 0af3d968. At that time M169's CP1 was playing and unread.

## Result — H170 SUPPORTED (review_required): OWN-215 under the final stack clears Stage 6 more often → a CANDIDATE, not yet part of the stack

168 games played here (9 of 9 shards, rc 0, AMD and Intel runners, longest job 213 min), 4,649,225 decisions; no game cut, nobody alive at the cap, every clear genuine, every requested death-bomb accepted, no life lost with a Bomb in stock.
No `rest` run was needed (0 missing episodes). `cp1.json` (collect), `recompute` reproduces it; the separate recount straight from the runner files (`recount/raw_recount.py`, written before any game was read @ 037e7bf4) agrees on every
number (`recount/recount.txt`). Replays of the lowest-seed clear of each played row, digest-equal: OWN S6H 48600 / 182100 (30,299 steps), OWN S6L 48600 / 182400 (29,900), REF S6L 48700 / 182401 (28,985); 89,184 decisions.

| 120 pairs | REF = SHORT-143 + FULL + LASER | ARM = OWN-215 + FULL + LASER | D | Mean-value ratio | Paired (ARM only v REF only) |
|---|---|---|---|---|---|
| S6H, 72 (REF = M166's committed LASER games) | 35 | **46** | +11 | 1.0927 | 23 v 12 |
| S6L, 48 (both played here) | 13 | **25** | +12 | 1.2025 | 18 v 6 |
| **All** | 48 | **71** | **+23** (bar +12) | **R = 1.1476** (bar 1.04) | 41 v 18 |

- **SUPPORTED** by every preregistered condition: D +23 ≥ +12, R 1.148 ≥ 1.04, all clears genuine, the lowest-seed ARM clear of each row replays. Report only: D seed-cluster bootstrap 95 % [+9, +37].
- **Separate claim, REF alone on S6L: 13 of 48 ≥ 8 → SUPPORTED** (Wilson 95 % 0.17–0.41; FULL alone had 5 of 48 in M166).
- By lineage (48500 / 48600 / 48700), ARM v REF: S6H 11 / 22 / 13 v 7 / 14 / 14; S6L 6 / 14 / 5 v 5 / 3 / 5. **The gain is carried mostly by 48600** (+8 and +11); 48700 loses 1 on S6H, 48500 gains 4 and 1.

| Report | S6H ARM | S6H REF | S6L ARM | S6L REF |
|---|---|---|---|---|
| Hits (hits per 1,000 alive decisions) | 407 (0.196) | 424 (0.215) | 352 (0.262) | 321 (0.270) |
| Real life losses / hits saved by a Bomb | 191 / 216 | 201 / 223 | 167 / 185 | 157 / 164 |
| Death-bombs (requested = accepted) | 57 | 162 | 36 | 82 |
| Shield overrides per 1,000 decisions | 128.6 | 140.7 | 139.7 | 148.9 |
| Bombs used | 2,139 | 2,006 | 2,271 | 1,815 |

**Reading.** OWN-215 is hit a little less per alive decision and needs 6–9 % fewer shield overrides; it survives longer, so on S6L it is hit and loses lives a little more often in total but clears about twice as often. It asks for far fewer
death-bombs (93 v 244) and uses more Bombs in total (48700 on S6L: 1,180 v 805). Why it clears more is not separated here: the policy, its swept inputs and its own Bomb head change together (two agents, not one factor).

**Limits.** S6H's REF games are M166's, whose result (35 of 72) was known when this task was written; S6L's REF was played here. Three lineages share the seeds; the seeds are M166's, not fresh. Per the brief, SUPPORTED makes OWN-215
a **candidate** only: it joins the stack after a fresh-seed test with S5L, S6N and S5H as guards. The stack reads simulator values that are neither on screen nor in the policy's input (QA-20: AIM `max_hp`, `damageable`; the laser layers
`death_time`, `timespan`, `time_shift`, `speed`). One-frame reaction. Budget: 100,268 (step 0) + 4,649,225 (games) + 89,184 (replays) = 4,838,677 of 5M (hard 6M).
