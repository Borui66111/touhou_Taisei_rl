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
