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
