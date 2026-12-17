# M165 — Let the policy make its own mistakes: own moves executed, the shield only labels (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261217-e.md`, lane B 1 (supervisor Cycle 118). LONG, run 1 of ≤ 3. Training driver `research/rsi/m165_own_moves.py`, evaluation driver
`research/rsi/m165_own_eval.py`, tests `test_m165_own_moves.py` (18). Both are thin wrappers over M163's pinned drivers (`m163_teach_both.py` 628dbdee, `m163_both_eval.py` 7f373173); nothing is edited or copied.

**Why.** When the policy plays alone it mostly ignores an escape it can see: 739 of DBT-179's 884 hits in M153 CP2 (84 %) had an S30F `override` alarm in the last 30 decisions (supervisor's count; a test here
reproduces it exactly). Since M87 the shield has *executed* its own move in every training rollout, so the policy never meets the consequence of its own ignored alarm. An alarm alone is weak evidence (about 4 % of the
onsets are followed by a hit within 30 decisions), so the aim is fewer hits, not fewer alarms.

**H165.** If the rollouts execute the policy's own move, and the shield only labels, the policy learns to dodge by itself: it is hit less and clears more **alone** than the same training with the shield's moves executed.

## Design (one factor)

| Arm | Executed and stored movement in the rollouts | Aux label on overridden decisions |
|---|---|---|
| **REF = DBS-215** (M163's ARM, run 49930529388; its matched control whatever M163's own verdict is) | the shield's move wherever it overrides | the shield's move |
| **ARM = OWN-215** | always the **sampled** move | the shield's move (unchanged) |

- **Everything else is M163's recipe byte for byte:** parent DBT-179 + Adam, indices 180–215, schedule, caps, torch seeds, rollout seeds 176000–178399 (on purpose), aux windows 172–179, death-bomb rule in the rollouts,
  swept inputs, wall mask, all loss weights.
- **The switch is one line** on top of M106's sampler: that code draws the move, asks the shield, records both and returns the shield's move; the subclass returns the drawn one. The shield is still computed at every
  decision. The move is always drawn first, so both arms see the same random stream until the first override.
- **Disclosed:** the M98 rule Bomb still fires on the predicted hit of the shield's **best** move (same trigger), which is no longer the move played.
- M106's row check compares the executed move with the shield's; here it is asked about the drawn move instead, and the shield's move is checked as the label.

**Integrity (any failure → stop, wake the supervisor).** M163's conditions on every phase, plus per phase (`own/phase<j>.json`): executed = stored = drawn move on every row; label = the shield's move on every overridden row and
the recipe's own label elsewhere; stored joint log-probability = a recomputation under the rollout policy on every row (tolerance 1e-4, M153's); phase 180 equal to M163's up to the first override (same CPU vendor only,
else reported). Open-loop audit of one phase per lineage as in M163 (183 / 187 / 188).

**Evaluation child** = M163's, unchanged (policy argmax, wall mask, no shield, no rule, swept inputs, killer record).

| | Rows and seeds (3 lineages; learned-only) | Arms played |
|---|---|---|
| **CP1** | M163's CP1: S2H 187120–187135, S3N 187320–187335, S3H 187420–187435 (cap 20,000; 144 pairs) | ARM; REF = M163 CP1's DBS-215 episodes |
| **CP2 = final** | M163's CP2: S3N 175340–175355, S3H 175360–175375, S4N 175380–175395, S4H 175400–175415 (20,000), S5E 175420–175435 (30,000) (240 pairs) | ARM; REF = M163 CP2's DBS-215 episodes |

If M163 stops before one of its checkpoints, DBS-215 (and DBT-179 on CP2) are played here, opened by a ledger event "M165 REF played here CP1 / CP2". If M163's training fails its integrity check: stop, there is no control.

## Criteria (brief, verbatim in substance; fixed before any counted phase)

Value = cap if cleared else alive frames. D = ARM − REF genuine clears. R = mean over the rows of the mean-value ratio.

- **CP1 PASS → self-continue:** D ≥ **+10** of 144 AND R ≥ **1.04** AND every clear genuine. **FALSIFIED (final):** D ≤ 0 or R < 1.00. Else stop, wake the supervisor.
- **CP2: SUPPORTED** iff D ≥ **+16** of 240 AND R ≥ **1.04** AND every clear genuine AND the lowest-seed ARM clear of each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ +2 or R < 1.00. Else INDETERMINATE.
- **Separate claim "best learned-only policy":** ARM v DBT-179 on the CP2 pairs, D ≥ +20 of 240 AND R ≥ 1.05 (every clear genuine).

**Mechanism (report):** hits per 1,000 alive decisions by killer; share of hits with an `override` alarm in the last 30 decisions (rows k − 29 … k; also at k itself, and none at all); overrides per 1,000; recall of the
death-bomb; Bombs while alive; in training: overrides, hits and the share of decisions past frames 3,000 / 6,000 of an episode, v DBS-215.

**Limits (disclosed in advance).** Designed after reading M153 CP2 and M157 CP1, on the same S2H / S3N / S3H seeds as CP1 (CP2 is clean). Without the shield's help episodes may end earlier, so the ARM may see fewer late-stage
states (a risk for S4 / S5). The change also brings more hits, hence more death-bomb examples and more respawn states, into the rollouts: the arms differ in one switch, not in one kind of experience. Three lineages share seeds.
Nothing here speaks about the full stack. Training is bit-reproducible only on the same CPU vendor. A 1-frame reaction is not human-like.

**Budget:** ≤ 13M decisions (step 0 ≤ 0.5 + training 3.3 + CP1 ≤ 2.9 + CP2 ≤ 5.3), hard 15M; CP1 and CP2 = 6 shards each, ≤ 3 jobs per spec, jobs ≤ 330 min; a shard's stop = min(its own worst case, its equal share of what is
left). A runner job that fails before any counted phase or episode may be relaunched unchanged, disclosed. Crashed episodes follow T-20261128-470.

**Fallback (brief):** FALSIFIED with fewer late states → half of the phases shielded, half not. FALSIFIED without that → the labels are too few to be learned; next lever = their weight in the aux batch.

## Step 0 — PASS (319,238 decisions: training part 280,064, evaluation part 39,174; local Intel 2-core session, pinned math env; library 156e766c…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- **Window 172–179** replayed digest-equal; inputs, masks and labels have the same sha256 as in M163's step 0.
- **(a) Switch at "execute" = M163's committed plumbing phase 3** (S2 Hard, 4,096 decisions, 48600, Intel on Intel): steps, labels, skill rows, Bomb, death-bomb, skill, swept and difficulty records and the statistics of
  all 8 updates are identical.
- **(b) Switch at "label only"** (index 180 from DBT-179, 48600, standing smoke seeds, never counted): all conditions of M163's plumbing phases hold, and on all 50,176 rows executed = stored = drawn move, label = the
  shield's move on every overridden row (1,195 and 1,502) and the recipe's own label elsewhere. Largest difference of a stored joint log-probability from its recomputation: 1.5e-5 (tolerance 1e-4). All 27 death-bomb
  requests were accepted. M98's requests (5 and 2) act on the swept frame. Equal to the "execute" run up to the first override (decision 524 on S3H, which lies after the first PPO update, and 160 on S5N), where the state, the
  drawn move, the shield's row and the label are the same and only the executed move differs.
- **(c) Report, no gate:**

  | 25,088 decisions each | Overrides per 1,000 alive | Hits | Death-bombs | Decisions past frame 3,000 / 6,000 | Episode lengths |
  |---|---|---|---|---|---|
  | S3 Hard, own moves | 48.7 | **22** | 14 | 64 % / 28 % | 8,991 / 9,347 / 6,750 (cut) |
  | S3 Hard, shield's moves (M163's plumbing phase 2) | 76.3 | **0** | 0 | 64 % / 32 % | 10,000 / 10,000 / 5,088 (cut) |
  | S5 Normal, own moves | 60.4 | **18** | 13 | 64 % / 32 % | 10,000 / 10,000 / 5,088 (cut) |
  | S5 Normal, shield's moves | 70.9 | **2** | 1 | 64 % / 32 % | 10,000 / 10,000 / 5,088 (cut) |

  The policy now meets its own mistakes, with many more death-bomb examples. Hardly any late states are lost here, because lives and death-bombs carry the player on; one lineage, one start index, two stages.
- **(d) Evaluation child:** through this driver it reproduces M163's committed swept pipeline (S4H 178896, 9,994 decisions) on report, every row and the whole record. One pipeline on S5E 187530 (cap 30,000, 14,590 decisions, not
  cleared): inputs = the independent recomputation on every decision, replay digest-equal. Seed scan 187530–187539: free.

## Preregistration

Ledger event **M165 preregistration** (ID in `research/rsi/trajectory/events.jsonl`), pushed before any counted phase. No M163 evaluation episode existed in the repository at that point (its training was still queued), and none
was read.
