# M157 — Train with the game's own contact test in the policy's inputs (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261216-h.md`, lane B 1 (supervisor Cycle 112). LONG, run 1 of ≤ 3 (≤ 3 days). Wrapper + training driver
`research/rsi/m157_swept_inputs.py` (over the pinned `m149_long_scale.py` dd48799c and `tti_fork_swept.py` 1cef4bff), evaluation driver
`research/rsi/m157_swept_eval.py` (M153's pinned learned-only child, 1ac35853), tests `test_m157_swept_inputs.py` (19).

**Why.** M155's step 0 showed that 53 of 60 projectile hits are invisible to the old contact test, because it looks only at each frame's end point while
the game tests the whole segment between two frames. The same wrong test feeds the policy: its 18 time-to-impact inputs also drive the shield, the
override labels and the Bomb rule in the training rollouts. So the recipe has been teaching "safe" for most moves that end in a projectile hit.

**H157.** The M149 recipe with the swept contact test in the 18 time-to-impact inputs (and through them in the rollout shield, its labels and the Bomb
rule) gives a policy that is hit less and clears more **alone** than the same training with the old test.

## Design

| Arm | Model | Inputs (training and test) |
|---|---|---|
| **CTRL** | SCALE-179 (M149 segment 1, committed: 9fba8f17… / 4eae00b7… / eb253291…) | old |
| **ARM = SWT-179** | SHORT-143 → indices 144–179, three lineages; M149 segment 1 byte for byte (schedule, caps, torch seeds, **the same rollout seeds 176000–178399 on purpose**) | swept |
| **ZERO** (no training, report only) | SCALE-179 | swept |

**The one change.** `e23_tskill3_aux.install_tskill3` takes every input block from `t3.tskill3_block(snapshot)`. That name is rebound in the child process
to a wrapper that runs the pinned v1 block code with its single `first_hit_frames` call answered by the union of
- projectiles: `tti_fork_swept.swept_hits` on v1's own position model (exported velocity; t = 0 is the current snapshot), and
- lasers: v1's own code on v1's own segments.

So only entries 6–23 of the block (x[552:570]) can differ. Not included: fork2 and telegraph models, enemy bodies, any margin. `obs_tskill3.py` is not edited.
The same wrapper runs in the rollouts, the window replay and the evaluation child. Network, teachers' labels (v3.1 / v3-m3) and everything else stay.

**Aux windows 136–143:** the committed replay runs through the same wrapper, so the stored inputs become swept; actions, state digests and committed labels
stay. **These eight phases therefore carry the old shield's labels.**

**Integrity (any failure → stop this task).** M149's conditions per phase (manifest, window, parent, schedule, caps, lengths, seeds, model sha, labels = Bombs
the game accepted). On every phase: stored inputs = the wrapper's frames on every row, and the shield's row reads exactly them. Phase 144 equals CTRL's up to
the first decision whose inputs differ, on the same CPU vendor only (else reported). Because the first PPO update already uses the swept aux window, this
comparison also ends at the first update (decision 512). One trained phase per lineage, fixed here (48500: 147 = S3L, 48600: 151 = S5N, 48700: 152 = S4L), is
re-simulated open loop: digest-equal, stored inputs = the swept values = an independent recomputation (`brute_first`, which shares no code with the wrapper).

**Evaluation child** = M153's learned-only child: policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule, cap
20,000. One read-only layer is added: the killer of every hit, by M155's measurement (pinned `m155_contact_check.py`). An episode of a swept arm is refused
unless the wrapper answered every decision.

**Seeds.** Paired with M153 on purpose, no new evaluation seed: CP1 = S1H 187000–187007, S2H 187100–187107, S3E 187200–187207, S3N 187300–187307, S3H
187400–187407; CP2 = 187020–187035, 187120–187135, 187220–187235, 187320–187335, 187420–187435. New: pipelines 187500–187504 (block 187500–187509 scanned free).
No dev seed, no sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted phase or episode, and before any M153 CP1 outcome was read)

Value = cap if cleared else alive frames. D = arm − CTRL genuine clears. R = mean over the rows of the mean-value ratio.

**CP1** (learned-only; 5 rows × 8 seeds × 3 lineages = 120 pairs per arm). CTRL = the episodes M153's CP1 plays anyway; if M153 stops before CP1, CTRL is played here.
- **ARM PASS → self-continue:** D ≥ **+12** AND R ≥ **1.08** AND every clear genuine. **FALSIFIED (final):** D ≤ **+2** OR R < **1.02**. Anything else, or an
  integrity failure → stop this task, say so in the END.
- **ZERO** is report only. If it meets the ARM bars by itself, that is said first; the supervisor then decides on a separate test.

**CP2 = final** (240 pairs; CTRL from M153 if it has played them, else here). **SUPPORTED** iff D ≥ **+24** AND R ≥ **1.08** AND every clear genuine AND the
lowest-seed ARM clear of each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ +5 OR R < 1.02. Else INDETERMINATE. Row claims (separate): D ≥ +10 % of
the row's pairs AND ratio ≥ 1.03. An in-stack test needs the supervisor's amendment; no driver for it exists.

**Mechanism check (report):** hits per episode by killer (end point / swept only / body / laser); shield overrides per 1,000 alive rollout decisions next to M149;
entropy and value loss next to M149; per-lineage clears. CTRL's committed episodes carry no killer record, so its killers come from digest-equal open-loop replays
of the first two CP1 seeds of every row and lineage (30 episodes), compared with the same subset of the other arms.

**Limits (disclosed in advance).** The change reaches inputs, rollout shield, labels and Bomb rule together, so only their sum is tested. The parent learned with
the old inputs. The aux window carries old labels. Lineages share seeds. M153 tests another change against the same control; a combination needs its own run. The
recent phases hold no Stage 1 and no Easy or Normal Stage 3, so S1H, S3E and S3N measure transfer. The swept test sees no enemy bodies and keeps v1's static lasers.
Runner CPUs differ; training is bit-reproducible only on the same CPU vendor.

**Budget:** ≤ 15M decisions (step 0 ≤ 0.7 + training 3.3 + CP1 ≈ 2.6 + CP2 ≈ 7.5), hard 18M; a shard's stop = min(its own worst case, its equal share of what is
left). Jobs ≤ 330 min, ≤ 3 jobs per spec. An episode cut by a stop makes the checkpoint INCOMPLETE. A runner job that fails before any counted phase or episode may
be relaunched unchanged, disclosed. A crashed episode follows T-20261128-470 (one unchanged re-run; a second crash = not cleared; never dropped).

**Fallback:** FALSIFIED with a passed mechanism gate → the policy alone cannot use the better warning at this budget; the swept test then stays a shield matter (M155).

## Step 0 — PASS (323,001 decisions ≤ 700,000; local Intel 2-core session, pinned math env; library 7dfb37cb…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- **(a) Identity, wrapper off** (48600, index 144; committed phase made on an Intel runner, replayed here on Intel = like for like): steps, labels, skill rows, Bomb record and
  all 49 updates' statistics identical to M149's. Its aux window is the OLD input set stored by the same window replay, so that replay stores the old inputs correctly too.
- **(b) Wrapper on.** Unit tests: never later than the old value, equal for bullets that do not move relative to the player, laser part bit-identical, every other entry unchanged.
  Smoke phase (S3 Hard, standing smoke seeds, 2,048 decisions, never counted): the stored x[552:570] equals the independent recomputation and the wrapper's frames on all 2,048
  rows; all 2,048 shield rows read exactly these values. 681 decisions had at least one changed input.
- **(c) Mechanism gate PASS** (window replay 136–143 of 48600, digest-equal, both tests on every row; killers by M155's measurement). 47 hits:
  35 by a projectile, **all 35 of them swept only**, 8 laser, 4 body. Share of the projectile hits predicted for the executed action (M155's convention: at decision k − d + 1, first
  hit frame ≤ d + 2):

  | Decisions before the hit | old | swept |
  |---|---|---|
  | **1 (gate: swept ≥ 2 × old and ≥ 40 %)** | 0 / 35 | **35 / 35** |
  | 5 | 0 / 35 | 5 / 35 |
  | 15 | 0 / 35 | 0 / 35 |

  Inputs changed: 332 of the 18,000 per 1,000 alive decisions; 258 of 1,000 alive decisions have at least one changed input; none moved later.
  **Read it with care:** these rollouts were played with the old shield, which already dodged what the old test could see, so 0 of 35 is partly by selection. And the warning is short:
  five decisions before the hit only 5 of 35 are predicted for the executed action.
- **(d) Evaluation child:** wrapper off = M106's committed learned-only episode (48600 index 80, S3E 136800) exactly (report, every decision row), with the killer layer on.
  SHORT-143 (48600) with swept inputs played one pipeline seed per row (187500–187504): inputs equal to the independent recomputation on every decision (43,457 blocks), replays
  digest-equal 5/5.
- **Seen in these pipelines, disclosed before training:** when the policy plays alone, most of its hits were visible to the old test as well. With swept inputs 9 of the 14 pipeline hits are
  end-point hits, 3 laser, 2 body and none swept only; with the old inputs all 3 hits of the identity episode (S3 Easy) are end-point hits. So in learned-only play the policy often does not use a
  warning it already has, and the effect may be smaller than the gate suggests. Six episodes say little; CP1 decides. Nothing is changed.
- **Speed:** 2.8 ms per input block against 6.9 ms with the old test, so the training jobs should be faster than M149's (163–254 min); no split needed.
- A first sanity run of the wrapper (1,235 decisions, random actions on smoke seed 47901) is counted above.

## Preregistration

Ledger event **M157 preregistration** (ID in `research/rsi/trajectory/events.jsonl`), pushed before any counted phase or episode and before any M153 CP1 episode existed.

## ZERO (report only; read after M153 CP1, before any ARM episode exists)

SCALE-179's weights with swept inputs, no training (run 49826962702, 3 shards; 120 episodes rc 0; 1,320,685 decisions) v CTRL = SCALE-179 with the old inputs (M153 CP1).

| Row (24 pairs) | CTRL → ZERO, genuine clears | Value ratio |
|---|---|---|
| S1H | 18 → 21 | 1.102 |
| S2H | 4 → 7 | 1.201 |
| S3E | 12 → 11 | 0.961 |
| S3N | 8 → 10 | 1.124 |
| S3H | 0 → 1 | 1.187 |
| **All (120)** | 42 → 50: D +8 | R 1.1151 |

- **ZERO does not meet the ARM bars by itself** (D +12 and R 1.08 are both needed; D is +8). Seed-paired 26 v 18. All clears genuine; `recompute` equal; a separate raw recount agrees.
- **Killers on the matched subset** (30 episodes each: the first two seeds per row and lineage; CTRL's from digest-equal replays), hits CTRL / ZERO: swept only **17 / 2**, end point 48 / 56, laser 4 / 9,
  body 6 / 5. So the policy does use the new warning without training, but most hits are end-point hits that it could already see. 30 episodes; a description, not a test.

## Training (run 2 of ≤ 3) — integrity PASS (run 49826927734; 3/3 chains 144–179 complete, rc 0, 199 / 179 / 159 min for 48500 / 48600 / 48700; 3,311,616 decisions)

Read before any ARM episode existed. `train/train.json`, `train/DATASET_CARD.json`, `train/audit/`.

- **Integrity:** M149's conditions hold on all 108 phases (manifest, window, parent, schedule, caps, lengths, seeds, labels, model sha); the stored inputs equal the swept frames on every row and the shield read the
  same frames (0 mismatches). Phase 144 equals CTRL's up to the first decision whose inputs differ (decision 99) in all three lineages, each on the same CPU vendor as its control. M111's stricter
  label report is false for 48600 and 48700, as in M143, M146 and M149 (labels on not-alive states; M143's Amendment A condition is the one used).
- **Audit:** one trained phase per lineage re-simulated (48500 phase 147, 48600 151, 48700 152; 75,264 decisions): digest-equal, stored inputs = replayed inputs = the independent recomputation on every row.
- **In the rollouts (policy + shield + M98 rule) hits fall by about two thirds**, from the first phases on (ARM / CTRL, hits per 10,000 alive decisions):

  | Phases | 48500 | 48600 | 48700 |
  |---|---|---|---|
  | 144–155 | 0.94 / 2.33 | 0.90 / 2.74 | 0.87 / 2.60 |
  | 156–167 | 0.80 / 2.81 | 0.87 / 3.61 | 0.80 / 2.60 |
  | 168–179 | 0.94 / 2.53 | 0.84 / 3.05 | 0.80 / 2.67 |

  It does not grow over the phases, so it comes from the shield's better contact test (as in M155), not from learning. CP1 plays without the shield.
- **Learning statistics** stay near CTRL's: entropy 0.96–0.97 v 0.93–0.96, value loss 0.10–0.11 v 0.13–0.14, explained variance 0.69 v 0.62–0.68 (phases 168–179). Rule Bombs per phase 6.0 v 4.0.

## CP1 (run 3 of ≤ 3) — ARM PASS, unambiguous → CP2 launched

SWT-179 (trained 144–179 with swept inputs) v CTRL = SCALE-179 (M153 CP1's episodes), learned-only, 120 pairs. Run 49888438383, 3 shards rc 0, 1,513,922 decisions. `cp1.json`; `recompute` equal; a separate recount
straight from the episode files agrees; every clear genuine.

| Row (24 pairs) | CTRL → ARM, genuine clears | Value ratio | ZERO (no training) | ARM per lineage 48500 / 48600 / 48700 (CTRL) |
|---|---|---|---|---|
| S1H | 18 → **23** | 1.157 | 21 | 7 / 8 / 8 (7 / 6 / 5) |
| S2H | 4 → **13** | 1.471 | 7 | 4 / 4 / 5 (0 / 0 / 4) |
| S3E | 12 → **21** | 1.297 | 11 | 7 / 7 / 7 (3 / 6 / 3) |
| S3N | 8 → 11 | 1.285 | 10 | 3 / 5 / 3 (2 / 2 / 4) |
| S3H | 0 → 0 | 1.431 | 1 | 0 / 0 / 0 (0 / 0 / 0) |
| **All (120)** | **42 → 68: D +26** (bar +12) | **R 1.3283** (bar 1.08) | 50 | |

- Seed-paired 35 v 9. All three lineages gain.
- **Training matters, not only the input:** ARM v ZERO (same inputs, no training) is 68 v 50, R 1.195 (report only).
- **Where it comes from (description):** lost lives 288 → 245. On the matched subset of 30 episodes swept-only hits fall 17 → 4 and end-point hits 48 → 44, but laser hits rise 4 → 14 and body hits 6 → 8. The policy also
  uses more Bombs while alive on every row (S3N 3.3 → 4.6 per episode). So the gain is not only dodging.

## CP2 (final) — H157 SUPPORTED: 139 v 88 of 240, D +51, R 1.3029

SWT-179 v CTRL = SCALE-179 (M153 CP2's episodes), learned-only (no shield, no rule), 240 pairs on seeds not used at CP1. Runs 49933618690 / 49933644238, 6 shards rc 0, 3,012,505 decisions, 0 cut. `cp2.json`;
`recompute` equal; a separate recount straight from the runner files agrees; every clear genuine; the lowest-seed clear of each row with a clear replays digest-equal (4 of 4, 59,757 decisions).

| Row (48 pairs) | CTRL → ARM, genuine clears | Value ratio | Paired, only ARM v only CTRL | ARM per lineage 48500 / 48600 / 48700 (CTRL) | Row claim |
|---|---|---|---|---|---|
| S1H | 42 → **47** | 1.069 | 5 v 0 | 16 / 16 / 15 (14 / 15 / 13) | holds (D +5, bar 4.8) |
| S2H | 5 → **30** | 1.722 | 25 v 0 | 8 / 12 / 10 (1 / 1 / 3) | holds |
| S3E | 28 → **40** | 1.177 | 15 v 3 | 13 / 14 / 13 (12 / 6 / 10) | holds |
| S3N | 13 → **22** | 1.350 | 15 v 6 | 8 / 9 / 5 (6 / 1 / 6) | holds |
| S3H | 0 → 0 | 1.197 | 0 v 0 | 0 / 0 / 0 | not shown |
| **All (240)** | **88 → 139: D +51** (bar +24) | **R 1.3029** (bar 1.08) | **60 v 9** | | |

- **Not the best policy alone:** on the same seeds DBT-179 (M153, death-bomb learned) clears 176 of 240. SWT-179 hardly death-bombs (recall 0.00 to 0.23 per row): 328 of its 483 lost lives came
  with a Bomb in stock.
  M163 trains both skills together.
- **S3H stays at 0 of 48.** Half of the gain (25 of 51) is on one row, S2H.
- CP1's reading holds here too: training with the input helps beyond dodging; Bombs while alive rise (S2H 1.8 → 2.4 per episode).
- **Limits.** CTRL's outcomes were known before the ARM was read. Three lineages share 16 seeds per row. CTRL's killers are not logged at CP2. No shield: says nothing about the stack.
