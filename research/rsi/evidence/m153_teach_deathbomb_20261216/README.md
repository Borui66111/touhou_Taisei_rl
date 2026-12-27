# M153 — Teach the death-bomb to the policy itself (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261216-f.md`, lane B 1 (supervisor Cycle 110). LONG, run 1 of ≤ 3 (≤ 3 days). Training driver
`research/rsi/m153_teach_deathbomb.py` (thin wrapper over the pinned `m149_long_scale.py` dd48799c; the rule's source is the pinned
`m150_death_bomb.py` 3cf50043), evaluation driver `research/rsi/m153_learned_eval.py` (M111's learned-only child), tests
`test_m153_teach_deathbomb.py` (17).

**Why.** M150's death-bomb is a rule bolted on at test time. The training recipe teaches the opposite: at a decision right after a hit with a
Bomb in stock, the skill label is the executed skill, which is almost always "no Bomb". The state is easy to recognise (the player's own alive
flag and death timer are inputs), so a policy should learn it quickly. This is the project's goal (a learned skill).

**H153.** The M149 recipe with the DB rule active in the rollouts, and its Bombs as skill labels, gives a policy that survives and clears more
**alone** (no shield, no rule at test time) than the same training without it.

## Design

| Arm | Model | Training |
|---|---|---|
| **ARM = DBT-179** | SHORT-143 → indices 144–179, three lineages | M149 segment 1 byte for byte (schedule, caps, v1 fork in the rollouts, torch seeds, **the same rollout seeds 176000–178399 on purpose**) + ONE change: `db_rule` also requests a Bomb in the rollouts |
| **CTRL = SCALE-179** | M149's committed segment-1 models 9fba8f17… / 4eae00b7… / eb253291… | none (no new training) |

**The change.** At a rollout decision where the player is not alive, the death timer is > 0, the native skill mask allows a Bomb and no Bomb is
pending, a Bomb is requested. It enters the same request list as the M98 rule's Bombs, so the recipe treats it identically: executed skill 1,
stored with its log-probability under the policy's masked skill distribution, aux skill label 1 (oversampled like every label 1). The rule
reads the agent's own observation; nothing is privileged.

**Integrity (any failure → stop, wake the supervisor).** M149's conditions (manifest, window, parent, schedule, caps, lengths, seeds, model sha,
labels = Bombs the game accepted), plus per phase: the requests are exactly the window decisions the rule selects; every one is a label 1 and a
Bomb the game accepted with the player alive afterwards and no death counted; the stored log-probability equals an independent recomputation for
the executed skill (≤ 1e-4). Plus, on the same CPU vendor only: phase 144's rollout equals CTRL's up to the first DB request (otherwise
reported).

**Evaluation child** = M111's validation child: policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no
rule, cap 20,000. Two read-only layers are added (M97's native observer for the genuine-clear flags; a recorder of hits and death-window
decisions).

**Seeds (new; block 187000–187499 scanned free).**

| Row | CP1 (8) | CP2 primary (16) |
|---|---|---|
| S1H | 187000–187007 | 187020–187035 |
| S2H | 187100–187107 | 187120–187135 |
| S3E | 187200–187207 | 187220–187235 |
| S3N | 187300–187307 | 187320–187335 |
| S3H | 187400–187407 | 187420–187435 |

Pipelines 187990–187994. CP2 secondary: the committed M150 DB seeds S3L 180200–180215, S4L 175200–175215, S5N 185100–185115 (paired on purpose).
No dev seed, no sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted phase)

Value = cap if cleared else alive frames; 20k cap. D = ARM − CTRL genuine clears. R = mean over the rows of the mean-value ratio. **Recall** =
share of hits with a Bomb allowed in the death window at which the policy's own Bomb is accepted in the window.

**CP1** (learned-only; 5 rows × 8 seeds × 3 lineages = 120 pairs, both arms).
- **PASS → self-continue:** D ≥ **+12** AND R ≥ **1.08** AND every clear genuine.
- **FALSIFIED (final):** D ≤ +2 OR R < 1.02. Anything else → stop this task, say so in the END.
- If ARM's recall is below 0.5, that is said first: the skill was then not learned, and the next step is the label weight, not the idea.

**CP2 = final.**
- **Primary** (learned-only, new seeds, both arms, 240 pairs): **SUPPORTED** iff D ≥ **+24** AND R ≥ **1.08** AND every clear genuine AND the
  lowest-seed ARM clear of each row with a clear replays digest-equal. **FALSIFIED** iff D ≤ +5 OR R < 1.02. Else INDETERMINATE. Row claims
  (separate): D ≥ +10 % of the row's pairs AND ratio ≥ 1.03.
- **Secondary** (DBT-179 in M150's DB stack, ARM plays only; REF = the committed M150 DB episodes of SHORT-143; 144 pairs): "candidate for the
  stack" iff D ≥ **+10** AND R ≥ **1.03**; it would still need fresh seeds. D ≤ −10 → the stack keeps SHORT-143. Its runner is a thin
  rebinding of the pinned M150 child and is written when CP2 opens; its rule, rows and seeds are fixed here.

**Mechanism check (report):** recall per lineage; P(Bomb) of the skill head at window states over the phases; Bombs per episode while alive v in
the window; hits and real life losses per episode, with and without stock; entropy and value loss next to M149 segment 1.

**Limits (disclosed in advance).** H153 was formed after M150. The recent phases (from 108 on) hold no Stage 1 and no Easy or Normal Stage 3, so
S1H, S3E and S3N measure transfer. CTRL and ARM share rollout seeds by design. Three lineages share the evaluation seeds. A 1-frame reaction is
not human-like. Runner CPUs differ between jobs; training is bit-reproducible only on the same CPU vendor. M149 CP1's verdict does not matter for
this comparison.

**Budget:** ≤ 17M decisions (step 0 ≤ 0.7 + training 3.3 + CP1 ≈ 2.6 + CP2 ≈ 7.5), hard 20M; a shard's stop = min(its own worst case, its equal
share of what is left). Jobs ≤ 330 min. An episode cut by a stop makes the checkpoint INCOMPLETE. A runner job that fails before any counted
phase / episode may be relaunched unchanged, disclosed. A crashed episode follows T-20261128-470 (one unchanged re-run; a second crash = not
cleared; never dropped).

**Fallback:** FALSIFIED with recall ≥ 0.8 → lives are not what limits the policy alone; then fewer hits is the only lever.

## Step 0 — PASS (359,788 decisions ≤ 700,000; local Intel 2-core session, pinned math env; library 5889c289…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- **(a) Identity, rule off** (48600, index 144; committed phase made on an Intel runner, replayed here on Intel = like for like): steps, labels, skill
  rows, Bomb record and all 49 updates' statistics identical to M149's. The window 136–143 is digest-equal. So the new layer changes nothing when off.
- **(b) Plumbing, rule on** (S3 Hard, standing smoke seeds 47900+, 16,384 decisions, never counted): 7 hits, 4 with a Bomb allowed → **4 death-bombs requested,
  4 accepted**, no death counted. 8 labels = 8 confirmed Bombs (4 from the M98 rule, 4 from the new one). The stored log-probability equals the recomputed one for the
  executed Bomb (largest difference 4e-6).
- **(c) Evaluation child:** M106's committed learned-only episode (48600 index 80, S3E 136800) is reproduced exactly (report, every decision row). SHORT-143 (48600) played one
  pipeline seed per row; replays digest-equal 5/5. S3E was cleared without a hit; on the other rows the policy used **0 of 11** chances to death-bomb.
- **(d) How the recipe labels the window** (M149 segment 1, `checks/label_reading.json`): **8,580 of 8,581** window states where a Bomb was allowed carry the label "no Bomb"
  (99.99 %), and 716 of 737 training hits came with a Bomb in stock. The supervisor's reading holds.
- **Seed scan:** 187000–187499 and 187990–187999 free. The first scan wrongly included 187980–187983, which are M154's pipeline seeds (brief); the block was corrected to
  the brief's and only the scan repeated (`first_seed_scan` in `checks/eval/checks.json`). The correction touches no episode code.

**A risk seen in step 0, disclosed before training:** the parent's skill head is extremely sure of "no Bomb" in the window (P(Bomb) 5e-14 to 5e-9 in the smoke phase), so the first
executed death-bombs are stored with log-probabilities of −20 to −31. PPO's ratio for those few samples can become very large once the label loss raises P(Bomb). The same happened for
the M98 rule's Bombs in M106 and the chain stayed healthy; nothing is changed here (one factor), but entropy, value loss and gradient norms of the first phases will be reported next to
M149's.

## Preregistration

Ledger event **M153 preregistration** (ID in `research/rsi/trajectory/events.jsonl`), pushed before any counted phase or episode.

## Training (run 2 of ≤ 3) — integrity PASS (run 49784590381; 3/3 chains 144–179 complete, rc 0, 192 / 190 / 185 min for 48500 / 48600 / 48700; 3,311,616 decisions)

Read before any CP1 episode existed. `train/train.json`, `train/DATASET_CARD.json`.

- **Integrity:** manifests, windows, parents, schedule, caps, lengths, seeds, labels = confirmed Bombs, model shas ok on all 108 phases. 507 death-bombs requested, **507 accepted**; the stored
  log-probability equals the recomputed one (largest difference 6e-6). Phase 144 equals CTRL's up to the first death-bomb request in **all three** lineages (48600 on the same CPU vendor = the
  preregistered check; 48500 and 48700 across vendors, reported). M111's stricter report check is false, as expected: death-bombs are labels on not-alive states (Amendment A condition used).
- **The skill is learned in the rollouts.** P(Bomb) of the policy's own skill head at window states with a Bomb allowed, by phase group:

  | Phases | 48500 | 48600 | 48700 |
  |---|---|---|---|
  | 144 (first) | 0.000 | 0.000 | 0.000 |
  | 144–149 | 0.23 | 0.38 | 0.36 |
  | 150–155 | 0.78 | 0.76 | 0.72 |
  | 156–167 | 0.94 | 0.90 | 0.87 |
  | 168–179 | 0.95 | 0.89 | 0.93 |

- **The disclosed risk did not show.** Over phases 144–149 (ARM / M149): entropy 0.976 / 0.962, 0.947 / 0.962, 0.944 / 0.958; value loss 0.120 / 0.136, 0.134 / 0.138, 0.124 / 0.143; mean gradient norm
  before clipping 4.26 / 4.58, 4.30 / 4.26, 4.13 / 3.97, largest 17.5 / 34.3, 15.2 / 12.0, 14.7 / 17.8. Later phases stay at M149's level too.
- **Bombs while alive** fell in all three lineages (48500 98 v 149, 48600 120 v 147, 48700 109 v 137), because death-bombs use part of the stock. So no sign of wasting Bombs while alive.

## CP1 (run 3) — PASS, unambiguous → CP2 and the stack jobs are launched

Runs 49827267477 / 49827305217 (6 shards, rc 0, 34–53 min; 240/240 episodes; 2,891,344 decisions). Learned-only: no shield, no rule; the policy's own Bombs.

**Recall first: the skill is learned.** At 216 of 241 hits with a Bomb allowed in the death window the ARM policy's own Bomb saves the life: **0.896** (48500 0.92, 48600 0.84, 48700 0.91). CTRL: 12 of
273 (0.044).

| Row (24 pairs) | CTRL → ARM, genuine clears | Value ratio | ARM per lineage 48500 / 48600 / 48700 (CTRL) | ARM-only / CTRL-only |
|---|---|---|---|---|
| S1H | 18 → **24** | 1.179 | 8 / 8 / 8 (7 / 6 / 5) | 6 / 0 |
| S2H | 4 → **22** | 1.944 | 7 / 8 / 7 (0 / 0 / 4) | 18 / 0 |
| S3E | 12 → **21** | 1.286 | 8 / 6 / 7 (3 / 6 / 3) | 11 / 2 |
| S3N | 8 → **14** | 1.388 | 7 / 3 / 4 (2 / 2 / 4) | 9 / 3 |
| S3H | 0 → **6** | 2.170 | 2 / 3 / 1 (0 / 0 / 0) | 6 / 0 |
| **All (120)** | 42 → **87: D +45** (bar +12) | **R 1.5932** (bar 1.08) | 32 / 28 / 27 (12 / 14 / 16) | 50 / 5 |

- All 129 clears genuine (native status, stage clear, no continue, no game over). `recompute` is equal; a separate raw recount that imports no project code reproduces every number, and in all 240 episodes the
  executed Bombs are exactly the Bombs in the policy's own action rows.
- **Why it clears more: lives, not dodging.** The ARM is hit more often (433 v 301 hits, its episodes last longer), but loses fewer lives (counter 215 v 288). CTRL loses 262 of its 289 lives with a Bomb in stock, the
  ARM 27 of 217.
- **Transfer.** The recent phases hold no S1 and no S3E / S3N. Recall is 0.94 on S1H, 0.99 on S2H and 0.98 on S3H, but 0.73 on S3E and 0.79 on S3N.
- **Bombs while alive** did not fall at test time (357 v 278), in longer episodes. Both arms are learned-only.

**Amendment of the run count (supervisor, brief 20261217 lane B 1):** ≤ 4 runs instead of 3, the fourth only to collect CP2 / stack. No criterion, seed or budget changed. CP2: 12 shards, stop 800,600 each (own worst
case; total if every shard hits its stop 19.63M < 20M hard).

## CP2 primary — H153 SUPPORTED on new seeds (the secondary stack jobs are still playing)

Runs 49871113404 / 49871139279 / 49871169395 / 49871196237 (12 shards, rc 0, 29–43 min; 480/480 episodes; 5,852,267 decisions; replays 74,248). Learned-only, both arms played.

| Row (48 pairs) | CTRL → ARM, genuine clears | Value ratio | ARM per lineage 48500 / 48600 / 48700 (CTRL) | ARM-only / CTRL-only | Row claim |
|---|---|---|---|---|---|
| S1H | 42 → **48** | 1.079 | 16 / 16 / 16 (14 / 15 / 13) | 6 / 0 | holds |
| S2H | 5 → **43** | 2.145 | 13 / 14 / 16 (1 / 1 / 3) | 38 / 0 | holds |
| S3E | 28 → **43** | 1.197 | 16 / 13 / 14 (12 / 6 / 10) | 17 / 2 | holds |
| S3N | 13 → **35** | 1.577 | 13 / 11 / 11 (6 / 1 / 6) | 26 / 4 | holds |
| S3H | 0 → **7** | 1.792 | 2 / 1 / 4 (0 / 0 / 0) | 7 / 0 | holds |
| **All (240)** | 88 → **176: D +88** (bar +24) | **R 1.5580** (bar 1.08) | 60 / 55 / 61 (33 / 23 / 32) | 94 / 6 | |

- Every clear genuine; the lowest-seed ARM clear of each row replays digest-equal 5/5; `recompute` equal; a separate raw recount without project code agrees on every number, and the executed Bombs equal the policy's own
  action rows in all 480 episodes.
- **Recall 0.932** (463 of 497; 48500 0.94, 48600 0.93, 48700 0.92; CTRL 0.044). By row: S1H 0.98, S2H 0.97, S3E 0.76, S3N 0.93, S3H 0.98.
- **Same mechanism as at CP1:** more hits (884 v 607) in longer episodes, fewer lives lost (counter 420 v 583). CTRL loses 520 of 583 lives with a Bomb in stock, the ARM 34 of 421.
- **What it does not show.** The policy does not dodge better. A 1-frame reaction is not human-like. S3 Hard stays at 7 of 48. Nothing is said about the full stack: there the rule already does this (the
  secondary test asks whether DBT-179 helps there too).

**Total so far:** 12,489,263 of 17M decisions (+ the stack jobs, ≤ 3.36M).

## CP2 secondary — OPEN: DBT-179 does not change the full stack (runs 49871227299 / 49871252861; 6 shards, rc 0, 60–85 min; 144/144 episodes; 2,246,170 decisions)

DBT-179 in M150's DB stack v the committed M150 DB episodes of SHORT-143, same seeds. Bars: candidate iff D ≥ +10 AND R ≥ 1.03; D ≤ −10 → keep SHORT-143; else open.

| Row (48 pairs) | SHORT-143 → DBT-179, genuine clears | Value ratio | DBT-179-only / SHORT-143-only |
|---|---|---|---|
| S3L | 34 → 36 | 1.028 | 10 / 8 |
| S4L | 37 → 43 | 1.040 | 10 / 4 |
| S5N | 28 → 21 | 0.903 | 12 / 19 |
| **All (144)** | 99 → 100: **D +1** | **R 0.9905** | 32 / 31 |

- All clears genuine; `recompute` equal; a separate raw recount agrees. REF outcomes were known in advance.
- The policy now does the rule's work: the rule had to ask for only 20 of the 235 saving Bombs. The stack gains nothing from that, because the rule did it already.
- **So the standard stack keeps SHORT-143.** S5N (−7) is a possible weak spot of DBT-179 and not a finding.

## Result — H153 SUPPORTED

**A death-bomb taught by the rule becomes the policy's own skill and doubles its clears when it plays alone (176 v 88 of 240, D +88, R 1.558, recall 0.93).** In the full stack it makes no difference (D +1 of 144).
Total 14,735,433 of 17M decisions; 3 of ≤ 4 runs.
