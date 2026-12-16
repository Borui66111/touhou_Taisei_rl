# M148 — On which stages should the comb fork be off? (lane A, eval only, single run)

Brief `claude/taisei-rsi-worker-brief-20261216-c.md`, lane A 2 (supervisor Cycle 106). Driver `research/rsi/m148_fork_switch.py` (thin
wrapper over the pinned `m144_frontier_map.py` 8c1314b1), tests `test_m148_fork_switch.py` (9).

**Why.** M147 points to the fork, not the model, as what costs Stage 2 Lunatic, and the same model was better without it on all three rows.
M123 saw the fork cost B89-COMBO clears on S4N. The fork was built for Stages 5 and 6. A per-stage switch would be a free gain for every
later model.

**H148:** with SHORT-143, the plain stack (v1 fork; **NOFORK**) clears more than the M121 ARM stack (**COMB**) on Stages 2 and 4.

## Design

SHORT-143 plays both arms, three lineages (48500 / 48600 / 48700). COMB = M139's ARM child (the M121 ARM stack). NOFORK = M147's child (the same
sequence without `m121.install_comb`) with only the model swapped. Bombs allowed, deterministic, wall mask on, 20k cap.

| Part | Row | Seeds | COMB clears | Played here |
|---|---|---|---|---|
| Primary | S4H | 169300–169331 | 39/96 (M145, committed) | NOFORK |
| Primary | S4N | 168000–168031 | 79/96 (M145, committed) | NOFORK |
| Primary | S2L | 175000–175023 (new) | — | both arms |
| Primary | S2H | 175100–175123 (new) | — | both arms |
| Primary | S4L | 175200–175223 (new) | — | both arms |
| Secondary | S3H | 169200–169231 | 51/96 (M145, committed) | NOFORK |
| Secondary | S3L | 180200–180231 | 32/96 (M145, committed) | NOFORK |

Primary 408 pairs, secondary 192 pairs, 816 episodes played. Pipelines 175900–175902. No dev seed, no sealed seed.

## Criteria (brief, verbatim in substance; fixed before any counted episode)

Value = cap if cleared else alive frames. D = NOFORK − COMB genuine clears. R = mean of the five primary row ratios of mean value.

- **SUPPORTED** iff D ≥ **+18** of 408 AND R ≥ **1.02** AND every clear genuine AND the lowest-seed NOFORK clear of each row with a clear
  replays digest-equal. **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
- **Stage 3 claim (separate):** fork off on Stage 3 iff D ≥ **+12** of 192 AND R ≥ **1.03** (with the same two integrity conditions on the Stage 3
  rows); otherwise it stays on.
- **Consequence, fixed now:** SUPPORTED → the standard stack has the fork **off on Stages 2 and 4** (and on Stage 3 iff its own claim holds), on for
  Stages 5 and 6. Otherwise the M121 stack stays everywhere. M146 is not affected.

**Power** (supervisor simulation): no effect → D ≥ +18 in ≈ 5 %; odds × 1.25 → 36 %; × 1.5 → 74 %; × 2 → 99 %.

**Report:** Stage 2 and Stage 4 apart, and the new-seed rows apart; life losses outside boss fights; override rate with and without the fork;
which half of the fork triggers the overrides that NOFORK does not make. The last one comes from the COMB episodes' fork records, which
count on the same states the overrides of the plain v1 guard, of fork2 alone (accelerating-bullet paths) and of the full comb fork. The
second half (comb − fork2) holds the telegraphs AND the exported constant-velocity paths that the union keeps next to fork2's; it is split
by whether the episode ever showed a telegraph.

**Budget:** ≤ 12M decisions, hard 14M; 18 shards of 45–46 episodes, stop 765,816 each = the equal share of the hard budget (below the own worst
case of ≈ 0.9M; the projection from the committed means is ≤ 0.59M per shard). Jobs ≤ 330 min. An episode cut by a stop makes the task
INCOMPLETE, never silently shorter. A runner job that fails before any counted episode may be relaunched unchanged, disclosed. A crashed
episode follows T-20261128-470 (one unchanged re-run, else not cleared; never dropped).

**Limits (disclosed in advance).** The COMB outcomes on four rows are known; H148 was formed after M147 (which shares no seed with the three new
rows); seeds shared by three lineages; one model family.

## Step 0 checks — PASS (75,205 decisions ≤ 200,000; local 2 cores, pinned math env; library 0a1eba21…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; Python 3.13.18)

- Pins and the seven model gates OK; M145 and M147 evidence manifests OK.
- COMB recount from the committed M145 files, 96 episodes per row, every clear genuine: S4H 39, S4N 79, S3H 51, S3L 32 = brief.
- Seed blocks 175000–175023, 175100–175123, 175200–175223, 175900–175909 free (95,894 seed integers scanned, 0 hits). M149 (same lane, same brief)
  names this range only as reserved, so its own ledger events are excused like this task's. Every committed file that holds one of the reused
  seeds belongs, by name, to the tasks that play them by design.
- Identities exact on every field: COMB S4N 48600 / 168000 vs the committed M145 episode; NOFORK S2L 48600 / 180000 (LATEH-125) vs the committed M147
  episode, no fork record on either side.
- NOFORK pipelines, lineage 48600: S2L 175900, S3H 175901, S4H 175902 (stage and difficulty right at every step) and their open-loop replays, all
  digest-equal. Plumbing only, never counted.

## Preregistration

Ledger event **T-20261128-483** ("M148 preregistration", criteria above), committed and pushed before any counted episode. Specs: m148-cp1-20261216-a … -f (shards
0–17, one job_id). Read before it: the committed COMB numbers in the table, M147's result (LATEH-125) and the single check episodes above. No M146 outcome
was read.
