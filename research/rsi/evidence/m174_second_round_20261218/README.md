# M174 — a second round of the M169 recipe from SAFE-215 (LONG, lane A, run 1 of ≤ 3)

Brief `claude/taisei-rsi-worker-brief-20261218-d.md`, lane A task 3 (supervisor Cycle 126; dispatched Cycle 127).

**H174.** One more round of the same recipe (own moves executed, the final shield labels, L_safe weight 1.0, the skip layer trained on),
started from SAFE-215's committed model and optimizer state, makes a policy (SAFE-251) that clears more than SAFE-215 alone on rows that
still have room. Why: M169's rollouts were still falling (413 / 384 / 342 hits by thirds) when training stopped.

## Design

* **Driver** `m174_second_round.py`: a thin wrapper over the pinned `m169_safe_train.py` (0b040d9f…, never edited). It only rebinds names;
  the phase child is `m169.cmd_phase` itself. What differs from M169's training:
  * start index: indices **216..251** (START 215); `m61.N_PHASES` 252;
  * parent = SAFE-215's `cp1_model_phase215.pt` per lineage (model + Adam + the skip layer and its Adam state), pinned sha256 == file ==
    state == runner manifest: 48500 `adf54ab4…`, 48600 `2f979091…`, 48700 `86f9340b…`;
  * aux FIFO window = SAFE-215's indices 208..215, digest-checked replay (the restore child checks the games against SAFE-215's rollout block,
    where they were played);
  * **rollout seeds: new lane-A block 172000–172899** (48500: 172000–172299, 48600: 172300–172599, 48700: 172600–172899), episode counter
    from 0. Scan before use (2026-12-18 ≈ 11:45 SGT): 0 seed-keyed integers in 171600–173999 among 60,624 JSON files of `fanout/results`,
    `fanout/jobs`, `evidence` and the ledger; no declared range covers 172xxx (the 12-17 snapshot lists 170000–170999 and 171600–173999 as
    unused in lane A's block); disjoint from M174 CP2 178906–178985, pipelines 175460–175499, every lane-B block (16xxxx / 18xxxx);
  * audit phases (fixed before training): 48500 → 219, 48600 → 223, 48700 → 224 (M163's offsets + 36);
  * labels of older indices (sizes only): M153's chain for 144..179, SAFE-215's for 180..215.
* Schedule (j mod 12), caps (10k), torch seeds (`100·p + j + offset`), shield, death-bomb rule, swept inputs, label rule, loss, buffer:
  M169's, unchanged.

## Step 0 (local, lineage 48600, Intel Xeon @ 2.10GHz) — PASS, 250,880 decisions

`checks/train/checks.json`; library f1637362…, torch 2.9.1, pinned math env, LANG=C.UTF-8.

* **Window 208..215** of SAFE-215's chain replayed through this driver's restore child: 8 × 25,088 states, 0 digest mismatches in every phase.
* **Start = SAFE-215:** the index-215 model in both work dirs = `2f979091…` (pinned), it carries the skip layer (norm 4.69) and its Adam state
  (step 56,448; 12 Adam tensors); episode counter 0 in the new block.
* **Plumbing phase at index 216, played twice** (S3 Hard, 25,088 decisions, standing smoke seeds, weight 1.0, layer trained), in two work dirs
  from the same window: steps, labels, skill rows and records, Bomb / death-bomb / difficulty / swept records, all update statistics, the own,
  safe-set and skip records, the index-216 model and its state are **equal**. All records hold (M163's plumbing conditions, own moves,
  safe-set weight 1.0, skip layer moved: norm 4.69 → 4.77). 14 hits, 797 overrides alive, drawn unsafe share 4.2 %.
* **Disclosed:** the first verdict was `false` only because the swept record holds `block_ms`, a wall time (4.679 v 4.640 ms), which
  `m165.phase_files` drops but this driver's own record comparison did not. The comparison now drops it too; `checks-recheck` recomputed the
  equality from the same committed files (nothing played again). The first verdict is kept in `checks.json` (`first_run`).
* Not tested here: the rollout seeds of the new block (the plumbing phase uses the standing smoke seeds); the wiring test
  (`test_m174_second_round.py`) checks that phase children see 172000–172899 and the window restore sees SAFE-215's block.

## CP1 (training, 36 phases × 3 lineages)

**PASS** iff integrity is clean (all 108 phases, audit 3 of 3, death-bombs accepted, own / safe / skip records of every phase) **and** the
rollout hits per 1,000 alive decisions over phases 240–251 (pooled over the three lineages) ≤ **0.95 ×** SAFE-215's over its phases 204–215.
SAFE-215's reference, from its committed steps logs: **342 hits in 894,731 alive decisions = 0.382238 per 1,000; bar 0.363126.**
Miss → stop and wake the supervisor (a plateau answers H174 as FALSIFIED).

## CP2 (final, only after an unambiguous CP1)

SAFE-251 v SAFE-215, policy alone, fresh seeds 178906–178985: S3L, S4L (20k), S5N, S5H (30k), S6E (40k), 16 seeds each in this order,
3 lineages, 240 pairs. **SUPPORTED** iff D ≥ +16 and R ≥ 1.04, all clears genuine, lowest-seed clear of each row replays digest-equal.
**FALSIFIED** iff D ≤ +2 or R < 1.00. Else INDETERMINATE.

## Budget

≤ 13M decisions, hard 15M: step 0 ≤ 250,880; training 3 × 1,103,872 (window + 36 phases) = 3,311,616; audit 75,264; CP2 ≈ 9M.
