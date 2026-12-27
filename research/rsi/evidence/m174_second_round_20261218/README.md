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

### CP1 result (run 2 of ≤ 3, lane A, 2026-12-19) — **MISS: integrity clean, no fall in hits → stopped, no CP2**

Training run 50223805026 (job `m174-train-20261218`, 3 jobs, all rc 0; 48700 on a slower runner, 210 min). `train-report` → `train/train.json`
and `train/DATASET_CARD.json`; audit (local, Intel) → `train/audit/`.

* **Integrity: clean.** All 108 phases: M163's lineage report (manifest, window, parent, rows, schedule, caps, lengths, labels, seeds, new seeds,
  model sha), death-bomb records (657 requests, 657 accepted), swept records, own moves, safe-set records at weight 1.0, skip records.
  `m111_label_check_ok` is false as in M165's and M169's own reports; M165's amended label check holds. **Audit 3 of 3:** 48500 / 219,
  48600 / 223, 48700 / 224 re-simulated open loop: 0 digest mismatches, stored inputs = replay = independent recomputation on every row.
* **Rollout hits, the CP1 rule:** phases 240–251 **342 hits in 895,344 alive decisions = 0.381976 per 1,000**; SAFE-215's 204–215: 342 in
  894,731 = 0.382238. **Ratio 0.9993, bar ≤ 0.95 → MISS.** Separate raw recount (`recount/cp1_recount.py`, no project imports, output
  `recount/cp1.txt`) gives the same numbers.

| Phases (3 lineages) | Alive decisions | Hits | Hits / 1,000 alive | Overrides / 1,000 alive | Drawn unsafe share | Greedy unsafe share | Entropy | Death-bombs |
|---|---|---|---|---|---|---|---|---|
| SAFE-215 204–215 (ref) | 894,731 | 342 | 0.382 | | | | | |
| 216–227 | 894,375 | 355 | 0.397 | 35.2 | 4.42 % | 1.89 % | 0.866 | 230 |
| 228–239 | 895,735 | 306 | 0.342 | 35.0 | 4.32 % | 1.85 % | 0.872 | 198 |
| 240–251 | 895,344 | 342 | 0.382 | 35.5 | 4.37 % | 1.81 % | 0.864 | 229 |

* **Reading:** a plateau. SAFE-215's own chain fell from 413 to 342 hits over its 36 phases (M169 report); the second round starts at that
  level and stays there (355 / 306 / 342; the middle block is within noise of the others). Overrides and unsafe shares are flat too. By the
  preregistration a plateau answers H174 as FALSIFIED; CP2 is not opened (it needs an unambiguous CP1).
* **Recall** (preregistered among the per-12-phase reports) is an evaluation measure (the policy's own death-bomb at a hit); in training the
  death-bomb rule executes, so the table reports the rule's death-bombs instead. No CP2 games exist, so no recall is reported.
* The skip layer kept growing (norm at 251: 7.26 / 7.00 / 7.38 for 48500 / 48600 / 48700, from 4.79 / 4.69 / 4.86 at 215).
* **Laser and body hits per 12 phases** (asked for by brief 20261218-e; control of lane B's M175): see the section below.

## CP2 (final, only after an unambiguous CP1)

SAFE-251 v SAFE-215, policy alone, fresh seeds 178906–178985: S3L, S4L (20k), S5N, S5H (30k), S6E (40k), 16 seeds each in this order,
3 lineages, 240 pairs. **SUPPORTED** iff D ≥ +16 and R ≥ 1.04, all clears genuine, lowest-seed clear of each row replays digest-equal.
**FALSIFIED** iff D ≤ +2 or R < 1.00. Else INDETERMINATE.

## Budget

≤ 13M decisions, hard 15M: step 0 ≤ 250,880; training 3 × 1,103,872 (window + 36 phases) = 3,311,616; audit 75,264; CP2 ≈ 9M.

## Laser and body hits per 12 phases (report only; brief 20261218-e)

`m174_killers.py` replays every committed phase 216–251 of the three lineages through this task's own audit replay child (M157's digest-checked
replay) with the independent input recomputation off (as M172) and records the killer of every hit with M155's measurement
(`m155_contact_check.killer`: body > projectile end / swept only > laser > unknown), as M157's `compare` and M172's gate replays do. A phase
counts only with rc 0, 0 digest mismatches, 25,088 states, replay inputs sha = committed, and recorded hits = committed life losses.
Fan-out job `m174-killers-20261219` (9 jobs: 3 lineages × 3 blocks of 12 phases, ≈ 2.71M decisions), then `m174_killers.py report` →
`killers/killers.json`. Local smoke (48600 / 240, Intel): 13 hits = 13 committed life losses at the same steps, 0 digest mismatches.
No M174 rule reads this.

### Result (runs 50338987884 / 50339076804 / 50339161983, 9 jobs rc 0, 2,709,504 decisions; 108 of 108 phases ok)

Every phase: 0 digest mismatches, 25,088 states, replay inputs = committed, recorded hits = committed life losses (1,003 hits in all).
The runners were AMD; the replay is digest-checked, so the vendor does not matter here. Pooled over the three lineages, per 1,000 alive decisions:

| Phases | Alive | Hits | Laser | Body | Projectile end | Projectile swept only | **Laser + body** | Laser / 1,000 | Body / 1,000 | **Laser + body / 1,000** | All / 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 216–227 | 894,375 | 355 | 41 | 30 | 261 | 23 | 71 | 0.0458 | 0.0335 | 0.0794 | 0.397 |
| 228–239 | 895,735 | 306 | 37 | 23 | 224 | 22 | 60 | 0.0413 | 0.0257 | 0.0670 | 0.342 |
| **240–251** | 895,344 | 342 | 43 | 29 | 252 | 18 | **72** | 0.0480 | 0.0324 | **0.0804** | 0.382 |

By lineage (laser, body; laser + body per 1,000): 240–251: 48500 15, 13 (0.094); 48600 15, 9 (0.080); 48700 13, 7 (0.067).
No hit is `unknown`. Laser + body is a fifth of the hits (20–21 %) in every block; end-point projectile hits are three quarters.
**For lane B's M175 CP1:** the control is 72 laser + body hits in 895,344 alive decisions over 240–251 = 0.080416 per 1,000; 0.85 × that = 0.068354.
`killers/killers.json` holds every block, every lineage and the per-phase records' locations (`fanout/results/m174-killers-20261219/*/killers/`).
