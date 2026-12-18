# M169 — Does the safe-set loss make the policy alone get hit less? (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261218-b.md`, lane B 1 (supervisor Cycle 123). LONG, run 1 of ≤ 4, ≤ 19.5M decisions (hard 20M). Offline driver `research/rsi/m169_safe_refit.py`, a thin wrapper over M168's pinned
`m168_safe_set.py`.

**H169.** A policy refitted with the safe-set loss and the direct time-to-impact layer (M168's SAFE+SKIP) is hit less when it plays alone than the same refit without them; trained that way from DBT-179 it clears more than OWN-215.

**Disclosed first.** This task was designed **after M168's offline gate had been read** (H168 FALSIFIED; that verdict stands). For lineage 48600 the offline numbers are known (unsafe share of SAFE+SKIP 0.473 × CE's, 5.9 % of the moves
differ from CE's), so 48600 does not count in this gate. For 48500 and 48700 nobody had seen a number when this text was committed. M168's numbers are not evidence for H169.

## Step 0, declared before any number of 48500 / 48700 was computed

**Arms.** CE = the recipe's movement label loss alone. SAFE+SKIP = the same draws + `1.0 × L_safe` on 64 counting rows + a zero-initialised linear layer (18 × 18, no bias) from the time-to-impact inputs to the movement logits.
Exactly as M168: start = OWN-215 of the lineage with its Adam state, lr 1e-4, clip 0.5, 18,816 updates, fit on OWN-215's committed rollouts 204–209, hold out 210–215; random streams `default_rng([lineage, 168, 0 | 1])`.
48600 uses M168's two committed fits (checked by sha256).

**Offline gate, read once, 48500 + 48700 pooled (row counts summed).** PASS iff both hold; a miss → H169 FALSIFIED at the gate, no other weight, size or arm:
1. unsafe share of SAFE+SKIP ≤ **0.6 ×** CE's (held-out counting rows whose masked best move is not in S);
2. SAFE+SKIP's move differs from **CE's** on ≤ **10 %** of the held-out counting rows where the start's move was in S (the definition behind M168's 5.9 %).

**Integrity.** 24 replayed phases digest-equal, stored inputs = replayed inputs = independent recomputation; skip layer at zero = the old network (logits bit for bit); the evaluation child reproduces one committed OWN-215 episode on
every field; with a SAFE+SKIP model the logits inside the child equal the fit code's on every decision of a pipeline game.

## Result of the offline gate — PASS, both conditions clearly

602,112 decisions replayed (24 of 24 phases digest-equal, stored inputs = replayed inputs = independent recomputation); library 98919e38…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; local 2-core Intel session, pinned math env.
`offline/gate.json` (read once), `offline/<lineage>/gate/replay.json`, `offline/<lineage>/fits/`. The skip layer at zero equals the old network bit for bit.

| Held-out counting rows | 48500 | 48700 | **Pooled** | Bar | 48600 (M168, known, not counted) |
|---|---|---|---|---|---|
| Unsafe share, start | 4.74 % | 4.77 % | 4.76 % | | 4.74 % |
| Unsafe share, CE | 4.70 % | 4.78 % | 4.74 % (9,751 rows) | | 4.78 % |
| Unsafe share, SAFE+SKIP | 2.12 % | 2.15 % | 2.13 % (4,388 rows) | | 2.26 % |
| **SAFE+SKIP ÷ CE** | 0.451 | 0.449 | **0.450** | ≤ 0.6 | 0.473 |
| **Moves that differ from CE's, where the start was safe** | 5.3 % | 5.8 % | **5.6 %** | ≤ 10 % | 5.9 % |
| Moves changed against the start, CE / SAFE+SKIP (report) | 16.0 / 16.0 % | 18.4 / 18.3 % | | | 17.5 / 17.5 % |
| Agrees with the label on overridden rows, CE / SAFE+SKIP (report) | 44 / 56 % | 44 / 56 % | | | 45 / 57 % |

This says only that the refit ignores fewer warnings on recorded states. Whether it is hit less when it plays is the question of CP1.

## Step 0 of the games — PASS on the second verdict (83,279 decisions; `checks/eval/checks.json`)

- **First verdict: FAIL, by my own check.** The committed OWN-215 episode S3H 48600 / 187420 was made on an AMD runner. Report, native digest, every move and the whole record are equal; only the logged P(Bomb) differs on 21 of 13,122
  rows, by two units of its last logged digit. The tolerance (M163's rule) is 2e-6, and in floating point the difference is 2.0000000000575e-06. I did not widen the tolerance; it is now read in whole units of the last digit. **In
  addition** the child reproduced a second committed OWN-215 episode, made on an Intel runner (S3N 48600 / 187333, 13,023 decisions), on every row and every field with nothing excused (`recheck`). Both verdicts are in the record. No game of
  CP1 existed.
- **Logits:** in one pipeline game per refit (SAFE+SKIP S5E 187550, CE S4H 187551; lineage 48600, not counted) the movement logits inside the child equal the fit code's bit for bit on all 14,774 and 13,793 decisions. Swept inputs = the
  independent recomputation on every decision. Both replays digest-equal. Both games were lost (3 lives); one game per arm says nothing about a rate.
- Every child ran under `LANG=C.UTF-8` without Python's UTF-8 mode. Seed blocks 187550–187559 and 182416–182495 are free.
- **Exported models:** `models/` (six files, `models.json`); each loads through the driver's loader to exactly the fit's outputs.

## Preregistration — the whole chain (fixed before any counted game)

Drivers: `m169_safe_eval.py` (games), `m169_safe_train.py` (training after a PASS). The child is M163's learned-only child through M165's pinned driver: argmax, wall mask, skill head unforced, no shield, no rule, swept inputs.
Value = cap if cleared, else alive frames. D = ARM − REF genuine clears. R = mean over the rows of the mean-value ratio. Three lineages everywhere. "Unambiguous" = every bar met, all clears genuine, integrity clean.

**CP1, closed loop: SAFE+SKIP v CE, both played here.** M163's CP2 seeds on purpose: S3H 175360–175375, S4H 175400–175415 (cap 20,000), S5E 175420–175435 (30,000); 144 pairs, 288 games.
Primary number **Q = hits per 1,000 alive decisions of SAFE+SKIP ÷ the same of CE**, each summed over all games of the arm.
- **PASS** iff Q ≤ **0.85** and D ≥ **0**. **FALSIFIED** iff Q ≥ **0.95** or D ≤ **−8**. Between → stop, the supervisor decides.
- Report: OWN-215, DBS-215 and DBT-179 on the same seeds (committed games), hits by killer, share of hits after a visible alarm, unsafe share in play (alive decisions whose played move the shield would have overridden), death-bomb
  recall, a seed-resampled interval of Q, each lineage and row.

**Training after an unambiguous PASS (3 jobs, 3.31M):** SAFE-215 = M165's recipe byte for byte (from DBT-179, indices 180–215, M165's rollout seeds, own moves executed) + L_safe at weight 1.0 + the zero-initialised skip layer. First the
training step 0 (≤ 250,880 decisions, 48600, Intel): weight 0 and the layer frozen at zero = M165's committed plumbing phase on every field; weight 1 equal up to the first update. Integrity as M165, plus S against the shield's own
decisions on every row, the buffer rows against the shield's decoder, and the layer's record of every phase. Report per 12 phases: unsafe share, overrides and hits per 1,000 alive, entropy.

**CP2: SAFE-215 v OWN-215** on M163's whole CP2 block (S3N, S3H, S4N, S4H, S5E; 240 pairs; OWN-215's games are M165's). **PASS** iff D ≥ **+16** and R ≥ **1.04**. **FALSIFIED** iff D ≤ **+2** or R < **1.00**. Between → stop.

**CP3 = final, both arms, fresh seeds 182416–182495:** S3N, S3H, S4N, S4H, S5E, 16 seeds each in this order, 240 pairs. **SUPPORTED** iff D ≥ **+16** and R ≥ **1.04** and every clear genuine and the lowest-seed ARM clear of each row
with a clear replays digest-equal. **FALSIFIED** iff D ≤ **+2** or R < **1.00**. Else INDETERMINATE.

**Budget:** ≤ 19.5M, hard 20M; if the total would pass 20M, stop before CP3. CP1 9 shards, CP2 6, CP3 12; jobs ≤ 330 min, ≤ 3 per spec. FALSIFIED at CP1 closes this line (labels from the shield) for the policy alone.
A runner job that fails before any episode may be relaunched unchanged, disclosed; crashes follow T-20261128-470.

**Limits, known in advance.** CP1's and CP2's seeds are M163's and M165's, on which OWN-215's results are known; only CP3 is fresh. CP1 compares two refits of OWN-215 by a supervised loss alone (no rollouts, no value loss, no skill
loss), so a refit can be worse than OWN-215 itself; its games are shown next to it. Q counts every hit once, whether it costs a life or a death-bomb saves it. Three lineages share the seeds. Nothing here speaks about the full stack. A
1-frame reaction is not human-like.

## CP1 — PASS, unambiguous: the safe-set refit is hit 30 % less when it plays alone, and clears twice as many games

288 games, 4,196,513 decisions, 9 of 9 shards clean, 0 cut, every clear genuine; runs 50145010529, 50145026296, 50145042553. `cp1.json` (recompute equal); a separate recount straight from the runner files agrees
(`recount/raw_recount.py`, `recount/cp1.txt`). Report only: seeds resampled give Q between 0.650 and 0.762 (95 %).

| | CE | SAFE+SKIP | Number | Bar |
|---|---|---|---|---|
| **Hits per 1,000 alive decisions** | 0.319 (648 hits) | 0.225 (476 hits) | **Q = 0.704** | ≤ 0.85 |
| **Genuine clears of 144** | 42 | 85 | **D = +43** (paired 63 v 20) | ≥ 0 |
| Mean value, ratio over the rows (report) | | | R = 1.162 | |

| Row (48 pairs) | Clears CE → SAFE+SKIP | Hit ratio | | Lineage | Clears CE → SAFE+SKIP | Hit ratio |
|---|---|---|---|---|---|---|
| S3H | 21 → 36 | 0.694 | | 48500 | 16 → 24 | 0.744 |
| S4H | 9 → 27 | 0.655 | | 48600 | 13 → 22 | 0.726 |
| S5E | 12 → 22 | 0.759 | | 48700 | 13 → 39 | 0.652 |

**Next to the committed policies on the same 144 games (report, not part of the rule):**

| | DBT-179 | DBS-215 | OWN-215 | CE | **SAFE+SKIP** |
|---|---|---|---|---|---|
| Clears (S3H / S4H / S5E) | 16 (4 / 1 / 11) | 34 (14 / 7 / 13) | 45 (15 / 18 / 12) | 42 (21 / 9 / 12) | **85 (36 / 27 / 22)** |
| Hits per 1,000 alive | 0.428 | 0.365 | 0.365 | 0.319 | **0.225** |
| Unsafe share in play (alive decisions the shield would have overridden with a free move) | 3.7 % | 3.6 % | 3.5 % | 3.1 % | **1.6 %** |
| Hits that come after a visible alarm (last 30 decisions) | 85 % | 82 % | 77 % | 81 % | **64 %** |
| Hits by end point / laser / body / swept only | 582 / 147 / 15 / 82 | 504 / 168 / 16 / 20 | 509 / 158 / 41 / 42 | 458 / 142 / 25 / 23 | **280 / 142 / 39 / 15** |
| Death-bomb recall | 0.933 | 0.859 | 0.906 | 0.884 | 0.845 |

- **The mechanism shows:** the policy chooses a predicted hit half as often, and the hits that disappear are those of ordinary projectiles (458 → 280). Laser hits do not change (142 v 142): the 18 inputs hold a laser only once it is active.
- The refit itself does no harm: CE clears 42 against OWN-215's 45 and is hit a little less.
- Recall falls a little (0.884 → 0.845), all of it on S4H (0.839 → 0.682); no arm trains the Bomb head here, but the movement changes the states in which a Bomb is asked for.
- **Not shown:** that this is a better policy on fresh seeds. These seeds are M163's and M165's, and the models were refitted from OWN-215, which was chosen on them. CP3 uses fresh seeds.

**One fault of my report code, found at this point:** the table of committed policies refused to load, because a rebound name hid M163's training report. I fixed that loader (report only). No rule, queue, seed or child changed.

## Training step 0 — PASS (250,880 decisions, lineage 48600, Intel on Intel; run while CP1 played, nothing counted; `checks/train/`)

- **Weight 0 with the layer frozen at zero = M165's committed plumbing phase** (index 180, S3H, own moves, 25,088 decisions) on every field: steps, shield rows, labels, all phase records and all update statistics.
- **Weight 1 with the layer trained:** equal through the first rollout, first difference at decision 714, i.e. after the first update. S agrees with the shield's own decision on every row and the buffer's S with the shield's own decoder. The
  layer moved (norm 0.28, mean of its diagonal −0.05: an imminent hit lowers that move's logit).
- The files keep M168's plumbing names (`m168_w0_…`, `m168_w1_…`).

## Training of SAFE-215 — integrity PASS on 108 of 108 phases (`train/train.json`, `train/DATASET_CARD.json`)

Run 50161623207 (job `m169-train-20261218`, 3 jobs, AMD runners, 146–152 min each), 3,311,616 decisions. Report by `m169_safe_train.py train-report`; audit by `m169_safe_train.py audit` in a local 2-core Intel session (pinned math env,
library 91aea827…, torch 2.9.1): one phase per lineage replayed digest-equal with the inputs recomputed independently (48500 phase 183, 48600 phase 187, 48700 phase 188; 75,264 decisions).

- Every M165 condition holds on all 108 phases (manifest, window, parent, rows, schedule, caps, lengths, labels, seeds, death-bombs, swept inputs, own moves executed). 748 of 748 requested death-bombs accepted; logged
  log-probabilities within 5.3e-6. `m111_label_check_ok` is false here exactly as in M165's own report (an inherited check that M165's amended label check replaces).
- The new parts: S agrees with the shield's own decision on every row, the buffer's S with the shield's decoder on every row, 64 counting rows per minibatch, the layer's record of every phase ok. Layer norm at the end 4.79 / 4.69 / 4.86.
- First rollout equal to OWN-215's (M165) in every lineage; first difference at decision 589 / 537 / 531, i.e. after the first update. For 48700 the two chains ran on different CPU vendors (AMD v Intel), so that comparison is
  reported, not judged (as M165's own prefix test).

| Rollouts, sampled moves, Bombs on | 180–191 | 192–203 | 204–215 |
|---|---|---|---|
| Hits per 1,000 alive, SAFE-215 v OWN-215 | 0.462 v 0.595 | 0.430 v 0.574 | 0.382 v 0.589 |
| Shield overrides per 1,000 alive, SAFE-215 v OWN-215 | 45.1 v 58.9 | 38.4 v 59.6 | 37.9 v 57.9 |
| Unsafe share in the buffer's counting rows, drawn / greedy move | 5.8 / 2.9 % | 4.9 / 2.2 % | 4.7 / 2.1 % |
| Entropy, SAFE-215 v OWN-215 | 0.890 v 0.921 | 0.878 v 0.912 | 0.882 v 0.888 |
| Decisions past frame 6,000, SAFE-215 v OWN-215 | 31.1 v 30.5 % | 31.4 v 30.5 % | 31.5 v 30.4 % |

Unlike OWN-215, whose rollout hits stayed flat (530 / 511 / 524), SAFE-215's fall over the phases (413 / 384 / 342), and the shield has to override a third fewer moves. Late states are kept. This is under sampled moves with Bombs
on; CP2 tests the argmax policy alone.

**CP2 launch** (`shard-stops --cp cp2 --used 8,519,664` = 5,132,784 up to CP1 + 3,311,616 training + 75,264 audit): stops 890,600 / 870,600 / 860,600 / 870,600 / 890,600 / 900,600 = each shard's own worst case; total if all stop
13,803,264. Specs `m169-cp2-20261218-a`, `-b` (3 shards each).

## CP2 — PASS, unambiguous: SAFE-215 alone clears 222 of 240 against OWN-215's 134

240 games of SAFE-215 (runs 50194927367 / 50194987990, 6 of 6 shards clean, 0 cut, AMD and Intel runners), 3,782,693 decisions; OWN-215 = M165's committed CP2 games. Every clear genuine. `cp2.json` (recompute equal); the
separate recount straight from the runner files agrees (`recount/cp2.txt`).

| Row (48 pairs) | OWN-215 | **SAFE-215** | D | Mean-value ratio | Paired (SAFE only v OWN only) | Hits per 1,000 alive, OWN → SAFE |
|---|---|---|---|---|---|---|
| S3N | 44 | **48** | +4 | 1.026 | 4 v 0 | 0.192 → 0.119 |
| S3H | 15 | **42** | +27 | 1.265 | 29 v 2 | 0.329 → 0.189 |
| S4N | 45 | **48** | +3 | 1.018 | 3 v 0 | 0.271 → 0.111 |
| S4H | 18 | **44** | +26 | 1.231 | 27 v 1 | 0.381 → 0.217 |
| S5E | 12 | **40** | +28 | 1.483 | 30 v 2 | 0.382 → 0.245 |
| **All 240** | 134 | **222** | **D = +88** (bar +16) | **R = 1.2045** (bar 1.04) | 93 v 5 | 0.309 → 0.176 (ratio 0.569; seeds resampled 0.530–0.612) |

- By lineage (48500 / 48600 / 48700): SAFE-215 70 / 75 / 77 of 80 against 43 / 38 / 53. Every row and every lineage goes the same way.
- Mechanism: unsafe share in play 3.7 → 1.8 %; hits after a visible alarm 79 → 59 %; end-point hits 786 → 405, swept-only 57 → 21; laser hits barely change (199 → 182) and body hits not at all (53 → 52). Death-bomb recall 0.920 →
  0.929. Lives lost 560 → 385.

**Report only (supervisor Cycle 124): SAFE-215 v the SAFE+SKIP refit on the 144 games both have played** (CP1's rows and seeds; `m169_safe_vs_refit.py` → `safe215_v_refit.json`, recompute equal):

| 144 games (S3H / S4H / S5E) | CE refit | OWN-215 | SAFE+SKIP refit | **SAFE-215** |
|---|---|---|---|---|
| Clears | 42 | 45 | 85 (36 / 27 / 22) | **126 (42 / 44 / 40)** |
| Hits per 1,000 alive | 0.319 | 0.365 | 0.225 | 0.217 |
| Unsafe share in play | 3.1 % | 3.5 % | 1.6 % | 1.8 % |
| Hits after a visible alarm | 81 % | 77 % | 64 % | 57 % |
| Death-bomb recall | 0.884 | 0.906 | 0.845 | **0.962** |

SAFE-215 v the refit: D +41, R 1.159, paired 52 v 11; hit ratio 0.966 (seeds resampled 0.884–1.054). **Training with rollouts does not make the policy dodge much better than the supervised refit; the extra clears come with a much
better death-bomb recall** (the refit trains no Bomb head; SAFE-215 trains it as M165 does). By lineage SAFE-215 38 / 43 / 45, the refit 24 / 22 / 39.

**Limits.** CP2's seeds are M163's; OWN-215's games on them were known, and the training recipe is M165's, chosen after its CP1 on other seeds. Three lineages share the seeds. Policy alone; nothing here speaks about the full stack.

## CP3 not launched: it cannot finish under the 20M hard stop — stopped before CP3 as preregistered; the supervisor decides

Used so far 12,302,357 (8,519,664 + CP2 3,782,693). CP3 plays both arms (480 games, 12 shards) plus up to 110,075 replay decisions. `shard-stops --cp cp3 --used 12,302,357` gives 632,297 per shard (= the 20M hard stop exactly).
Expected CP3 decisions from the committed CP2 games of the same rows: ≈ 7.37M, so the expected total is ≈ 19.75M (above the 19.5M budget, below 20M). But each runner reserves every game's worst case before it starts (4 at a time),
and a Monte Carlo of that queue with the CP2 game lengths (`cp3_budget/sim_cp3.py`, `cp3_budget/sim_cp3.txt`, 400 draws) gives: at 632,297 per shard **every draw cuts games (≈ 11 on average) → CP3 INCOMPLETE**; at 660,000 19 % of draws
cut one; at 680,000 or more none. `m169_safe_eval.py` has no `rest` mode and stays frozen. The prereg says: if the total would pass 20M, stop before CP3. A complete CP3 needs stops of ≈ 680,000 per shard (all-stop total ≈ 20.57M,
expected actual ≈ 19.78M), i.e. an amendment of the hard stop. Nothing of CP3 was played; seeds 182416–182495 are unplayed.

## CP3 (final) — opened by the supervisor with Amendment B; H169 SUPPORTED on fresh seeds: SAFE-215 alone clears 217 of 240 against OWN-215's 150

**Amendment B** (T-20261128-576, supervisor Cycle 126, brief 20261218-d lane B 1): M169's hard stop raised from 20M to 20.6M for budget reasons only; per-shard stops 680,000 written into the specs by hand (the frozen driver's
`shard-stops` uses 20M); seeds, rows, arms, criteria and replays unchanged. Pushed before the CP3 specs; nothing of CP3 had been played.

480 games (both arms, fresh seeds 182416–182495; runs 50211476643 / 50211528374 / 50211579112 / 50211630660; 12 of 12 shards clean, **0 cut, 0 errors**; 7 Intel, 5 AMD runners; longest shard 50 min), 7,356,535 decisions.
Every clear genuine. `cp3.json` (recompute equal); the separate recount straight from the runner files agrees (`recount/cp3.txt`). The lowest-seed SAFE-215 clear of each row replays digest-equal (5 of 5, 81,737 decisions; `replays.json`).

| Row (48 pairs) | OWN-215 | **SAFE-215** | D | Mean-value ratio | Paired (SAFE only v OWN only) | Hits per 1,000 alive, OWN → SAFE |
|---|---|---|---|---|---|---|
| S3N | 43 | **48** | +5 | 1.038 | 5 v 0 | 0.185 → 0.108 |
| S3H | 21 | **45** | +24 | 1.227 | 26 v 2 | 0.310 → 0.190 |
| S4N | 43 | **48** | +5 | 1.029 | 5 v 0 | 0.259 → 0.096 |
| S4H | 23 | **38** | +15 | 1.141 | 18 v 3 | 0.358 → 0.235 |
| S5E | 20 | **38** | +18 | 1.277 | 20 v 2 | 0.377 → 0.236 |
| **All 240** | 150 | **217** | **D = +67** (bar +16) | **R = 1.1423** (bar 1.04) | 74 v 7 | 0.297 → 0.173 (ratio 0.582; seeds resampled 0.542–0.623) |

- **Verdict (preregistered rule): SUPPORTED** — D ≥ +16, R ≥ 1.04, every clear genuine, the lowest-seed SAFE-215 clear of each row replays digest-equal.
- **Seeds resampled within each row (report only, written after the verdict; `recount/cp3_resampled.py` → `recount/cp3_resampled.txt`, 10,000 draws):** D +53 to +81, R 1.106 to 1.183.
- **By lineage (48500 / 48600 / 48700):** SAFE-215 70 / 74 / 73 of 80 against OWN-215 52 / 41 / 57; D +18 / +33 / +16, R 1.125 / 1.221 / 1.091. Every lineage and every row goes the same way.
- Mechanism (as at CP2): unsafe share in play 3.7 → 1.8 %; hits after a visible alarm 79 → 62 %; end-point hits 744 → 396, swept-only 50 → 24; lasers 206 → 177, bodies 58 → 45. Death-bomb recall 0.937 → 0.949. Lives lost 521 → 379.
- **Budget:** M169 used 12,302,357 + 7,356,535 + 81,737 = **19,740,629** decisions (budget 19.5M passed by 1.2 %; the amended hard stop 20.6M held).

**Limits.** Policy alone (no shield, no rule); nothing here speaks about the full stack (that is M173). Three lineages share the seeds. S3N and S4N are saturated for SAFE-215 (48 of 48), so most of the gain sits on S3H, S4H and S5E.
Lasers and bodies are barely touched by the safe-set loss.

## Dataset cards (QA-21, written afterwards; no number changed)

`offline/48500/DATASET_CARD.json` and `offline/48700/DATASET_CARD.json` (48600's card is M168's `gate/DATASET_CARD.json`, whose two fits are reused here): source chain, replay digests per phase, the safe set S and its 30-frame horizon,
the counting-row rule, rows / alive / overridden / counting rows per split, game seeds per phase, fits and exported models. Written by `research/rsi/qa21_refit_cards.py` from committed files only (`--check` recomputes and compares).

| Rows (fit 204–209 / held out 210–215) | All | Alive | Overridden | Counting |
|---|---|---|---|---|
| 48500 | 150,528 / 150,528 | 148,476 / 148,229 | 8,358 / 8,812 | 99,719 / 103,154 |
| 48600 (M168) | 150,528 / 150,528 | 148,686 / 148,104 | 8,248 / 9,127 | 101,276 / 103,126 |
| 48700 | 150,528 / 150,528 | 148,527 / 148,232 | 8,344 / 8,743 | 100,212 / 102,431 |
