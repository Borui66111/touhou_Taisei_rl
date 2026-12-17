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
