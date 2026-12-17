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
