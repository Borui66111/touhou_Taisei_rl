# M168 — Teach the set of safe moves, not one move (lane B, LONG)

Brief `claude/taisei-rsi-worker-brief-20261218.md`, lane B 3 (supervisor Cycle 122). LONG, run 1 of ≤ 4. Training driver and offline gate `research/rsi/m168_safe_set.py`, tests `test_m168_safe_set.py`. A thin wrapper over M165's pinned
driver (`m165_own_moves.py`); nothing is edited or copied.

**Why (brief).** The policy ignores warnings it can read: 79 % of OWN-215's hits come after a visible alarm, as before, although its inputs hold the time to impact of all 18 moves. The label is the likely reason: only ≈ 6 % of the
rows carry the shield's move, as one single move, while the other 94 % pull towards a teacher that does not know the shield.

**H168.** An extra loss on the **set** of safe moves makes the policy alone leave predicted hits, be hit less and clear more.

## The one change

M165's recipe byte for byte (own moves executed, the shield only labels), plus on every PPO minibatch `1.0 × L_safe`, `L_safe = mean of −log Σ_{a ∈ S} π(a)` over 64 rows.

- π = the policy's movement distribution under the wall mask. S = the moves the wall mask allows **and** whose stored time to impact (the policy's own 18 inputs) is free for the shield's 30 frames (t > 30, or no hit within 60).
- A row counts only if the player is alive, S is not empty, and at least one allowed move is not in S.
- The 64 rows are drawn without replacement from the counting rows of the recipe's own aux buffer, with an own random stream (`default_rng([p, j, 168])`), so every other draw stays equal.
- **Disclosed:** the brief calls the buffer "current rollouts + FIFO". In the recipe (since M61) the label loss reads the FIFO of the last 200,000 decisions of **completed** phases; a running phase's rollouts enter it when the phase
  ends. I keep "the same buffer", so both losses see the same states and nothing else changes.

## Step 0, declared before any number was computed

**(b) Offline gate, lineage 48600** (`gate-replay`, `gate-arm` × 3, `gate`; the held-out phases are read once, after the three fits are finished):

- Replay of OWN-215's committed rollouts, phases 204–215 (301,056 decisions; digest-checked, inputs recomputed independently). Fit on 204–209, hold out 210–215. Start = OWN-215 with its Adam state, lr 1e-4, gradient clip 0.5.
- 18,816 minibatch updates per arm (what 12 phases make: 12 × 49 rollouts × 4 epochs × 8). **CE** = the recipe's movement label loss alone. **SAFE** = the same draws + L_safe. **SAFE+SKIP** = SAFE plus a zero-initialised linear layer
  (18 × 18, no bias, fresh Adam state) from the time-to-impact inputs to the movement logits. No PPO term, no skill loss and no value loss in any arm.
- **Unsafe share** = held-out counting rows where the masked best move is not in S.
- **PASS** iff SAFE's unsafe share is ≤ **0.5 ×** the start's **and** ≤ **0.5 ×** CE's, and on held-out counting rows where the start's move was safe it changes ≤ **15 %** of the moves. If only SAFE+SKIP passes, it becomes the ARM
  (disclosed). Neither passes → **H168 FALSIFIED at the gate**, stop. No other weight or size is tried.
- **Limits known in advance:** OWN-215 was itself trained on phases 204–214, so the held-out rows are new for the fit, not for the start. "Changes a move" counts 0 ↔ 9 (both "stay") as a change; the merged number is reported.

**(a) The wrapper, lineage 48600, Intel on Intel** (`m168-checks`): window 172–179 replayed; weight 0 (the whole new path runs, times 0) = M165's committed plumbing phase (index 180, S3 Hard, 25,088 decisions) on every field
incl. all update statistics; the same phase at weight 1 is equal through the first rollout, and all records hold (S against the shield's own decisions on every row, the buffer's S against the shield's own decoder).
