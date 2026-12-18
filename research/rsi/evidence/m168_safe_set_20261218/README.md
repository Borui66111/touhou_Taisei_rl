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

## Result of the offline gate — H168 FALSIFIED at the gate: neither arm passes; no training

301,056 decisions replayed (12 of 12 phases digest-equal, stored inputs = replayed inputs = independent recomputation); library 58ab08b7…, validate_rebuilt_sim PASS; torch 2.9.1+cu128 CPU; local 2-core Intel session, pinned math env.
`gate/gate.json` (read once), `gate/replay.json`, `gate/fits/` (the three fits). Held out: 150,528 decisions, 103,126 counting rows.

| Held-out rows | Start (OWN-215) | CE | SAFE | SAFE+SKIP | Bar |
|---|---|---|---|---|---|
| **Unsafe share** | 4.74 % | 4.78 % | **2.76 %** | **2.26 %** | |
| ÷ start | 1 | 1.008 | **0.583** (miss) | 0.477 (ok) | ≤ 0.5 |
| ÷ CE | | 1 | **0.578** (miss) | 0.473 (ok) | ≤ 0.5 |
| **Moves changed where the start was safe** | 0 | 17.5 % | **17.6 %** (miss) | **17.5 %** (miss) | ≤ 15 % |
| Probability on unsafe moves | 8.1 % | 7.9 % | 5.5 % | 4.9 % | |
| Agrees with the label (alive) / on overridden rows | 68 / 45 % | 65 / 45 % | 65 / 54 % | 65 / 57 % | |

- **What failed.** SAFE fails all three conditions. SAFE+SKIP halves the unsafe share but misses the drift bar (17.5 % against 15 %).
- **The drift bar could not tell the arms apart: CE, the control without the new loss, changes 17.5 % of the moves as well.** So this miss is caused by refitting the label loss on six phases, not by L_safe. I noticed this only after
  reading the gate; the criteria stand as declared, and the verdict is FALSIFIED. Whether the gate asked the right question is the supervisor's call.
- **The premise is weaker than the brief had it.** On these rows the policy alone already picks a safe move 95 % of the time. "79 % of the hits come after an alarm" holds, but unsafe choices are rare.

**Post hoc description** (`gate/posthoc.py`, `posthoc.json`; written after the gate was read, same fits, changes no verdict):

| | Start | CE | SAFE | SAFE+SKIP |
|---|---|---|---|---|
| Unsafe share in the 30 decisions up to a hit (2,785 rows, 100 hits) | 18.1 % | 19.8 % | 12.7 % | 10.1 % |
| Unsafe share elsewhere | 4.4 % | 4.4 % | 2.5 % | 2.0 % |
| Start's unsafe moves made safe | | 28 % | 53 % | 59 % |
| Start's safe moves made unsafe | | 1.4 % | 0.6 % | 0.3 % |
| Moves that differ from CE's (where the start was safe) | | 0 | 6.3 % | 5.9 % |

Before a hit the loss helps less than elsewhere (0.70 × and 0.56 × the start's share against 0.57 × and 0.47 ×). Whether fewer unsafe moves mean fewer hits was not tested: nothing was played.

**Limits.** One lineage. The fits hold no PPO term, so they do not show what training with rollouts would do. OWN-215 had been trained on most of the held-out phases. Part (a) of step 0 (weight 0 = M165's committed phase) and the evaluation
step 0 were **not run**, because the gate stopped the task first; the training and evaluation drivers are therefore untested on the simulator and refuse to start without a gate PASS. No pipeline seed (187550–187559) and no CP2 seed
(182416–182495) was played. A loading error in the gate's fit code was found by a smoke run and fixed before the fits (a23e1cdb); no held-out row had been read.

## Dataset card (QA-21, written afterwards; no number changed)

`gate/DATASET_CARD.json`: the refit dataset of lineage 48600 (OWN-215's rollouts, phases 204–215, replayed; fit 204–209, held out 210–215): source chain, replay digests per phase, the safe set S and its 30-frame horizon, the counting-row
rule, rows / alive / overridden / counting rows per split, game seeds per phase, the fits and the M169 models exported from them. Fit: 150,528 rows, 148,686 alive, 8,248 overridden, 101,276 counting; held out: 150,528 / 148,104 /
9,127 / 103,126. Written by `research/rsi/qa21_refit_cards.py` from committed files only (`--check` recomputes and compares).
