# M186 — MOVE inside the final stack (lane B)

Brief `claude/taisei-rsi-worker-brief-20261222-b.md`, lane B item 4 (supervisor Cycle 146; replaces M184). Driver `research/rsi/m186_move_stack.py`
(thin driver over M173's pinned `m173_stack_base.py`), tests `research/rsi/test_m186_move_stack.py`, separate raw recount `recount/raw_recount.py`
(stdlib only; committed before the first counted game).

**H186.** MOVE (M182's refit, 630 inputs) as the policy inside the final stack (FULL + LASER, unchanged) clears more Stage 6 Hard / Lunatic than the stack
with SAFE-215.

- For: a better policy alone carried into the stack once (M173: 55 v 33 of 96); MOVE is hit 40 % less alone.
- Against: the stack's death-bomb rule already does what MOVE's Bomb head may be doing; the shield already overrides unsafe moves.

## Arms (both under FULL + LASER = DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM + moving lasers, M166's installer, each with its own Bomb head)

- **SAFE** = SAFE-215 exactly as M173's SAFE arm (swept inputs, M169's skip loader).
- **MOVE** = M182's MOVE with M182's input hook: M175's 18 appended moving-laser hit times (wrapped around M157's swept block) and M175's 630-input loader on top
  of M169's skip loader. Each MOVE game records its input width and add_in layer (`<seed>.m186.json`, checked on load).

## Gate (known seeds; MOVE only)

S6H 182496–182511, S6L 182512–182527 (40,000): 16 seeds × 3 lineages = 96 MOVE games against M173's committed SAFE-215 games on the same seeds
(55 of 96 genuine clears). **PASS iff D ≥ +5 of 96 AND R ≥ 1.00** (and every MOVE clear genuine, death-bomb records clean). A miss = H186 FALSIFIED at the gate.
Never a claim by itself.

## Final (fresh seeds; both arms played, interleaved; only after an unambiguous `M186 gate` PASS event)

Primary S6H 182856–182879, S6L 182880–182903 (40,000): 144 pairs. Guards S5L 182904–182911, S5H 182912–182919 (30,000): 48 pairs.
**SUPPORTED** iff D ≥ +12 of 144 AND R ≥ 1.03 AND guard D ≥ −3 AND no lineage below SAFE − 3 clears on the primary rows AND every clear genuine AND the lowest-seed MOVE
clear of each primary row replays digest-equal. **FALSIFIED** iff D ≤ 0 OR R < 1.00. Else INDETERMINATE. Report: lives lost, hits by killer, Bombs, overrides,
endings, per lineage.

## Step 0 (≤ 300,000 decisions, local Intel)

Pins, model gates, seed scan of 182856–182919 and the pipelines 187710–187719. (a) SAFE path = a committed M173 SAFE game (S6H 48600 / 182503, Intel runner) on every
field and record. (b) MOVE in the stack on S6H 48600 / 187710 (independent swept recomputation, inputs recorded) and MOVE alone through M182's CP1 child on the same
seed: every input vector and movement logit equal up to and including the first decision at which a layer acts; input width 630 in both; digest-equal replay of the
stack game. (c) MOVE alone in M182's child = a committed M182 CP1 MOVE game: M185 step 0's identity (same child), required to pass.

Budget: soft 15M, hard 17M decisions in all. Gate: 8 shards of 12 games (`gate-s*`), stop = own worst case. Final: 24 shards of 16 games (`final-s*`), stop = equal
share of what is left below the hard stop; cut games → `m186-rest`.

## Status

See the ledger events "M186 preregistration", "M186 gate" and the result event.

## Gate — PASS (2026-12-22, lane B)

8 shards (`gate-s0` … `gate-s7`, job `m186-gate-20261222`, runs 50922479416, 50922511046, 50922543116), all rc 0, no game cut; collected locally (`collect-gate`,
Intel Xeon, torch 2.9.1, math env pinned) into `gate/` and `gate.json`; the separate raw recount (`recount/raw_recount.py gate`) gives the same verdict and numbers.

| row (40k) | MOVE in the stack | SAFE-215 in the stack (M173, committed) | D | value ratio |
|---|---|---|---|---|
| S6H 182496–182511 | 40 of 48 | 35 of 48 | +5 | 1.0505 |
| S6L 182512–182527 | 31 of 48 | 20 of 48 | +11 | 1.1578 |
| **both** | **71 of 96** | **55 of 96** | **+16** (bar ≥ +5 ✓) | **R 1.1041** (bar ≥ 1.00 ✓) |

- Every MOVE clear genuine ✓; death-bomb records ok ✓. By lineage (MOVE v SAFE, both rows): 48500 19 v 18, 48600 22 v 24 (−2), 48700 30 v 13. The gate has
  no lineage condition; the final has one (no lineage < REF − 3 on the primary rows).
- Decisions charged: 2,744,717 (step 0 104,796 before). The gate is never a claim by itself; it opens the fresh final (`m186-final-20261222`).

## Final — H186 SUPPORTED (2026-12-22, lane B; review required)

24 shards (`final-s0` … `final-s23`, job `m186-final-20261222`, runs 50971863141, 50971929491, 50971995441, 50972058363, 50972124222, 50972185438, 50972250261,
50972311783), all rc 0, no game cut, no `rest` job (longest shard 4.4 h of its 5.5 h timeout). Both arms played, interleaved, fresh seeds. Collected and replayed locally
(`collect`, Intel Xeon, torch 2.9.1, math env pinned); `recompute` reproduces `gate.json` and `result.json`; the separate raw recount (`recount/raw_recount.py final`)
gives the same clears, D, R and lineages.

| row | MOVE in the stack | SAFE-215 in the stack | D | value ratio | paired (only MOVE / only SAFE) |
|---|---|---|---|---|---|
| S6H 182856–182879 (40k) | 62 of 72 | 47 of 72 | +15 | 1.0811 | 21 / 6 |
| S6L 182880–182903 (40k) | 46 of 72 | 33 of 72 | +13 | 1.1057 | 26 / 13 |
| **primary** | **108 of 144** | **80 of 144** | **+28** (bar ≥ +12 ✓) | **R 1.0934** (bar ≥ 1.03 ✓) | 47 / 19 |
| guard S5L 182904–182911 (30k) | 24 of 24 | 24 of 24 | 0 | 1.0000 | 0 / 0 |
| guard S5H 182912–182919 (30k) | 24 of 24 | 23 of 24 | +1 | 1.0193 | 1 / 0 |
| **guard** | 48 of 48 | 47 of 48 | **+1** (bar ≥ −3 ✓) | 1.0096 | |

- Lineages on the primary rows (MOVE − SAFE): 48500 +3 (S6H −3, S6L +6), 48600 +3 (S6H +5, S6L −2), **48700 +22**; none below REF − 3 ✓. Without 48700: D +6 of 96.
- Every clear genuine ✓; the lowest-seed MOVE clear of each primary row replays digest-equal (S6H 48500 / 182856, S6L 48500 / 182881) ✓.
- **Mechanism (report, primary rows, per 1,000 alive frames, MOVE v SAFE):** hits 0.239 v 0.221, lasers 0.114 v 0.119, lives lost 0.112 v 0.102; Bombs cast by the
  learned head 1,024 v 650, by the rule 358 v 525, both 179 v 168; shield overrides per 1,000 decisions 80.0 v 117.4. Inside the stack MOVE is not hit less per alive
  frame; it clears more while casting more of its own Bombs and needing fewer shield overrides. Full tables in `result.json` (`tables`).
- Decisions: final 9,857,727 + replays 59,084; M186 in all 104,796 + 2,744,717 + 9,857,727 + 59,084 = **12,766,324** (soft 15M, hard 17M).

**Limits.** MOVE and the M186 driver are unaudited; MOVE's 18 new inputs read simulator values not on screen (QA-20); the gain rests mostly on one lineage (48700 +22 of
+28); three lineages share the seeds of a row; MOVE's own Bomb head (worse than LATE-251's alone, M185) still casts the proactive Bombs in this stack.

