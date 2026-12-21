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
