# M189 — HYB-M inside the final stack (lane B)

Brief `claude/taisei-rsi-worker-brief-20261222-d.md`, lane B 4 (supervisor Cycle 151). Driver `m189_hyb_stack.py` (thin over the pinned `m186_move_stack.py` 9167612c
and M185's hybrid loader `m185_move_bomb_swap.install_hybrid` dd385c2b; no pinned file edited).

**H189.** The final stack with HYB-M as its learned policy (movement network = MOVE, skill / Bomb head = LATE-251, both networks on every decision on their own inputs =
M185's child) clears more than the final stack with MOVE (M186). Mechanism from M186: in the stack MOVE casts more learned-head Bombs (1,024 v 650) and is not hit less;
M185: MOVE's Bomb head is its weak part.

## Arm
HYB-STACK = M186's MOVE stack path (FULL + LASER: DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM + moving lasers, all layers and rules unchanged) with the policy object replaced
by M185's hybrid. Loader order: M169's skip loader → M175's wide loader → M185's hybrid loader → M186's MOVE input record → M173's skip record. `<prefix>.m185.json`
records both roles and both gated shas.

## Seeds and comparators
M186's final seeds, played once more by HYB-STACK only: primary S6H 182856–182879, S6L 182880–182903 (40k); guard S5L 182904–182911, S5H 182912–182919 (30k);
3 lineages → 192 games. Comparators = M186's committed MOVE-stack and SAFE-stack games (result.json, sha-checked against M186's manifest; raw records in the recount).
These seeds were never used to choose HYB-M (chosen on M182's seeds). Pipelines 187730–187739.

## Criteria (primary: HYB-STACK v MOVE-stack)
- **SUPPORTED** iff D ≥ +10 of 144 (S6H + S6L) AND R ≥ 1.02 AND guard D ≥ −3 (of 48) AND no lineage D < −3 AND every clear genuine (death-bomb records clean)
  AND the lowest-seed HYB-STACK clear of each primary row replays digest-equal.
- **FALSIFIED** iff D ≤ 0 or R < 1.00. Else INDETERMINATE.
- Report: v SAFE-stack (D, R, rows, lineages); learned-head Bombs, rule Bombs, shield overrides per 1,000 decisions; hits and lives lost per 1,000 alive; without 48700;
  seed-paired clears against M186's raw records.

## Step 0 (≤ 150,000; local Intel)
(i) the child with both roles = MOVE reproduces a committed M186 MOVE-stack game on every field and record (the shortest Intel-made 48600 game: S5H 182916);
(ii) the HYB-STACK pipeline game S6H 48600 / 187730: on its first 200 decisions the skill logits equal LATE-251 alone and the movement logits equal MOVE alone on the
same recorded inputs (each network loaded alone by the same loaders, batch 1, bit for bit), input width 630; (iii) its replay is digest-equal; seed scan of 187730–187739.

## Budget
Soft 6.5M, hard 8M. 24 shards of 8 games (3 S6H, 3 S6L, 1 S5L, 1 S5H), job `m189-final-20261222`, folders `final-s0…s23`, stop = own worst case 300,120
(total if all stop ≤ 7.43M); cut games → `m189-rest` within the hard stop, else INCOMPLETE. Raw recount: `recount/raw_recount.py` (stdlib only), committed before any game.

## Status
Step 0 PASS (60,704 decisions; identity 28 / 28 equal; pipeline logits = MOVE alone / LATE-251 alone bit for bit; replay digest-equal). Preregistered T-20261128-631.

## Result: **H189 FALSIFIED** (D ≤ 0)
- HYB-STACK v MOVE-stack: **D -43 of 144** (65 v 108), R 0.8661; S6H 41 v 62, S6L 24 v 46; guard S5L + S5H 48 v 48 (D 0); lineages −14 / −21 / −8.
- v SAFE-stack (report): D −15 (65 v 80), R 0.947; lineages −11 / −18 / +14. Without 48700: v MOVE −35, v SAFE −29 of 96.
- Mechanism (S6H + S6L, report): learned-head Bombs per 1,000 decisions 0.167 / 0.293 / 0.204 (HYB / MOVE / SAFE), rule Bombs 0.179 / 0.087 / 0.130; hits per 1,000 alive 0.226 / 0.240 / 0.223, lives lost 0.106 / 0.113 / 0.103; games lost S6H 31 / 10 / 25, S6L 48 / 26 / 39 — LATE-251's head Bombs less, the stack's rules make up only part.
- Every clear genuine, death-bomb records clean, 2 of 2 lowest-seed replays digest-equal; recompute reproduces `result.json`; raw recount equal. 24 shards rc 0, nothing cut; 4,723,957 decisions + replays 57,962 + step 0 60,704.
- Use (brief): FALSIFIED → keep MOVE in the stack.
