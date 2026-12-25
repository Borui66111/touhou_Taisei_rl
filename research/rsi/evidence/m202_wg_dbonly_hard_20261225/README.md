# M202 — DBONLY over the whole HARD game on one credit (lane B, LONG, evaluation only)

**Question (H202).** Does the hold rule generalise across **difficulty**? M195 verified, on Lunatic, that cancelling **every alive Bomb request** on M192's
per-stage composition loses fewer lives over a whole one-credit game than the shipped HOLD1 rule (T-20261128-662: lives 281 v 339, L 0.828909, clears 48 v 48,
bootstrap 95 % upper 0.894). **M192b is the standing warning that a composition verified on Lunatic is not thereby established on Hard** (T-20261128-659:
INDETERMINATE on the bootstrap upper bound *alone*, L 0.921933, D +1, upper 1.0078, per-lineage L 0.978 / 0.931 / 0.857 — one lineage carried it). This task
measures the same rule again, on the Hard panel, against a comparator that is already committed.

- **Arm `wgdbh` (counted):** M192b's MIX **Hard** composition (MOVE's stack child on Stages 1–5, SAFE-215's on Stage 6) with **M194's threshold guard at
  `None`** — every **alive** Bomb request cancelled, the death-bomb path untouched, M150's layer still firing while not alive. The pinned hold layer is
  installed as **M152's REF** (it logs, it cancels nothing); the guard does the cancelling.
- **Arm `idwg` (step 0 only, never counted):** the same composition with the guard at **threshold 1 = M152's HOLD1**, which is exactly what M192b played. It
  exists to prove, on a committed game, that the new guard at threshold 1 reproduces the shipped rule bit for bit.
- **Comparator:** **M192b's own 48 committed MIX Hard games** (`evidence/m192b_mix_hard_20261224`, 39 `main` + 9 `rest`; lives lost 248, clears 48 of 48).
  Paired by `(lineage, first seed)`, manifest-checked, its result reproduced, **never replayed and never re-run — it costs zero decisions.** M192b's own
  verdict against M178's SAFE Hard arm is *not* re-derived here and is not this task's question.
- **Panel:** M192b's Hard starts **173096–173191** (16 starts × 3 lineages = 48 whole games, six consecutive seeds each), evaluation only, no training.
  Pipelines **187768–187773** (lane B's own range, strict scan first). No dev seed, no sealed seed.

## Thin driver, no pinned file edited

`research/rsi/m202_wg_dbonly_hard.py` pins two task files by sha256 and edits neither:

| pinned file | what it supplies |
|---|---|
| `m195_wg_dbonly.py` | the arm: the guard's installation per stage on the ONE pinned call both children reach (`full_stack.install` → `m152.install_hold`), its records, its gates, its loaders, its rules, its queue / shards / stops, its collect and recompute |
| `m192b_mix_hard.py` | the HARD composition and the comparator's identity (difficulty `h`, M178's Hard starts, candidate prefix, evidence folder, jobs) |

M161's whole game restores every repo module between stages (`wg.RepoState`), so one wrapper per stage is exactly one guard per stage. **Reachability is step 0's
first and decisive check:** the guard must reach **both children's** stacks on all six stages through that single pinned call.

## What GATES the verdict and what only REPORTS

*(the standing rule of Cycle 163; `recount/raw_recount.py` asserts exactly this gating set with no project import and names what it defers to the driver)*

**CP0 GATE** (24 of the 48 games = the first 8 starts of each lineage = the first 24 of M192's own queue): `L(24) ≤ 0.97` **and** genuine one-credit clears
**24 of 24** **and** integrity clean (chain / account / M161 balance, every cleared stage genuine, the per-stage switch, the hand-over gate, the guard records).
CP0 **chooses nothing** — there is one arm — and its games are **re-used** in the verdict, not replayed. An unambiguous PASS self-continues to CP1 in the same
session (G7 2a); a miss or a borderline result ends the session with a wake.

**FINAL GATE** (the other 24 games; the verdict is over all 48 pairs): `L ≤ 0.93` **and** the paired bootstrap 95 % **upper bound < 1.00** (M176's pinned
bootstrap: 10,000 resamples, `random.Random(176)`, ratio of sums) **and** `D ≥ 0` genuine one-credit clears (M192b's MIX = 48 of 48, so `wgdbh` must clear all
48) **and** every clear genuine **and** no lineage loses more than 1 clear **and** the lowest-seed `wgdbh` clear replays digest-equal and passes the game's own
`--verify-replay` **and** the hand-over GATE holds in every counted game **and** the guard records hold in every counted stage.

- **GUARD GATE** (per counted stage): `check_hold2` passes, the record's threshold is `None`, **every** alive request cancelled, **no** request cancelled while
  not alive, and the pinned record is REF with nothing cancelled.
- **HAND-OVER GATE** (per game, at the Stage 5 → 6 change; M192b's / M195's integrity version, **not** the strict rule the supervisor ruled defective in
  Cycle 163, QA-22): deaths and Bombs used carry exactly; lives, Bombs and life fragments never fall; every `bomb_fragments` fall is exactly −400 with the Bomb
  count +1; no M161 balance failure at the change.

**SUPPORTED** iff every final GATE condition holds. **FALSIFIED** iff `L ≥ 1.00` or `D ≤ −2`. Otherwise **INDETERMINATE** — in particular `D = −1` with a large
lives gain is INDETERMINATE and goes to the supervisor for a ruling, not decided here.

**REPORT, never gating:** M195's verified Lunatic numbers beside this panel's (a *prediction*, not a bar); M192b's own ratio against SAFE Hard (0.921933, upper
1.0078) and its per-lineage spread; `L ≤ 0.88`; per-lineage L and clears; without 48700; the strict hand-over rule and `stored_power` falls; the mechanism table
(hits and lives per 1,000 alive by stage, Bombs by source, death-bombs per hit, cancellations by stock and stage, Bombs held at each stage change and at the
end).

**Read this before the numbers.** M192b failed on the **bootstrap alone**. If this panel's point estimate lands near 0.92 rather than near M195's 0.83, expect
the same bound to decide it. The interval is reported plainly either way, and no bar moves after the games.

## Budget

step 0 ≤ **450,000** + CP0 ≤ **2,700,000** charged + CP1 ≤ **2,700,000** charged + one replay ≤ **150,090**; soft **6,000,000**, hard **7,000,000**. Every
shard plays **one** whole game with a stop equal to that game's own worst case (150,090) and `label_procs` 1, so no game can be refused by the fan-out budget's
worst-case reserve and there is no rest wave by surprise. A phase whose **charged** total would pass its cap is **INCOMPLETE rather than cut**. M192b's 48 Hard
games charged 5,050,978 (mean 105,229), so 24 games charge ≈ 2.53M.

**Disclosed before any counted game:** the all-48-stopped hypothetical (450,000 + 48 × 150,090 + 150,090 = **7,804,410**) does **not** fit the 7,000,000 hard
stop, and is not meant to — the **phase caps** are what bound the spend, exactly as they did for M195, so `conditions.fits` is reported here rather than gating.

## Layout

```
checks/        step 0: identity (M192b's committed game) + pipeline game + replay + checks.json
cp0/, cp1/     the counted games, collected from the fan-out runners (rest0/, rest1/ only if a game has to be replayed)
recount/       raw_recount.py -- the independent stdlib recount of the gating set (python3 -I raw_recount.py [cp0|final])
cp0.json       the CP0 gate
result.json    the verdict over all 48 pairs
SHA256SUMS     the manifest over everything in this folder
```

## CP0 (24 of 48 pairs) — PASS

*(ledger `M202 CP0`; the gate is T-20261128-667's, unchanged and not re-derived. CP0 chooses nothing and its 24 games are re-used in the verdict, not replayed.)*

| gating condition | bar | observed | |
|---|---|---|---|
| L(24) = lives lost `wgdbh` / M192b's MIX Hard | ≤ 0.97 | **116 / 130 = 58/65 = 0.892308** | PASS |
| genuine one-credit clears | 24 of 24 | **24 of 24 on both arms** (D 0, per lineage 8/8/8) | PASS |
| integrity clean on all 24 | — | `chain_or_account_failures` empty, M161 balance clean, every cleared stage genuine, `per_stage_child` = M192b's own committed models sha by sha, hand-over GATE 0 violations, guard records clean | PASS |
| 24 pairs | 24 | 24 | PASS |

**The guard did what the arm says on all 144 counted stages:** 55,610 alive Bomb requests, **all 55,610 cancelled, 0 Bombs cast while alive**, nothing cancelled
while not alive, the pinned M152 layer REF with nothing cancelled. Cancellations by stock 1: 27,780, 2: 1,742, 3: 23,542, 4: 1,467, 5: 544, 6: 302, 7: 233 —
**2,546 cancelled at stock 4–7**, a state the shipped Hard stack never reaches. Bombs cast **288 v 503**, and **every one of the 288 is a death-bomb**
(`proactive_bombs` 0 against the comparator's 326).

**The mechanism is the same one M195 found on Lunatic, and it is worth stating plainly: the arm takes MORE hits and converts more of them.** Hits **414 v 314**;
hits saved by a death-bomb **288 v 177**; death-bombs per hit **0.6957 v 0.5637**; frames per lost life **22,122 v 19,456**. Holding every Bomb does not make the
arm safer frame by frame — it turns hits into survivable hits.

**Lives by stage, `wgdbh` v comparator: 0 v 0, 0 v 3, 9 v 18, 2 v 4, 44 v 47, 61 v 58.** Stage 3 alone gives 9 of the 14 lives won and Stage 2 three more;
**Stage 6 is 3 lives WORSE** and Stage 5 almost flat (−3). Stages 5 and 6 hold **105 of this arm's own 116 lost lives (90.5 %)**.

**REPORT ONLY, and the number the verdict will turn on.** The independent recount computes M176's pinned paired bootstrap already at CP0 — a CP1 bar, reported
here because the preregistration said to watch it: 95 % **[0.78519, 1.00820]**, **upper 1.0082 > 1.00**. On 24 pairs that is not a failed condition (no CP0
condition mentions it) but it is **exactly the shape that closed M192b as INDETERMINATE**, and the supervisor's ruling of 2026-12-25 08:55 SGT, given before
these numbers, fixes the reading in advance: L ≤ 0.93 and D ≥ 0 and every other gate clean with the bootstrap upper **not** below 1.00 → **INDETERMINATE**, a
real finding about Hard rather than a failed session. Nothing is softened and no bar moves.

`cp0.json`'s `replay.ok` is **false BY DESIGN** at CP0 (`cmd_collect` runs the replay only when the phase is not `cp0`); no CP0 gating condition mentions it.

**Budget:** CP0 charged **2,566,175** of its 2,700,000 cap (24 games, 104,008–110,558, mean 106,924; wave 1 1,284,138 + wave 2 1,282,037), nothing cut, rc 0 on
all 24, `validate_rebuilt_sim` pass on every runner. M202 total **2,886,763** of soft 6,000,000 / hard 7,000,000.

## Result

*(written at the verdict; the ledger events are `M202 preregistration`, `M202 CP0` and `M202 result`)*
