# M173 — which policy is the base of the final stack (lane B, single run, eval only)

Brief `claude/taisei-rsi-worker-brief-20261218-d.md` lane B 2 (carried over unchanged into brief -e, task 3). Preregistration **T-20261128-578** (driver `m173_stack_base.py` @ 953d7e03, step 0 + prereg @ e63b764a, separate raw recount script @ 02d0004d, committed before any counted game was read).

**Question.** Under the final stack FULL + LASER (DB + HOLD1 + LIFE5 + SWEPT+BODY + AIM + moving lasers, each arm with its own Bomb head), does OWN-215 (H173a) or SAFE-215 (H173b) clear more than SHORT-143 on fresh Stage 6 Hard / Lunatic seeds, and which one becomes the base?

**Result (final; review_required): H173a SUPPORTED, H173b SUPPORTED → base = SAFE-215** (by the preregistered `base_rule`: the SUPPORTED arm with the larger D).

| Primary rows (S6H, S6L at 40k; 96 pairs per arm) | REF SHORT-143 | OWN-215 | SAFE-215 |
|---|---|---|---|
| S6H genuine clears of 48 | 23 | 25 | **35** |
| S6L genuine clears of 48 | 10 | 20 | 20 |
| D v REF (bar ≥ +10) | — | **+12** | **+22** |
| R v REF (bar ≥ 1.04) | — | **1.0798** | **1.1182** |
| seed-paired only-arm / only-REF | — | 29 / 17 | 33 / 11 |
| guards S6N, S5L, S5H (72 pairs; bar D ≥ −3) | 22 + 24 + 24 | 21 + 24 + 24 (D −1) | 24 + 24 + 24 (D +2) |
| lowest-seed clear of S6H / S6L replays digest-equal | — | yes / yes | yes / yes |
| all clears genuine | yes | yes | yes |

- Per lineage (48500 / 48600 / 48700), S6H: REF 4 / 10 / 9, OWN 4 / 13 / 8, SAFE 14 / 12 / 9; S6L: REF 0 / 4 / 6, OWN 2 / 14 / 4, SAFE 4 / 12 / 4. **OWN's gain is mostly 48600** (lineage-dropped D: 10 / −1 / 15 when 48500 / 48600 / 48700 is left out); SAFE's holds with any lineage left out (8 / 12 / 24).
- Seed-cluster bootstrap of D (report only): OWN [+1, +23], SAFE [+11, +33].
- Head to head (report only, OWN as reference): SAFE − OWN = **+10** (S6H +10, S6L 0), R 1.0386; guards +3.
- Lives lost (S6H / S6L): REF 133 / 156, OWN 136 / 168, SAFE 120 / 159. Laser hits stay the largest class in every arm (S6L: REF 173, OWN 177, SAFE 194; S6H: 138 / 140 / 132); SAFE has the fewest end-point projectile hits (S6L 110 v 129 / 147).
- Endings: no game cut alive at 40k in any row (`alive_when_cut` 0 everywhere); S5L and S5H are full (24 of 24) for all three arms, so those guards can only show a drop.
- Overrides of the shield per 1,000 decisions are lowest for SAFE on every row (S6L 119.9 v REF 147.7 and OWN 142.5).

**Checks.** `recompute` reproduces `result.json` exactly (`result_reproduced: true`). The separate raw recount (`recount/raw_recount.py`, no project import; output in `recount/raw_recount_output.txt`) gives the same D, R, paired counts and guards for all three comparisons. 504 of 504 counted games delivered (480 by the 24 `main` shards, 16 by the preregistered `rest` phase), 0 record failures; replays 4 of 4 digest-equal.

**Runs.** `main`: job `m173-main-20261218`, 24 shards × 21 games (runs 50219113631 … 50219394938), longest shard 12,261 s (204 min). Shards that would have passed their stop refused their last games (rc 1 by design); `missing_specs()` = 16 games, all on the S5H guard row. **`rest`** (preregistered): job `m173-rest-20261218`, 3 shards, stops = `rest_stops(used 12,407,242)` = 180,090 / 150,075 / 150,075 (each its own worst case; total if all stop 13,047,542), run 50333934371, all three rc 0, longest 1,954 s.

**Decisions.** Step 0 124,972; `main` 12,282,270 charged; `rest` 275,275; replays 121,181 → **12,803,698**. The soft budget of 12.5M was passed by 0.30M (expected and disclosed in the prereg); the hard 14M held by the stops.

**Limits.** Eval only; one seed block per row; three lineages share seeds. The policies' 18 time-to-impact inputs (swept, as in M170) and the stack's layers read simulator values not on screen (QA-20). OWN's and SAFE's shas are their committed training outputs (M165, M169); SAFE-215 was chosen on M163's seeds (M169 CP2) and confirmed on fresh seeds (M169 CP3) before this test; these M173 seeds are new for all three.

Files: `result.json` (collect), `cp1/` (collected episodes), `replay_*` (replays), `budget_main.json`, `budget_rest.json`, `checks/` (step 0), `recount/`, `SHA256SUMS`.
