# M10 — PPO v2 tooling + freeze-check baseline (brief 2026-11-29-d)

Preregistration: ledger **T-20261128-80**; result: **T-20261128-81** (kind=execution: `implementation` is not a ledger.py kind).
Rebuilt simulator (public Taisei 5668c41b + patch), libtaisei_sim sha256 `90cf8121…` (provenance.json),
torch 2.9.1. Stage 1 Easy, Reimu A, 1-frame actions, deterministic argmax, skills forced NONE,
one process per episode. Reproduce the table: `python research/rsi/m10_ppo_v2_tooling.py recompute <this dir>`.

## Verified wall bounds (source, taisei@5668c41b)
`src/player.c:170-177` `player_move()`: `plr->pos = cwclamp(lastpos + delta, ofs, vp - ofs)`,
`ofs = PLR_MIN_BORDER_DIST` = 16 (`src/player.h:53`), `vp = (VIEWPORT_W, VIEWPORT_H)` = (480, 560)
(`src/global.h:29-30`); `src/sim/taisei_sim.c` exports `plr->pos` unchanged.
So x ∈ [16, 464], y ∈ [16, 544]: the provisional `BOUNDS=(16,464,16,544)` is correct.

## Pipeline check (dev seed 42152, full episodes): all PASS
teacher 3184, heuristic 1191, E1-repro control 1074, E7-48700 4797, E8 child-48600 8268 (= T-66/T-73).

## Freeze baseline (42152 full + 42153–42155 truncated at 1,400 decisions)
| arm | vuln. decisions | stay | teacher-shadow stay | unjustified stay | jitter | max streak under threat | outward cmd | FREEZE |
|---|---|---|---|---|---|---|---|---|
| teacher | 7085 | 0.802 | 0.802 | 0.000 | 0.019 | 16 | 0.000 | PASS |
| heuristic | 4089 | 0.478 | 0.430 | 0.021 | 0.006 | 19 | 0.427 | FAIL (unjustified) |
| E1-repro control | 2998 | 0.000 | 0.015 | 0.000 | 0.000 | 34 | 0.887 | PASS |
| E7-48700 | 8698 | 0.766 | 0.529 | 0.040 | 0.009 | 40 | 0.004 | FAIL (unjustified + stay excess 0.237) |
| E8 child-48600 | 12169 | 0.683 | 0.581 | 0.045 | 0.024 | 27 | 0.012 | FAIL (unjustified) |

Gate: FAIL if unjustified > 2 × max(shadow unjustified, 0.01) = 0.02, or stay − shadow stay > 0.20.
The teacher-shadow unjustified rate is 0 by construction; the alternative reading (threshold 0.01)
gives the same verdict for every arm. E1-repro passes the freeze gate but commands outward on 88.7%
of its vulnerable decisions: the freeze gate does not detect wall-pinning; the wall mask does.

## S (shaping scale), fixed for M11/M12
**S = 29.4489** = 95th percentile (nearest rank) of |max_a risk score| over 14,000 teacher states,
training seeds 47000–47003 (3,500 decisions each). `S.json`.

## Smoke (not evidence)
PPO v2 from scratch, 4,096 decisions, game seeds 47000+, mask on: ran, logged every component
(`smoke/train.jsonl`), mask never empty. Unscaled component totals: survival 3631, death −2100,
stay −117.5, shaping +1.47, graze 0.05, bomb 0, damage 0, win 0. Shaping is ~0.04% of |survival|
here: with w = 1 the potential term is nearly inert at this scale (flag for the supervisor).
`smoke/smoke_model.pt` is a smoke artifact, never to be promoted.

## Decisions
58,980 of the 60,000 cap (incl. 912 disclosed engineering-check decisions on training seeds).
No failed or skipped job. Max job 13.3 s.
